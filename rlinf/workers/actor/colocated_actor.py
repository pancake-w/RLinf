# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""One live BF16 network with FP32 training state for the Oven PPO runner."""

from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from omegaconf import DictConfig
from torch import nn

from rlinf.scheduler import Worker
from rlinf.utils.logging import get_logger
from rlinf.utils.utils import get_loss_agg_func
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedPPO

_FEATURES = "_cached_backbone_backbone_features"


class ColocatedActor(EmbodiedPPO):
    """Use one BF16 policy with FP32 optimizer weights and moments."""

    _rank = 0
    _world_size = 1
    is_weight_offloaded = is_optimizer_offloaded = False
    torch_platform = Worker.torch_platform

    def __init__(self, cfg: DictConfig, model: nn.Module):
        self.cfg = cfg
        self.logger = get_logger()
        self.device = next(model.parameters()).device
        self._group_success_metrics = {}
        self.enable_sft_co_train = cfg.actor.enable_sft_co_train
        self.loss_agg_func = get_loss_agg_func(cfg.algorithm.loss_agg_func)
        self.gradient_accumulation = (
            cfg.actor.global_batch_size // cfg.actor.micro_batch_size
        )
        self.optimizer_steps = self.critic_warmup_steps = 0
        self.sft_windows = 0
        self.amp_context = nullcontext()
        self.grad_scaler = torch.amp.GradScaler(self.device.type, enabled=False)

        # Retain only trainable FP32 storage when converting the live model.
        self.masters = {
            name: nn.Parameter(p.detach().float())
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self.model = model.bfloat16()
        self.live = [model.get_parameter(k) for k in self.masters]
        optim = cfg.actor.optim
        groups = [
            {
                "params": [
                    p for k, p in self.masters.items() if ("value_head" in k) == critic
                ],
                "lr": lr,
            }
            for critic, lr in ((False, optim.lr), (True, optim.value_lr))
        ]
        self.optimizer = torch.optim.AdamW(
            groups,
            betas=(optim.adam_beta1, optim.adam_beta2),
            eps=optim.adam_eps,
            weight_decay=optim.weight_decay,
            fused=self.device.type == "cuda",
        )
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda _: 1.0
        )
        if not model.verify_and_latch_backbone_freeze_status(self.optimizer):
            raise ValueError("Local PPO requires a strictly frozen backbone")

    def before_micro_batch(self, model: nn.Module, *, is_last_micro_batch: bool):
        """Accumulate on the live BF16 parameters as in single-rank NO_SHARD."""
        return nullcontext()

    @torch.no_grad()
    def _refresh_policy(self):
        torch._foreach_copy_(self.live, list(self.masters.values()))

    def optimizer_step(self) -> tuple[float, list[float]]:
        """Apply one joint clipped PPO and Aux-SFT update."""
        for param, master in zip(self.live, self.masters.values()):
            if param.grad is not None:
                master.grad = param.grad.float()
                param.grad = None
        norm = nn.utils.clip_grad_norm_(
            list(self.masters.values()),
            self.cfg.actor.optim.clip_grad,
            error_if_nonfinite=True,
        )
        self.optimizer.step()
        self.optimizer_steps += 1
        self._refresh_policy()
        return norm.item(), self.lr_scheduler.get_last_lr()

    def run_training(self) -> dict:
        """Shuffle row IDs, keeping the large pinned feature storage in place."""
        inputs = self.rollout_batch["forward_inputs"]
        features = inputs.pop(_FEATURES)
        self._features = features.flatten(0, 1)
        inputs["feature_rows"] = torch.arange(len(self._features)).view(
            *features.shape[:2]
        )
        try:
            metrics = super().run_training()
            self.sft_windows += self._update_sft_consumed_windows
            return metrics
        finally:
            self.model.zero_grad(set_to_none=True)
            del self._features, self.rollout_batch

    def train_micro_batch(self, micro_batch: dict, **kwargs) -> None:
        """Gather only this minibatch from the in-process rollout buffer."""
        inputs = micro_batch["forward_inputs"]
        rows = inputs.pop("feature_rows")
        batch = torch.empty(
            (len(rows), *self._features.shape[1:]),
            dtype=self._features.dtype,
            pin_memory=self._features.is_pinned(),
        )
        torch.index_select(self._features, 0, rows, out=batch)
        inputs[_FEATURES] = batch.to(self.device, non_blocking=True)
        super().train_micro_batch(micro_batch, **kwargs)

    def _weights(self):
        return self.model.state_dict() | {
            k: p.detach() for k, p in self.masters.items()
        }

    def _export_gr00t_deploy_checkpoint(
        self, deploy_dir, *, sentinel_filename=".export_complete"
    ):
        self.model.export_deployment_checkpoint(
            deploy_dir,
            source_checkpoint_dir=self.cfg.actor.model.model_path,
            state_dict=self._weights(),
            sentinel_filename=sentinel_filename,
        )

    def _checkpoint(self):
        state = {
            "local_model": self._weights(),
            "adam": self.optimizer.state_dict(),
            "scheduler": self.lr_scheduler.state_dict(),
            "optimizer_steps": self.optimizer_steps,
            "sft_windows": self.sft_windows,
            "cpu_rng": torch.get_rng_state(),
        }
        if self.device.type == "cuda":
            state["device_rng"] = self.torch_platform.get_rng_state()
        return state

    def save_checkpoint(
        self,
        path: str,
        step: int,
        *,
        export_deploy: bool = True,
        publish_export_sentinel: bool = True,
        save_full_model_weights=None,
    ) -> None:
        """Stage the native export before runner-owned hashing and publication."""
        root = Path(path)
        dcp.save(
            self._checkpoint(), checkpoint_id=root / "dcp_checkpoint", no_dist=True
        )
        if export_deploy:
            self._export_gr00t_deploy_checkpoint(
                root / "deploy_gr00t",
                sentinel_filename=".export_complete"
                if publish_export_sentinel
                else ".export_staged",
            )

    @torch.no_grad()
    def load_checkpoint(self, path: str) -> None:
        """Allocate only Adam slots present in the single-rank DCP manifest."""
        reader = dcp.FileSystemReader(Path(path) / "dcp_checkpoint")
        keys = reader.read_metadata().state_dict_metadata
        if "optimizer_steps" not in keys:
            raise ValueError(f"Expected a colocated actor checkpoint at {path}")
        state = self._checkpoint()
        adam = state["adam"]
        for group, saved in zip(self.optimizer.param_groups, adam["param_groups"]):
            for index, param in zip(saved["params"], group["params"]):
                if f"adam.state.{index}.step" in keys:
                    adam["state"][index] = {
                        "step": torch.zeros((), device=self.device),
                        "exp_avg": torch.empty_like(param),
                        "exp_avg_sq": torch.empty_like(param),
                    }
        dcp.load(state, storage_reader=reader, no_dist=True)
        self.optimizer.load_state_dict(state["adam"])
        self.lr_scheduler.load_state_dict(state["scheduler"])
        self.optimizer_steps = state["optimizer_steps"]
        self.sft_windows = state["sft_windows"]
        self._refresh_policy()
        torch.set_rng_state(state["cpu_rng"])
        if self.device.type == "cuda":
            self.torch_platform.set_rng_state(state["device_rng"])
