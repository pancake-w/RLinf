# Copyright 2025 The RLinf Authors.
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

import hashlib
import time
from contextlib import contextmanager
from itertools import chain

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

import rlinf.algorithms  # noqa: F401
from rlinf.algorithms.expert import build_expert_model_config
from rlinf.algorithms.registry import calculate_adv_and_returns, policy_loss
from rlinf.algorithms.utils import compute_entropy_loss
from rlinf.config import SupportedModel
from rlinf.data.schema.embodied_types import Trajectory
from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.hybrid_engines.weight_syncer import WeightSyncer
from rlinf.models import get_model
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.scheduler import Channel, Cluster, Worker
from rlinf.utils.distributed import (
    all_reduce_dict,
)
from rlinf.utils.metric_utils import (
    CRITIC_EXPLAINED_VARIANCE_KEY,
    append_to_dict,
    compute_critic_explained_variance_from_stats,
    compute_group_success_metrics,
    compute_loss_mask,
    compute_rollout_metrics,
    compute_split_num,
    pop_critic_explained_variance_stats,
)
from rlinf.utils.nested_dict_process import (
    flatten_nested_tensor_time_batch,
    process_nested_dict_for_adv,
    process_nested_dict_for_train,
    put_tensor_device,
    split_dict_to_chunk,
    trim_nested_tensor_time_dim,
)
from rlinf.utils.placement import (
    HybridComponentPlacement,
)
from rlinf.utils.utils import (
    clear_memory,
    get_loss_agg_func,
    masked_mean,
)


def _reshape_recompute_logprob_gap(
    logprob_gap: torch.Tensor, cfg: DictConfig
) -> torch.Tensor:
    """Return the logprob gap as ``[..., chunks, action_dim]``.

    OpenVLA, OpenVLA-OFT, and LingBot-VLA V2 return one flat logprob per action
    dimension; OpenPI already returns this layout.
    """
    model_type = SupportedModel(cfg.actor.model.model_type)
    if model_type in (
        SupportedModel.OPENVLA,
        SupportedModel.OPENVLA_OFT,
        SupportedModel.LINGBOTVLAV2,
    ):
        action_dim = cfg.actor.model.get("action_dim", 7)
        return logprob_gap.reshape(*logprob_gap.shape[:-1], -1, action_dim)
    return logprob_gap


def _sft_steps_per_optimizer_step(actor: DictConfig, world_size: int) -> int:
    """Return equal-size SFT microbatches per optimizer step on each rank."""
    total = actor.get("sft_global_batch_size", 0)
    micro = actor.get("sft_micro_batch_size", actor.micro_batch_size)
    if type(total) is not int or type(micro) is not int:
        raise ValueError(f"Expected integer SFT batch sizes, got {total=} {micro=}")
    total = total or actor.global_batch_size
    if micro <= 0 or total <= 0 or total % (micro * world_size):
        raise ValueError(
            f"Expected positive SFT batch {total} divisible by "
            f"sft_micro_batch_size={micro} * world_size={world_size}"
        )
    return total // (micro * world_size)


def _backbone_digest(backbone: nn.Module) -> str:
    """Bind cached SFT features to the actual single-rank weights after resume."""
    digest = hashlib.sha256()
    for name, tensor in chain(backbone.named_parameters(), backbone.named_buffers()):
        name = name.replace("_fsdp_wrapped_module.", "")
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
        digest.update(
            tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        )
    return digest.hexdigest()


def _rollout_tensors(model: nn.Module, names: list[str]) -> dict[str, torch.Tensor]:
    """Read original parameter views before the next update on a single rank."""
    tensors = {
        name.replace("_fsdp_wrapped_module.", ""): tensor
        for name, tensor in chain(
            model.named_parameters(remove_duplicate=False),
            model.named_buffers(remove_duplicate=False),
        )
    }
    return {name: tensors[name].detach() for name in names}


def _materialize_metrics(metrics: dict) -> None:
    """Copy detached scalar series after backward, preserving CPU aggregation."""
    for key, values in metrics.items():
        if values and torch.is_tensor(values[0]):
            metrics[key] = torch.stack(values).reshape(-1).tolist()


class _DistributedActor(FSDPModelManager, Worker):
    """Distributed model lifecycle, channels and weight synchronization."""

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        super().__init__(cfg.actor, self._world_size, self._rank)
        self.cfg = cfg
        self._env_group_name = cfg.env.group_name
        self._rollout_group_name = cfg.rollout.group_name
        self._component_placement = HybridComponentPlacement(cfg, Cluster())

        # stage_num: default to 2, use for pipeline rollout process
        self.stage_num = cfg.rollout.pipeline_stage_num
        self.enable_offload = self.cfg.actor.get("enable_offload", False)
        self._opd_teacher_model = None
        self.entropy_op_type = self.cfg.algorithm.get("entropy_op_type", "torch")
        self.loss_agg_func = get_loss_agg_func(
            self.cfg.algorithm.get("loss_agg_func", "token-mean")
        )
        self._group_success_metrics: dict[str, float] = {}

        self.enable_sft_co_train = cfg.actor.get("enable_sft_co_train", False)
        self.version = 0
        self._deferred_sft_loader = (
            self.enable_sft_co_train
            and SupportedModel(self.cfg.actor.model.model_type) == SupportedModel.GR00T_N1D7
        )
        if self.enable_sft_co_train and not self._deferred_sft_loader:
            self._build_sft_data_loader()

        # create weight syncer
        weight_syncer_cfg = OmegaConf.select(cfg, "weight_syncer")
        self.weight_syncer = WeightSyncer.create(weight_syncer_cfg)

        assert (
            self.cfg.actor.global_batch_size
            % (self.cfg.actor.micro_batch_size * self._world_size)
            == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"

        self.gradient_accumulation = (
            self.cfg.actor.global_batch_size
            // self.cfg.actor.micro_batch_size
            // self._world_size
        )
        self.update_epoch = self.cfg.algorithm.get("update_epoch", 1)

        self._sync_weight_comm_options = self.weight_syncer.comm_options

        self._is_weight_sender = self._rank == 0
        self._actor_world_size = self._world_size
        self._rollout_all_ranks = list(
            range(self._component_placement.get_world_size("rollout"))
        )

    def init_worker(self) -> None:
        """
        Initialize the actor worker. build the model and use corresponding training backend,
        if needed, offload model parameters and optimizer states to CPU.
        """
        self.setup_model_and_optimizer()
        unwrapped_model = (
            self.model.module if hasattr(self.model, "module") else self.model
        )
        bk_frozen_latched = None
        if hasattr(unwrapped_model, "verify_and_latch_backbone_freeze_status"):
            bk_frozen_latched = unwrapped_model.verify_and_latch_backbone_freeze_status(
                optimizer=getattr(self, "optimizer", None)
            )
            if (
                bool(
                    OmegaConf.select(
                        self.cfg,
                        "actor.model.rl_head_config.cache_frozen_backbone_features",
                        default=False,
                    )
                )
                and not bk_frozen_latched
            ):
                raise ValueError(
                    "actor.model.rl_head_config.cache_frozen_backbone_features=True "
                    "requires a strictly frozen backbone outside FSDP.forward() with "
                    "zero backbone parameters requiring grad or present in the optimizer."
                )
        if self._rank == 0 and getattr(self, "optimizer", None) is not None:
            opt_ids = {
                id(p)
                for g in self.optimizer.param_groups
                for p in g["params"]
            }
            opt_dtypes = sorted(
                {str(p.dtype) for g in self.optimizer.param_groups for p in g["params"]}
            )
            n_vis = n_llm = n_ah = n_vh = 0
            fp32_sample = None
            for pname, p in self.model.named_parameters():
                if id(p) in opt_ids:
                    if "visual" in pname:
                        n_vis += 1
                    elif "language_model" in pname:
                        n_llm += 1
                    elif "value_head" in pname:
                        n_vh += 1
                    else:
                        n_ah += 1
                if (
                    fp32_sample is None
                    and "vlln.weight" in pname
                    and p.numel() > 0
                ):
                    p_cpu = p.detach().float().cpu()
                    lowbit = float((p_cpu - p_cpu.to(torch.bfloat16).float()).abs().max().item())
                    fp32_sample = (pname, str(p.dtype), lowbit, [round(float(x), 8) for x in p_cpu.flatten()[:4]])
            self.logger.info(
                "[FSDP_AUDIT_PRE] opt_param_dtypes=%s n_opt_tensors(total=%d, visual=%d, llm=%d, action_head=%d, value_head=%d) backbone_strictly_frozen=%s sample=%s",
                opt_dtypes,
                len(opt_ids),
                n_vis,
                n_llm,
                n_ah,
                n_vh,
                bk_frozen_latched,
                fp32_sample,
            )
        if self._deferred_sft_loader and not (
            self.cfg.actor.get("sft_vlm_feature_cache_dir")
            and self.cfg.runner.get("resume_dir")
        ):
            self._build_sft_data_loader()
            self._deferred_sft_loader = False

        if self.enable_offload:
            self.offload_param_and_grad()
            self.offload_optimizer()

    def load_checkpoint(self, load_path: str) -> None:
        """Restore the actor before validating its frozen feature cache."""
        super().load_checkpoint(load_path)
        if self._deferred_sft_loader:
            self._build_sft_data_loader()
            self._deferred_sft_loader = False

    def _export_gr00t_deploy_checkpoint(
        self, deploy_dir, *, sentinel_filename: str = ".export_complete"
    ) -> None:
        """Collectively gather FSDP weights on all ranks and write deploy_gr00t on rank 0."""
        import gc
        from pathlib import Path

        full_sd = self.get_model_state_dict(cpu_offload=True, full_state_dict=True)
        if self._rank == 0:
            unwrapped = (
                self.model.module
                if hasattr(self.model, "module")
                else self.model
            )
            target = Path(deploy_dir)
            unwrapped.export_deployment_checkpoint(
                target,
                source_checkpoint_dir=self.cfg.actor.model.model_path,
                state_dict=full_sd,
                sentinel_filename=sentinel_filename,
            )
            self.logger.info(
                "Exported native serve_groot.py deployment checkpoint -> %s (sentinel=%s)",
                target,
                sentinel_filename,
            )
        del full_sd
        gc.collect()

    def save_checkpoint(
        self,
        save_base_path,
        step,
        export_deploy: bool = True,
        save_full_model_weights: bool | None = None,
        publish_export_sentinel: bool = True,
    ):
        is_gr00t_n1d7 = (
            SupportedModel(self.cfg.actor.model.model_type)
            == SupportedModel.GR00T_N1D7
        )
        do_export_deploy = bool(is_gr00t_n1d7 and export_deploy)
        restore_weight_offload = bool(self.is_weight_offloaded)
        if do_export_deploy and restore_weight_offload:
            self.load_param_and_grad(self.device)
        try:
            super().save_checkpoint(
                save_base_path,
                step,
                save_full_model_weights=save_full_model_weights,
            )
            if do_export_deploy:
                from pathlib import Path

                base_path = Path(save_base_path)
                deploy_dir = (
                    base_path / "deploy_gr00t"
                    if base_path.name == "actor"
                    else base_path / "actor" / "deploy_gr00t"
                )
                self._export_gr00t_deploy_checkpoint(
                    deploy_dir,
                    sentinel_filename=(
                        ".export_complete"
                        if publish_export_sentinel
                        else ".export_staged"
                    ),
                )
        finally:
            if (
                do_export_deploy
                and restore_weight_offload
                and not self.is_weight_offloaded
            ):
                self.offload_param_and_grad()

    def model_provider_func(self) -> nn.Module:
        model = get_model(self.cfg.actor.model)
        if model is None:
            model = super().model_provider_func()

        if self.cfg.runner.get("ckpt_path", None):
            model_dict = torch.load(self.cfg.runner.ckpt_path)
            model.load_state_dict(model_dict)

        return model

    def get_rollout_state_dict(self) -> dict:
        """Skip full DCP state materialization for unsharded Oven weight broadcasts."""
        if (
            self._world_size == 1
            and self.cfg.actor.model.get("obs_converter_type") == "r2s2r_oven"
            and self.cfg.actor.fsdp_config.strategy == "fsdp"
            and self.cfg.actor.fsdp_config.use_orig_params
            and self.cfg.weight_syncer.type == "bucket"
        ):
            return _rollout_tensors(self.model, self.param_names_need_sync)
        return self.get_model_state_dict(cpu_offload=False, full_state_dict=False)

    @Worker.timer("actor/sync_model_to_rollout")
    async def sync_model_to_rollout(self) -> None:
        if self.enable_offload:
            if not self.is_optimizer_offloaded:
                self.offload_optimizer()

            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device, False)

        state_dict = self.get_rollout_state_dict()

        async def send_func(data):
            if not self._is_weight_sender:
                return
            await self.broadcast(
                data,
                groups=[
                    (self._group_name, 0),
                    (self._rollout_group_name, self._rollout_all_ranks),
                ],
                src=(self._group_name, 0),
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()

        async def recv_func():
            return await self.recv(
                src_group_name=self._rollout_group_name,
                src_rank=0,
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()

        if not self.weight_syncer.sender_initialized():
            await self.weight_syncer.init_sender(
                state_dict=state_dict,
                send=send_func,
                recv=recv_func,
                param_names_need_sync=self.param_names_need_sync,
                is_sender=self._is_weight_sender,
            )

        version = (
            self.get_rollout_sync_version()
            if hasattr(self, "get_rollout_sync_version")
            else self.version
        )
        await self.weight_syncer.sync(state_dict, send_func, version=version)

        if self.enable_offload:
            assert not self.is_weight_offloaded, (
                "weight should be offloaded in sync_model_to_rollout"
            )
            self.offload_param_and_grad(True)

    @Worker.timer("actor/recv_traj")
    async def recv_rollout_trajectories(self, input_channel: Channel) -> None:
        """
        Receive rollout trajectories from rollout workers.

        Args:
            input_channel: The input channel to read from.
        """
        clear_memory(sync=False)

        send_num = self._component_placement.get_world_size("env") * self.stage_num
        recv_num = self._component_placement.get_world_size("actor")
        split_num = compute_split_num(send_num, recv_num)

        recv_list = []
        for _ in range(split_num):
            trajectory: Trajectory = await input_channel.get(async_op=True).async_wait()
            recv_list.append(trajectory)

        self.rollout_batch = Trajectory.to_batch(recv_list)

        self.rollout_batch = self._process_received_rollout_batch(self.rollout_batch)

    def _process_received_rollout_batch(
        self, rollout_batch: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """
        original shape: [rollout_epoch x n_chunk_steps, bsz, num_action_chunks, ...]
        target shape: [n_chunk_steps, rollout_epoch x bsz, num_action_chunks, ...]
        """
        rollout_epoch = self.cfg.env.train.rollout_epoch
        rollout_batch = process_nested_dict_for_adv(rollout_batch, rollout_epoch)

        if (
            not self.cfg.env.train.auto_reset
            and not self.cfg.env.train.ignore_terminations
        ):
            dones = rollout_batch[
                "dones"
            ]  # [n_chunk_step, rollout_epoch x bsz, num_action_chunks]
            loss_mask, loss_mask_sum = compute_loss_mask(dones)

            if self.cfg.algorithm.reward_type == "chunk_level":
                loss_mask = loss_mask.any(dim=-1, keepdim=True)
                loss_mask_sum = loss_mask_sum[..., -1:]

            rollout_batch["loss_mask"] = loss_mask
            rollout_batch["loss_mask_sum"] = loss_mask_sum

        self._group_success_metrics = {}
        if self.cfg.algorithm.get("log_group_success_metrics", False):
            self._group_success_metrics = compute_group_success_metrics(
                rollout_batch["rewards"],
                group_size=self.cfg.algorithm.group_size,
                loss_mask=rollout_batch.get("loss_mask", None),
                rewards_lower_bound=self.cfg.algorithm.get("rewards_lower_bound", None),
                rewards_upper_bound=self.cfg.algorithm.get("rewards_upper_bound", None),
            )

        # filter data by rewards
        if self.cfg.algorithm.get("filter_rewards", False):
            rewards = rollout_batch[
                "rewards"
            ]  # [n_chunk_step, batch, num_action_chunks]
            if rollout_batch.get("loss_mask", None) is not None:
                rewards = rewards * rollout_batch["loss_mask"]
            n_chunk_step, batch_size, num_action_chunks = rewards.shape

            group_size = self.cfg.algorithm.group_size
            assert batch_size % group_size == 0, (
                f"batch {batch_size} not divisible by group_size {group_size}"
            )
            n_prompts = batch_size // group_size

            # calculate rewards by prompt
            rewards = rewards.transpose(
                0, 1
            )  # [batch, n_chunk_step, num_action_chunks]
            rewards = rewards.reshape(rewards.shape[0], -1)  # [batch, n_step]
            reward_matrix = rewards.reshape(
                n_prompts, group_size, rewards.shape[-1]
            )  # [n_prompts, group_size, n_step]
            reward_matrix = reward_matrix.sum(dim=-1)  # [n_prompts, group_size]
            mean_reward_in_group = reward_matrix.mean(dim=1)  # [n_prompts]

            # mask
            reward_filter_mask = (
                mean_reward_in_group >= self.cfg.algorithm.rewards_lower_bound
            ) & (
                mean_reward_in_group <= self.cfg.algorithm.rewards_upper_bound
            )  # [n_prompts]

            # extend mask dimension
            reward_filter_mask = reward_filter_mask.repeat_interleave(
                group_size
            )  # [batch]
            reward_filter_mask = (
                reward_filter_mask.unsqueeze(0).expand(n_chunk_step, -1).unsqueeze(-1)
            )  # [n_chunk_step, batch, 1]

            # update loss_mask
            if rollout_batch.get("loss_mask", None) is not None:
                rollout_batch["loss_mask"] = (
                    reward_filter_mask & rollout_batch["loss_mask"]
                )
            else:
                rollout_batch["loss_mask"] = reward_filter_mask

        return rollout_batch

    @Worker.timer("actor/compute_opd_teacher_logprobs")
    def compute_opd_teacher_logprobs(self) -> None:
        assert self.rollout_batch.get("teacher_logprobs", None) is None, (
            "OPD teacher_logprobs must be computed after rollout on actor workers."
        )
        assert self.cfg.rollout.get("expert_model", None) is not None, (
            "OPD requires rollout.expert_model as teacher model config."
        )
        assert "forward_inputs" in self.rollout_batch, (
            "OPD teacher logprob computation requires rollout forward_inputs."
        )
        assert "prev_logprobs" in self.rollout_batch, (
            "OPD teacher logprob computation requires student prev_logprobs."
        )
        assert SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
        ], "OPD teacher logprob computation currently supports OpenVLA models."

        prev_logprobs = self.rollout_batch["prev_logprobs"]
        time_dim, batch_dim = prev_logprobs.shape[:2]
        flat_batch_size = time_dim * batch_dim

        assert self.enable_offload and self.is_weight_offloaded, (
            "OPD teacher logprob computation expects actor weights to be "
            "offloaded before moving the teacher model to GPU."
        )
        teacher_model = self._get_opd_teacher_model()
        teacher_model.to(self.device)

        flat_forward_inputs = flatten_nested_tensor_time_batch(
            self.rollout_batch["forward_inputs"], ("forward_inputs",)
        )
        num_chunks = (
            flat_batch_size + self.cfg.actor.micro_batch_size - 1
        ) // self.cfg.actor.micro_batch_size
        teacher_logprobs = []
        kwargs = {
            "temperature": self.cfg.rollout.sampling_params.temperature_train,
            "top_k": self.cfg.rollout.sampling_params.top_k,
        }
        with torch.no_grad():
            for micro_batch in split_dict_to_chunk(flat_forward_inputs, num_chunks):
                micro_batch = put_tensor_device(micro_batch, self.device)
                with self.amp_context:
                    teacher_output = teacher_model(
                        forward_inputs=micro_batch,
                        compute_logprobs=True,
                        compute_entropy=False,
                        compute_values=False,
                        use_cache=False,
                        **kwargs,
                    )
                teacher_logprobs.append(teacher_output["logprobs"].detach().cpu())

        teacher_logprobs = torch.cat(teacher_logprobs, dim=0)
        expected_shape = (flat_batch_size, *prev_logprobs.shape[2:])
        assert teacher_logprobs.shape == expected_shape, (
            f"teacher_logprobs shape {teacher_logprobs.shape} must match "
            f"flattened student logprobs shape {expected_shape}."
        )
        self.rollout_batch["teacher_logprobs"] = teacher_logprobs.reshape(
            time_dim, batch_dim, *teacher_logprobs.shape[1:]
        )

        teacher_model.to("cpu")
        clear_memory()

    @Worker.timer("actor/recompute_logprobs")
    def recompute_prev_logprobs(self, batch_size_per_rank: int) -> dict[str, float]:
        """
        Recompute ``prev_logprobs`` with the actor's own forward, so both ends of
        the PPO ratio come from the same path. Runs after the shuffle and reuses
        the update loop's split, so each sample is scored in the micro-batch it
        will be trained in.

        Args:
            batch_size_per_rank: Samples per optimizer step on this rank.

        Returns:
            Dict with ``actor/rollout_train_logprob_gap`` (mean absolute logprob
            difference) and ``actor/rollout_train_joint_logprob_gap_max`` (largest
            absolute difference of a sample's summed log-probability).

        Raises:
            ValueError: If ``algorithm.max_recompute_logprob_gap`` is set and the
                joint gap exceeds it or is not finite.
        """
        assert "forward_inputs" in self.rollout_batch, (
            "Recomputing logprobs requires rollout forward_inputs."
        )

        rollout_logprobs = self.rollout_batch["prev_logprobs"]
        rollout_size = rollout_logprobs.shape[0]
        kwargs = {}
        if SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
        ]:
            kwargs = {
                "temperature": self.cfg.rollout.sampling_params.temperature_train,
                "top_k": self.cfg.rollout.sampling_params.top_k,
            }

        recomputed_logprobs = []
        with torch.no_grad():
            for global_batch in split_dict_to_chunk(
                self.rollout_batch, rollout_size // batch_size_per_rank
            ):
                for micro_batch in split_dict_to_chunk(
                    global_batch,
                    batch_size_per_rank // self.cfg.actor.micro_batch_size,
                ):
                    micro_batch = put_tensor_device(micro_batch, self.device)
                    with self.amp_context:
                        output = self.model(
                            forward_inputs=micro_batch["forward_inputs"],
                            compute_logprobs=True,
                            compute_entropy=False,
                            compute_values=False,
                            use_cache=False,
                            **kwargs,
                        )
                    recomputed_logprobs.append(output["logprobs"].detach().cpu())

        recomputed_logprobs = torch.cat(recomputed_logprobs, dim=0).to(
            rollout_logprobs.dtype
        )
        assert recomputed_logprobs.shape == rollout_logprobs.shape, (
            f"recomputed logprobs shape {recomputed_logprobs.shape} must match "
            f"rollout logprobs shape {rollout_logprobs.shape}."
        )
        clear_memory()

        log_ratio = _reshape_recompute_logprob_gap(
            recomputed_logprobs - rollout_logprobs, self.cfg
        )
        loss_mask = self.rollout_batch.get("loss_mask", None)
        mask = None
        if loss_mask is not None:
            mask = loss_mask.bool()
            while mask.ndim < log_ratio.ndim:
                mask = mask.unsqueeze(-1)
            mask = mask.expand_as(log_ratio)
        joint_log_ratio = (
            log_ratio if mask is None else log_ratio.masked_fill(~mask, 0)
        ).sum(dim=(-2, -1))
        joint_gap = joint_log_ratio.abs().max().item()
        metrics = {
            "actor/rollout_train_logprob_gap": masked_mean(
                log_ratio.abs(), mask=mask
            ).item(),
            "actor/rollout_train_joint_logprob_gap_max": joint_gap,
        }
        max_gap = self.cfg.algorithm.get("max_recompute_logprob_gap", None)
        # Written so that a NaN gap also fails.
        if max_gap is not None and not joint_gap <= max_gap:
            raise ValueError(
                "Expected the rollout/actor log-probability of every sample to "
                f"differ by at most algorithm.max_recompute_logprob_gap={max_gap}, "
                f"found {joint_gap}."
            )

        if self.cfg.algorithm.get("importance_sampling_fix", False):
            self.rollout_batch["rollout_logprobs"] = rollout_logprobs
        self.rollout_batch["prev_logprobs"] = recomputed_logprobs
        return metrics

    def _get_opd_teacher_model(self):
        if self._opd_teacher_model is None:
            teacher_model_config = build_expert_model_config(
                self.cfg, self.cfg.actor.model
            )
            teacher_model = get_model(teacher_model_config)
            if self.cfg.runner.get("expert_ckpt_path", None):
                teacher_model_dict = torch.load(
                    self.cfg.runner.expert_ckpt_path, map_location="cpu"
                )
                teacher_model.load_state_dict(teacher_model_dict)
            teacher_model.eval()
            teacher_model.requires_grad_(False)
            teacher_model.to("cpu")
            self._opd_teacher_model = teacher_model
        return self._opd_teacher_model


class EmbodiedPPO:
    """Shared GAE, loss, replay checks and optimizer schedule for embodied actors."""

    _distributed = False
    _sft_steps = None
    _profile_events = None

    def compute_advantages_and_returns(self) -> dict[str, torch.Tensor]:
        """
        Compute the advantages and returns.
        """
        if self.cfg.algorithm.adv_type == "opd":
            self.compute_opd_teacher_logprobs()

        kwargs = {
            "task_type": self.cfg.runner.task_type,
            "adv_type": self.cfg.algorithm.adv_type,
            "rewards": self.rollout_batch["rewards"],
            "dones": self.rollout_batch["dones"],
            "values": self.rollout_batch.get("prev_values", None),
            "prev_logprobs": self.rollout_batch.get("prev_logprobs", None),
            "teacher_logprobs": self.rollout_batch.get("teacher_logprobs", None),
            "num_action_chunks": self.cfg.actor.model.num_action_chunks,
            "gamma": self.cfg.algorithm.get("gamma", 1),
            "gae_lambda": self.cfg.algorithm.get("gae_lambda", 1),
            "group_size": self.cfg.algorithm.get("group_size", 8),
            "reward_type": self.cfg.algorithm.reward_type,
            "loss_mask": self.rollout_batch.get("loss_mask", None),
            "loss_mask_sum": self.rollout_batch.get("loss_mask_sum", None),
            "advantage_mode": self.cfg.algorithm.get("advantage_mode", None),
        }

        advantages_and_returns = calculate_adv_and_returns(**kwargs)

        self.rollout_batch.update(advantages_and_returns)
        if kwargs["loss_mask"] is not None:
            self.rollout_batch.update({"loss_mask": kwargs["loss_mask"]})
        if kwargs["loss_mask_sum"] is not None:
            self.rollout_batch.update({"loss_mask_sum": kwargs["loss_mask_sum"]})

        rollout_metrics = compute_rollout_metrics(self.rollout_batch)
        rollout_metrics.update(self._group_success_metrics)
        return rollout_metrics

    def _build_sft_data_loader(self):
        if SupportedModel(self.cfg.actor.model.model_type) == SupportedModel.OPENPI:
            repo_id = resolve_lerobot_repo_id(self.cfg.actor.get("sft_data_path"))
            if repo_id is None:
                raise ValueError(
                    "actor.sft_data_path must be set to a local dataset path or "
                    "LeRobot repo id when enable_sft_co_train=True."
                )

            import openpi.training.data_loader as _data

            from rlinf.models.embodiment.openpi.dataconfig import (
                get_openpi_config,
            )

            training_config_name = OmegaConf.select(
                self.cfg.actor.model, "openpi.config_name", default=None
            )
            if not training_config_name:
                raise ValueError(
                    "enable_sft_co_train=True requires actor.model.openpi.config_name."
                )
            data_loader_config = get_openpi_config(
                training_config_name,
                model_path=self.cfg.actor.model.model_path,
                repo_id=repo_id,
                data_kwargs=getattr(self.cfg.actor.model, "openpi_data", None),
            )
            self.data_loader = _data.create_data_loader(
                data_loader_config, framework="pytorch", shuffle=True
            )
            self.sft_iterator = iter(self.data_loader)
            self.sft_sampler = None
            self.train_epoch = 0
            self.sft_loss_weight = self.cfg.actor.get("sft_loss_weight", 0.1)
        elif SupportedModel(self.cfg.actor.model.model_type) == SupportedModel.GR00T_N1D7:
            sft_data_path = self.cfg.actor.get("sft_data_path")
            if not sft_data_path:
                raise ValueError(
                    "actor.sft_data_path must be set to a local LeRobot v2.1 dataset path "
                    "(e.g. D0) when enable_sft_co_train=True for GR00T_N1D7."
                )
            from rlinf.models.embodiment.gr00t.gr00t_n1d7.sft_dataloader import (
                DEFAULT_OVEN_PROMPT,
                create_gr00t_aux_sft_dataloader,
            )

            unwrapped = (
                self.model.module if hasattr(self.model, "module") else self.model
            )
            if "sft_global_batch_size" in self.cfg.actor:
                self._sft_steps = _sft_steps_per_optimizer_step(
                    self.cfg.actor, self._world_size
                )
            cache_dir = self.cfg.actor.get("sft_vlm_feature_cache_dir")
            if cache_dir and (
                self._world_size != 1 or not unwrapped._backbone_is_strictly_frozen()
            ):
                raise ValueError(
                    "Aux-SFT feature caching requires one actor rank and a frozen VLM"
                )
            self.data_loader, self.sft_sampler = create_gr00t_aux_sft_dataloader(
                dataset_dir=sft_data_path,
                model_path=self.cfg.actor.model.model_path,
                backbone_model_path=self.cfg.actor.model.get("backbone_model_path"),
                processor=unwrapped._modality_transform,
                embodiment_tag=unwrapped.embodiment_tag,
                batch_size=int(
                    self.cfg.actor.get(
                        "sft_micro_batch_size", self.cfg.actor.micro_batch_size
                    )
                ),
                action_horizon=int(self.cfg.actor.model.get("num_action_chunks", 16)),
                task_prompt=str(
                    self.cfg.actor.get("sft_task_prompt", DEFAULT_OVEN_PROMPT)
                ),
                rank=self._rank,
                world_size=self._world_size,
                seed=int(self.cfg.actor.seed),
                num_workers=int(self.cfg.actor.get("sft_num_workers", 2)),
                raw_frame_cache_dir=self.cfg.actor.get("sft_raw_frame_cache_dir", None),
                max_open_caps=int(self.cfg.actor.get("sft_max_open_caps", 8)),
                vlm_feature_cache_dir=cache_dir,
                vlm_cache_passes=self.cfg.actor.get("sft_vlm_cache_passes", 1),
                frozen_backbone_sha256=_backbone_digest(unwrapped.backbone)
                if cache_dir
                else None,
            )
            if not self._distributed and self.sft_windows:
                self.sft_sampler.seek(self.sft_windows, self.data_loader.batch_size)
            self.sft_iterator = iter(self.data_loader)
            self.train_epoch = self.sft_sampler.epoch
            self.sft_loss_weight = float(self.cfg.actor.get("sft_loss_weight", 0.1))
        else:
            raise KeyError(
                f"not support such model type {self.cfg.actor.model.model_type} for SFT right now."
            )

    def _next_sft_batch(self):
        try:
            sft_batch = next(self.sft_iterator)
        except StopIteration:
            self.train_epoch += 1
            if getattr(self, "sft_sampler", None) is not None:
                self.sft_sampler.set_epoch(self.train_epoch)
            elif hasattr(self.data_loader, "set_epoch"):
                self.data_loader.set_epoch(self.train_epoch)
            self.sft_iterator = iter(self.data_loader)
            sft_batch = next(self.sft_iterator)

        from collections.abc import Mapping

        raw_sft = (
            sft_batch["inputs"]
            if isinstance(sft_batch, Mapping)
            and "inputs" in sft_batch
            and isinstance(sft_batch["inputs"], Mapping)
            else sft_batch
        )
        sft_bs = 0
        if isinstance(raw_sft, Mapping):
            # Prefer explicit trajectory-level batch tensors (GR00T BatchFeature packs
            # pixel_values by total patches, NOT batch size!).
            for key in ("action", "state", "input_ids", "attention_mask"):
                val = raw_sft.get(key)
                if torch.is_tensor(val) and val.ndim >= 1:
                    sft_bs = int(val.shape[0])
                    break
            if sft_bs <= 0 and SupportedModel(self.cfg.actor.model.model_type) != SupportedModel.GR00T_N1D7:
                for val in raw_sft.values():
                    if torch.is_tensor(val) and val.ndim >= 1:
                        sft_bs = int(val.shape[0])
                        break
        if sft_bs <= 0:
            if SupportedModel(self.cfg.actor.model.model_type) == SupportedModel.GR00T_N1D7:
                keys = list(raw_sft.keys()) if isinstance(raw_sft, Mapping) else type(raw_sft).__name__
                raise ValueError(
                    f"Unable to measure real GR00T Aux-SFT batch size from sft_batch (keys/type={keys!r}); "
                    "expected Mapping containing batch-indexed 'action'/'state'/'input_ids' tensor."
                )
            sft_bs = int(
                self.cfg.actor.get(
                    "sft_micro_batch_size", self.cfg.actor.micro_batch_size
                )
            )
        self._update_sft_consumed_windows = (
            getattr(self, "_update_sft_consumed_windows", 0) + sft_bs
        )
        if self._sft_steps is not None and sft_bs != self.data_loader.batch_size:
            raise ValueError(
                f"Expected {self.data_loader.batch_size} D0 windows, got {sft_bs}"
            )
        if isinstance(sft_batch, Mapping) and "vlm_cache" in sft_batch:
            self._sft_misses += len(sft_batch["vlm_cache"].missing)
        return sft_batch

    def _train_sft_epoch(self, metrics_data: dict, loss: torch.Tensor) -> torch.Tensor:
        """Train one paired Aux-SFT microbatch for legacy co-training jobs."""
        metrics_data["ppo_loss"] = loss.detach().item()
        sft_loss = self.model(data=self._next_sft_batch(), forward_type=ForwardType.SFT)
        metrics_data["sft_loss"] = sft_loss.detach().item()
        metrics_data["loss_ratio"] = (
            np.abs(metrics_data["sft_loss"]) / np.abs(metrics_data["ppo_loss"])
            if np.abs(metrics_data["ppo_loss"]) > 0
            else float("inf")
        )
        if metrics_data["loss_ratio"] > 1e5:
            self.logger.warning(
                "SFT/PPO loss imbalance detected: "
                f"ratio={metrics_data['loss_ratio']:.3e}, "
                f"sft_loss={metrics_data['sft_loss']:.6f}, "
                f"ppo_loss={metrics_data['ppo_loss']:.6f}, "
                f"sft_loss_weight={self.sft_loss_weight:.6f}"
            )
        return self.sft_loss_weight * sft_loss

    @contextmanager
    def _measure_phase(self, name: str):
        """Record stream intervals without synchronizing between microbatches."""
        if self._profile_events is None:
            yield
            return
        start = self.torch_platform.Event(enable_timing=True)
        end = self.torch_platform.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self._profile_events.setdefault(name, []).append((start, end))

    @contextmanager
    def _profile_sft_backbone(self):
        """Time live VLM forwards only, including in partially cached batches."""
        if self._profile_events is None:
            yield
            return
        backbone = getattr(self.model, "module", self.model).backbone
        start = self.torch_platform.Event(enable_timing=True)
        end = self.torch_platform.Event(enable_timing=True)

        def record_end(*args):
            end.record()
            self._profile_events.setdefault("sft_vlm", []).append((start, end))

        with (
            backbone.register_forward_pre_hook(lambda *args: start.record()),
            backbone.register_forward_hook(record_end),
        ):
            yield

    def _backward_sft(self, steps: int, is_last: bool) -> torch.Tensor:
        started = time.perf_counter()
        batch = self._next_sft_batch()
        self._sft_wait += time.perf_counter() - started
        with self.before_micro_batch(self.model, is_last_micro_batch=is_last):
            with (
                self._measure_phase("sft_forward"),
                self._profile_sft_backbone(),
                self.amp_context,
            ):
                loss = self.model(data=batch, forward_type=ForwardType.SFT)
            with self._measure_phase("sft_backward"):
                self.grad_scaler.scale(self.sft_loss_weight * loss / steps).backward()
        return loss.detach()

    def _accumulate_sft(self, metrics: dict, is_last: bool) -> None:
        """Keep equal batches paired, otherwise accumulate a separate SFT mean."""
        paired = self._sft_steps == self.gradient_accumulation
        if not paired and not is_last:
            return
        count = 1 if paired else self._sft_steps
        losses = [
            self._backward_sft(self._sft_steps, is_last and i == count - 1)
            for i in range(count)
        ]
        sft = torch.stack(losses).mean()
        ppo_count = 1 if paired else self.gradient_accumulation
        ppo = torch.stack(metrics["ppo_loss"][-ppo_count:]).mean()
        append_to_dict(
            metrics,
            {
                "sft_loss": sft,
                "loss_ratio": torch.where(ppo != 0, sft.abs() / ppo.abs(), torch.inf),
                "actor/total_loss": (ppo + self.sft_loss_weight * sft)
                / self.gradient_accumulation,
            },
        )

    def run_training(self) -> dict:
        """
        Run the training process using the received rollout batch.
        """
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
        if self.is_optimizer_offloaded:
            self.load_optimizer(self.device)

        if self.cfg.algorithm.loss_type == "opd":
            target_steps = int(self.rollout_batch["advantages"].shape[0])
            for key in [
                "prev_logprobs",
                "forward_inputs",
                "loss_mask",
                "loss_mask_sum",
            ]:
                assert key in self.rollout_batch, f"OPD training requires {key}."
                self.rollout_batch[key] = trim_nested_tensor_time_dim(
                    self.rollout_batch[key], target_steps, (key,)
                )

        self.model.train()
        rollout_size = (
            self.rollout_batch["prev_logprobs"].shape[0]
            * self.rollout_batch["prev_logprobs"].shape[1]
        )
        g = torch.Generator()
        g.manual_seed(self.cfg.actor.seed + self._rank)
        shuffle_id = torch.randperm(rollout_size, generator=g)

        with torch.no_grad():
            self.rollout_batch = process_nested_dict_for_train(
                self.rollout_batch, shuffle_id
            )

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        rollout_size = self.rollout_batch["prev_logprobs"].size(0)
        batch_size_per_rank = self.cfg.actor.global_batch_size // self._world_size
        assert rollout_size % batch_size_per_rank == 0, (
            f"{rollout_size} is not divisible by {batch_size_per_rank}"
        )
        metrics = {}
        self._update_sft_consumed_windows = 0
        self._sft_wait = 0.0
        self._sft_misses = 0
        if self.cfg.actor.get("profile_update", False):
            self._profile_events = (
                {"sft_vlm": []} if self._sft_steps is not None else {}
            )
            self.torch_platform.reset_peak_memory_stats()
        opt_steps_in_update = 0
        recompute_lp = bool(self.cfg.algorithm.get("recompute_logprobs", False))
        verify_lp_in_first_epoch = bool(
            self.cfg.algorithm.get("verify_logprob_in_first_epoch", False)
        )
        if verify_lp_in_first_epoch and not recompute_lp:
            if bool(self.cfg.algorithm.get("importance_sampling_fix", False)):
                raise ValueError(
                    "algorithm.verify_logprob_in_first_epoch=True with "
                    "algorithm.recompute_logprobs=False is incompatible with "
                    "algorithm.importance_sampling_fix=True (requires rollout_logprobs)."
                )
            if rollout_size != batch_size_per_rank:
                raise ValueError(
                    "algorithm.verify_logprob_in_first_epoch=True requires "
                    f"rollout_size ({rollout_size}) == batch_size_per_rank ({batch_size_per_rank}) "
                    "so every sample is verified before the first optimizer_step()."
                )
        if recompute_lp:
            append_to_dict(metrics, self.recompute_prev_logprobs(batch_size_per_rank))
        update_epoch = self.cfg.algorithm.get("update_epoch", 1)
        for epoch_idx in range(update_epoch):
            rollout_dataloader_iter = split_dict_to_chunk(
                self.rollout_batch,
                rollout_size // batch_size_per_rank,
            )
            for gb_idx, train_global_batch in enumerate(rollout_dataloader_iter):
                # split batch into micro_batches
                train_global_batch_size = train_global_batch["prev_logprobs"].shape[0]
                assert (
                    train_global_batch_size
                    == self.cfg.actor.global_batch_size
                    // self._world_size
                )
                assert train_global_batch_size % self.cfg.actor.micro_batch_size == 0, (
                    f"{train_global_batch_size=}, {self.cfg.actor.micro_batch_size}"
                )

                train_micro_batch = split_dict_to_chunk(
                    train_global_batch,
                    train_global_batch_size // self.cfg.actor.micro_batch_size,
                )

                first_epoch_lp_acc = (
                    {
                        "abs_sum": None,
                        "count": None,
                        "joint_max": None,
                        "elem_max": None,
                        "nonfinite": None,
                    }
                    if (
                        verify_lp_in_first_epoch
                        and not recompute_lp
                        and epoch_idx == 0
                        and gb_idx == 0
                    )
                    else None
                )

                self.optimizer.zero_grad()
                for idx, batch in enumerate(train_micro_batch):
                    self.train_micro_batch(
                        micro_batch=batch,
                        metrics=metrics,
                        is_last=(idx + 1) == self.gradient_accumulation,
                        first_epoch_lp_acc=first_epoch_lp_acc,
                    )
                    # avoid gpu memory leak
                    train_micro_batch[idx] = None
                    del batch

                if first_epoch_lp_acc is not None:
                    self._finalize_first_epoch_logprob_check(
                        first_epoch_lp_acc, metrics
                    )

                if self._sft_steps is None and self._distributed:
                    self.torch_platform.empty_cache()
                with self._measure_phase("optimizer"):
                    grad_norm, lr_list = self.optimizer_step()
                opt_steps_in_update += 1
                if bool(self.cfg.actor.get("fail_on_nonfinite_grad", False)):
                    import math

                    if not math.isfinite(float(grad_norm)):
                        raise RuntimeError(
                            f"Non-finite actor grad_norm={grad_norm!r} detected "
                            "under actor.fail_on_nonfinite_grad=True; halting training."
                        )
                export_opt_dir = self.cfg.actor.get("export_per_opt_step_dir", None)
                if (
                    export_opt_dir
                    and SupportedModel(self.cfg.actor.model.model_type)
                    == SupportedModel.GR00T_N1D7
                ):
                    from pathlib import Path

                    self._pilot_opt_step = getattr(self, "_pilot_opt_step", 0) + 1
                    self._export_gr00t_deploy_checkpoint(
                        Path(str(export_opt_dir))
                        / f"opt_step_{self._pilot_opt_step:02d}"
                        / "deploy_gr00t"
                    )
                    exp_avg_dtypes = sorted(
                        {
                            str(st["exp_avg"].dtype)
                            for st in self.optimizer.state.values()
                            if "exp_avg" in st
                        }
                    )
                    exp_avg_sq_dtypes = sorted(
                        {
                            str(st["exp_avg_sq"].dtype)
                            for st in self.optimizer.state.values()
                            if "exp_avg_sq" in st
                        }
                    )
                    peak_alloc = self.torch_platform.max_memory_allocated() / (1024**3)
                    peak_res = self.torch_platform.max_memory_reserved() / (1024**3)
                    self.logger.info(
                        "[FSDP_AUDIT_POST] rank=%d opt_step=%d exp_avg_dtypes=%s exp_avg_sq_dtypes=%s peak_alloc_gib=%.2f peak_reserved_gib=%.2f",
                        self._rank,
                        self._pilot_opt_step,
                        exp_avg_dtypes,
                        exp_avg_sq_dtypes,
                        peak_alloc,
                        peak_res,
                    )
                data = {
                    "actor/grad_norm": grad_norm,
                    "actor/lr": lr_list[0],
                }
                if len(lr_list) > 1:
                    data["critic/lr"] = lr_list[1]
                append_to_dict(metrics, data)
        # put LR scheduler step here
        self.lr_scheduler.step()
        self.optimizer.zero_grad()
        if self._distributed:
            clear_memory()
        if self._sft_steps is not None:
            _materialize_metrics(metrics)
        if self._profile_events is not None:
            self.torch_platform.synchronize()
            for name, intervals in self._profile_events.items():
                metrics[f"actor/{name}_s"] = [
                    sum(a.elapsed_time(b) for a, b in intervals) / 1000
                ]
            metrics["actor/peak_allocated_gib"] = [
                self.torch_platform.max_memory_allocated() / 2**30
            ]
            metrics["actor/peak_reserved_gib"] = [
                self.torch_platform.max_memory_reserved() / 2**30
            ]
            self._profile_events = None
        if self._sft_steps is not None:
            metrics["actor/sft_loader_wait_s"] = [self._sft_wait]
            if self.cfg.actor.get("sft_vlm_feature_cache_dir"):
                metrics["actor/sft_vlm_misses"] = [self._sft_misses]
        explained_variance_stats = pop_critic_explained_variance_stats(metrics)
        mean_metric_dict = {key: np.mean(value) for key, value in metrics.items()}
        if self._distributed:
            mean_metric_dict = all_reduce_dict(
                mean_metric_dict, op=torch.distributed.ReduceOp.AVG
            )
        mean_metric_dict["actor/ppo_chunks"] = float(rollout_size * self._world_size)
        mean_metric_dict["actor/opt_steps_in_update"] = float(opt_steps_in_update)
        if self.enable_sft_co_train:
            sft_win_total = float(getattr(self, "_update_sft_consumed_windows", 0))
            if torch.distributed.is_initialized() and self._world_size > 1:
                t_win = torch.tensor(sft_win_total, device=self.device, dtype=torch.float64)
                torch.distributed.all_reduce(t_win, op=torch.distributed.ReduceOp.SUM)
                sft_win_total = float(t_win.item())
            mean_metric_dict["actor/sft_consumed_windows"] = sft_win_total
        if explained_variance_stats:
            reduced_stats = explained_variance_stats
            if self._distributed:
                reduced_stats = all_reduce_dict(
                    explained_variance_stats, op=torch.distributed.ReduceOp.SUM
                )
            mean_metric_dict[CRITIC_EXPLAINED_VARIANCE_KEY] = (
                compute_critic_explained_variance_from_stats(reduced_stats).item()
            )

        return mean_metric_dict

    def _accumulate_first_epoch_logprob_gap(
        self,
        acc: dict[str, torch.Tensor | None],
        actor_logprobs: torch.Tensor,
        raw_prev_logprobs: torch.Tensor,
        loss_mask: torch.Tensor | None,
        logprob_mask: torch.Tensor | None = None,
    ) -> None:
        """Accumulate unrounded rollout-vs-actor logprob gap on device during Epoch 0."""
        with torch.no_grad():
            actor_lp = actor_logprobs.detach().to(raw_prev_logprobs.dtype)
            if actor_lp.shape != raw_prev_logprobs.shape:
                raise ValueError(
                    f"First-epoch actor logprobs shape {actor_lp.shape} must match "
                    f"rollout prev_logprobs shape {raw_prev_logprobs.shape}."
                )
            log_ratio = _reshape_recompute_logprob_gap(
                actor_lp - raw_prev_logprobs, self.cfg
            )
            lp_mask = None
            if loss_mask is not None:
                lp_mask = loss_mask.bool()
                while lp_mask.ndim < log_ratio.ndim:
                    lp_mask = lp_mask.unsqueeze(-1)
                lp_mask = lp_mask.expand_as(log_ratio)
            # Combine executed-token mask (e.g. post-terminal auto-reset padding) into the
            # active mask so zeroed unexecuted slots do not dilute the mean denominator.
            if torch.is_tensor(logprob_mask):
                exec_m = _reshape_recompute_logprob_gap(
                    logprob_mask.detach().to(device=log_ratio.device, dtype=torch.bool),
                    self.cfg,
                )
                while exec_m.ndim < log_ratio.ndim:
                    exec_m = exec_m.unsqueeze(-1)
                exec_m = exec_m.expand_as(log_ratio)
                lp_mask = exec_m if lp_mask is None else (lp_mask & exec_m)

            masked_lr = (
                log_ratio if lp_mask is None else log_ratio.masked_fill(~lp_mask, 0)
            )
            joint_abs = masked_lr.sum(dim=(-2, -1)).abs()
            mb_nonfinite = (~torch.isfinite(masked_lr)).any() | (
                ~torch.isfinite(joint_abs)
            ).any()
            mb_abs = (
                log_ratio.abs()
                if lp_mask is None
                else log_ratio.abs().masked_fill(~lp_mask, 0)
            )
            mb_abs_sum = mb_abs.sum(dtype=torch.float64)
            mb_count = (
                torch.tensor(
                    log_ratio.numel(), device=log_ratio.device, dtype=torch.int64
                )
                if lp_mask is None
                else lp_mask.sum(dtype=torch.int64)
            )
            mb_joint_max = joint_abs.max().to(torch.float64)
            mb_elem_max = mb_abs.max().to(torch.float64)
            if acc["abs_sum"] is None:
                acc["abs_sum"] = mb_abs_sum
                acc["count"] = mb_count
                acc["joint_max"] = mb_joint_max
                acc["elem_max"] = mb_elem_max
                acc["nonfinite"] = mb_nonfinite
            else:
                acc["abs_sum"] = acc["abs_sum"] + mb_abs_sum
                acc["count"] = acc["count"] + mb_count
                acc["joint_max"] = torch.maximum(acc["joint_max"], mb_joint_max)
                acc["elem_max"] = torch.maximum(acc["elem_max"], mb_elem_max)
                acc["nonfinite"] = acc["nonfinite"] | mb_nonfinite

    def _finalize_first_epoch_logprob_check(
        self,
        acc: dict[str, torch.Tensor | None],
        metrics: dict[str, list[float]],
    ) -> None:
        """Emit exact rollout/actor logprob gap metrics and fail BEFORE optimizer_step()."""
        if acc["abs_sum"] is None:
            raise RuntimeError(
                "First-epoch logprob check ran zero micro-batches before optimizer_step()."
            )
        nonfinite = bool(acc["nonfinite"].item())
        count = int(acc["count"].item())
        if nonfinite or count <= 0:
            joint_gap = float("nan")
            elem_gap = float("nan")
            mean_gap = float("nan")
        else:
            joint_gap = float(acc["joint_max"].item())
            elem_gap = float(acc["elem_max"].item())
            mean_gap = float(acc["abs_sum"].item()) / float(count)
        append_to_dict(
            metrics,
            {
                "actor/rollout_train_logprob_gap": mean_gap,
                "actor/rollout_train_joint_logprob_gap_max": joint_gap,
                "actor/rollout_train_elem_logprob_gap_max": elem_gap,
            },
        )
        max_gap = self.cfg.algorithm.get("max_recompute_logprob_gap", None)
        # Enforce BOTH joint gap AND elementwise active gap so cancelling errors (+1 / -1)
        # cannot slip past a zero-cap (or bounded-cap) guard, and reject zero verified entries.
        local_failed = (
            nonfinite
            or count <= 0
            or (
                max_gap is not None
                and not (joint_gap <= max_gap and elem_gap <= max_gap)
            )
        )
        global_failed = local_failed
        if torch.distributed.is_initialized() and self._world_size > 1:
            fail_t = torch.tensor(
                1 if local_failed else 0, device=self.device, dtype=torch.int32
            )
            torch.distributed.all_reduce(fail_t, op=torch.distributed.ReduceOp.MAX)
            global_failed = bool(fail_t.item() > 0)
        if global_failed:
            self.optimizer.zero_grad()
            raise ValueError(
                "First-epoch in-place log-probability verification failed before optimizer_step: "
                f"max_recompute_logprob_gap={max_gap}, joint_gap={joint_gap}, "
                f"elem_gap={elem_gap}, mean_gap={mean_gap}, verified_entries={count}, "
                f"nonfinite={nonfinite}, local_failed={local_failed}."
            )

    def train_micro_batch(
        self,
        micro_batch: dict[str, torch.Tensor],
        metrics: dict[str, list[float]],
        *,
        is_last: bool,
        first_epoch_lp_acc: dict[str, torch.Tensor | None] | None = None,
    ) -> None:
        micro_batch = put_tensor_device(micro_batch, self.device)
        backward_ctx = self.before_micro_batch(self.model, is_last_micro_batch=is_last)
        advantages = micro_batch["advantages"]
        prev_logprobs = micro_batch["prev_logprobs"]
        raw_prev_logprobs = prev_logprobs
        returns = micro_batch.get("returns", None)
        prev_values = micro_batch.get("prev_values", None)
        loss_mask = micro_batch.get("loss_mask", None)
        loss_mask_sum = micro_batch.get("loss_mask_sum", None)
        forward_inputs = micro_batch.get("forward_inputs", None)

        kwargs = {}
        if SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
            SupportedModel.PI0_FAST,
        ]:
            temperature = self.cfg.rollout.sampling_params.temperature_train
            if (
                SupportedModel(self.cfg.actor.model.model_type)
                == SupportedModel.PI0_FAST
                and not self.cfg.rollout.sampling_params.do_sample
            ):
                temperature = 1.0
            kwargs["temperature"] = temperature
            kwargs["top_k"] = self.cfg.rollout.sampling_params.top_k
        elif SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.GR00T,
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.ABOT_M0,
        ]:
            kwargs["prev_logprobs"] = prev_logprobs

        compute_values = self.cfg.algorithm.adv_type == "gae"
        compute_entropy = (
            self.cfg.algorithm.entropy_bonus > 0
            or self.cfg.algorithm.get("log_entropy_metrics", False)
        )
        with backward_ctx:
            with self._measure_phase("ppo_forward"), self.amp_context:
                output_dict = self.model(
                    forward_inputs=forward_inputs,
                    compute_logprobs=True,
                    compute_entropy=compute_entropy,
                    compute_values=compute_values,
                    use_cache=False,
                    **kwargs,
                )

            if first_epoch_lp_acc is not None:
                self._accumulate_first_epoch_logprob_gap(
                    first_epoch_lp_acc,
                    output_dict["logprobs"],
                    raw_prev_logprobs,
                    loss_mask,
                    logprob_mask=output_dict.get("logprob_mask", None),
                )

            if SupportedModel(self.cfg.actor.model.model_type) in [
                SupportedModel.GR00T,
                SupportedModel.GR00T_N1D6,
                SupportedModel.GR00T_N1D7,
                SupportedModel.ABOT_M0,
            ]:
                prev_logprobs = output_dict["prev_logprobs"]

            loss_kwargs = {
                "loss_type": self.cfg.algorithm.loss_type,
                "logprob_type": self.cfg.algorithm.logprob_type,
                "reward_type": self.cfg.algorithm.reward_type,
                "single_action_dim": self.cfg.actor.model.get("action_dim", 7),
                "logprobs": output_dict["logprobs"],
                "values": output_dict.get("values", None),
                "old_logprobs": prev_logprobs,
                "advantages": advantages,
                "returns": returns,
                "prev_values": prev_values,
                "clip_ratio_high": self.cfg.algorithm.clip_ratio_high,
                "clip_ratio_low": self.cfg.algorithm.clip_ratio_low,
                "value_clip": self.cfg.algorithm.get("value_clip", None),
                "huber_delta": self.cfg.algorithm.get("huber_delta", None),
                "loss_mask": loss_mask,
                "loss_mask_sum": loss_mask_sum,
                "max_episode_steps": self.cfg.env.train.max_episode_steps,
                "task_type": self.cfg.runner.task_type,
                "critic_warmup": self.optimizer_steps < self.critic_warmup_steps,
                "logprob_mask": output_dict.get("logprob_mask", None),
                "loss_agg_func": self.loss_agg_func,
                "log_logprob_diagnostics": self.cfg.algorithm.get(
                    "log_logprob_diagnostics", False
                ),
            }
            if self.cfg.algorithm.get("importance_sampling_fix", False):
                loss_kwargs["rollout_logprobs"] = micro_batch["rollout_logprobs"]
                loss_kwargs["importance_sampling_clip"] = (
                    self.cfg.algorithm.importance_sampling_clip
                )

            if SupportedModel(self.cfg.actor.model.model_type) in [
                SupportedModel.GR00T_N1D6,
                SupportedModel.GR00T_N1D7,
                SupportedModel.PI0_FAST,
                SupportedModel.LINGBOTVLAV2,
            ]:
                loss_kwargs["clip_ratio_c"] = self.cfg.algorithm.get("clip_ratio_c", 3.0)
                if self.cfg.algorithm.get("clip_log_ratio_min") is not None:
                    loss_kwargs["clip_log_ratio_min"] = (
                        self.cfg.algorithm.clip_log_ratio_min
                    )
                if self.cfg.algorithm.get("clip_log_ratio_max") is not None:
                    loss_kwargs["clip_log_ratio_max"] = (
                        self.cfg.algorithm.clip_log_ratio_max
                    )

            loss, metrics_data = policy_loss(
                defer_metrics=self._sft_steps is not None, **loss_kwargs
            )
            entropy_loss = loss.new_zeros(())
            if compute_entropy and not loss_kwargs["critic_warmup"]:
                entropy = output_dict.get("entropy", None)
                if entropy is not None and self.cfg.algorithm.entropy_bonus <= 0:
                    entropy = entropy.detach()
                if entropy is not None:
                    entropy_mask = loss_mask
                    logprob_mask = output_dict.get("logprob_mask", None)
                    if logprob_mask is not None:
                        entropy_mask = logprob_mask.to(dtype=torch.bool)
                        if loss_mask is not None:
                            env_mask = loss_mask.to(
                                device=entropy_mask.device, dtype=torch.bool
                            )
                            while env_mask.ndim > 1 and env_mask.shape[-1] == 1:
                                env_mask = env_mask.squeeze(-1)
                            while env_mask.ndim < entropy_mask.ndim:
                                env_mask = env_mask.unsqueeze(-1)
                            entropy_mask = entropy_mask & env_mask
                    entropy_loss = compute_entropy_loss(
                        entropy,
                        entropy_type=self.cfg.algorithm.entropy_type,
                        loss_mask=entropy_mask,
                        action_dim=self.cfg.actor.model.get("action_dim", 7),
                        batch_size=output_dict["logprobs"].shape[0],
                    )
                    if self.cfg.algorithm.entropy_bonus > 0:
                        loss -= self.cfg.algorithm.entropy_bonus * entropy_loss
            metrics_data["actor/entropy_loss"] = (
                entropy_loss.detach().item() if compute_entropy else 0.0
            )
            if compute_entropy:
                metrics_data["actor/entropy"] = entropy_loss.detach().item()
                metrics_data["actor/entropy_bonus_term"] = (
                    self.cfg.algorithm.entropy_bonus * entropy_loss.detach().item()
                )

            ppo_scaled = loss / self.gradient_accumulation
            with self._measure_phase("ppo_backward"):
                self.grad_scaler.scale(ppo_scaled).backward()
        if self._sft_steps is not None:
            metrics_data["ppo_loss"] = loss.detach()
            append_to_dict(metrics, metrics_data)
            self._accumulate_sft(metrics, is_last)
            return

        total_loss_val = ppo_scaled.detach().item()

        if self.enable_sft_co_train:
            # Run SFT forward+backward in its own paired FSDP cycle so FULL_SHARD
            # with gradient_checkpointing never has two stacked forward graphs live
            # across the same FSDP modules before backward.
            sft_ctx = self.before_micro_batch(self.model, is_last_micro_batch=is_last)
            with sft_ctx:
                with self.amp_context:
                    weighted_sft_loss = self._train_sft_epoch(metrics_data, loss.detach())
                sft_scaled = weighted_sft_loss / self.gradient_accumulation
                self.grad_scaler.scale(sft_scaled).backward()
                total_loss_val += sft_scaled.detach().item()

        metrics_data["actor/total_loss"] = total_loss_val
        append_to_dict(metrics, metrics_data)

    def set_global_step(self, global_step: int) -> None:
        """
        Set the global step for the model, if needed.
        """
        self.version = global_step
        if hasattr(self.model, "set_global_step"):
            self.model.set_global_step(global_step)

    def finish_global_batch(self, metrics: dict[str, list[float]]) -> None:
        self.torch_platform.empty_cache()
        grad_norm, lr_list = self.optimizer_step()
        self.optimizer.zero_grad()
        metric_data = {
            "actor/grad_norm": grad_norm,
            "actor/lr": lr_list[0],
        }
        if len(lr_list) > 1:
            metric_data["critic/lr"] = lr_list[1]
        append_to_dict(metrics, metric_data)


class EmbodiedFSDPActor(EmbodiedPPO, _DistributedActor):
    _distributed = True

    @Worker.timer("actor/compute_adv")
    def compute_advantages_and_returns(self) -> dict[str, torch.Tensor]:
        return super().compute_advantages_and_returns()

    @Worker.timer("run_training")
    def run_training(self) -> dict:
        return super().run_training()
