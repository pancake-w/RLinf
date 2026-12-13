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

"""CPU contract checks for the single-device Oven engine."""

import json
import threading
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from rlinf.runners.colocated_embodied_runner import (
    ColocatedEmbodiedRunner,
    OvenRollouts,
    _validate,
)
from rlinf.utils.checkpoint import inspect_checkpoint_dir
from rlinf.workers.actor.colocated_actor import _FEATURES, ColocatedActor


@pytest.fixture
def config(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2] / "examples/embodiment"
    monkeypatch.setenv("EMBODIED_PATH", str(root))
    with initialize_config_dir(config_dir=str(root / "config"), version_base="1.1"):
        cfg = compose(
            config_name="oven_f4r_ppo_gr00t_n1d7",
            overrides=[
                "runner.colocated_single_gpu=True",
                "runner.val_check_interval=-1",
                "runner.max_epochs=2",
                "runner.save_interval=2",
                "+runner.recovery_save_interval=1",
                "runner.logger.logger_backends=[]",
                "actor.enable_offload=False",
                "actor.model.num_action_chunks=2",
                "actor.model.action_dim=1",
                "env.train.total_num_envs=8",
                "env.train.max_steps_per_rollout_epoch=4",
                "actor.global_batch_size=32",
                "algorithm.rollout_epoch=2",
                "rollout.pipeline_stage_num=4",
            ],
        )
    cfg.runner.logger.log_path = str(tmp_path)
    _validate(cfg)
    return cfg


class Pool:
    def __init__(self, stage, event=None):
        self.stage, self.event = stage, event
        self.resets = self.boundaries = self.step = 0

    def obs(self):
        return {"x": torch.arange(2) + self.stage * 10 + self.step * 2}

    def reset(self):
        self.resets += 1
        return self.obs(), {}

    def update_reset_state_ids(self):
        self.boundaries += 1

    def chunk_step(self, actions, *, final_only):
        assert final_only
        torch.testing.assert_close(actions, self.obs()["x"])
        if self.event:
            if self.stage == 0:
                assert self.event.wait(5), (
                    "Stage 1 did not advance past stalled stage 0"
                )
            elif self.stage == 1 and self.step == 1:
                self.event.set()
        self.step += 1
        terms = torch.tensor([[False, True], [False, False]])
        info = {
            "executed_mask": torch.tensor([[True, False], [True, True]]),
            "final_info": {"episode": {"success_once": torch.tensor([True, False])}},
            "final_observation": {"x": self.obs()["x"] + torch.tensor([1, 0])},
        }
        return [self.obs()], terms.float(), terms, torch.zeros_like(terms), [info]


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.25]))
        self.value_head = torch.nn.Parameter(torch.tensor([0.125]))

    def verify_and_latch_backbone_freeze_status(self, optimizer):
        return True

    def skip_terminal_values(self, batch_size):
        assert batch_size == 2

    def predict_value_batch(self, obs):
        return self.value_head.float() * obs["x"][:, None]

    def predict_action_batch(self, obs, mode):
        assert (
            torch.is_inference_mode_enabled() and not self.training and mode == "train"
        )
        features = obs["x"].bfloat16().reshape(-1, 1, 1)
        return obs["x"], {
            "forward_inputs": {_FEATURES: features},
            "prev_values": self.predict_value_batch(obs),
            "prev_logprobs": (features.float() * self.weight.float()).expand(-1, 2, 1),
        }

    def forward(self, forward_inputs=None, prev_logprobs=None, data=None, **kwargs):
        if data is not None:
            return (data["action"] - self.weight.float()).square().mean()
        x = forward_inputs[_FEATURES].float()
        mask = forward_inputs["executed_mask"].unsqueeze(-1)
        return {
            "logprobs": self.weight.float() * x * mask,
            "prev_logprobs": prev_logprobs,
            "values": self.value_head.float() * x.flatten(),
            "logprob_mask": mask,
        }

    def export_deployment_checkpoint(
        self, path, *, state_dict, sentinel_filename, **kwargs
    ):
        from safetensors.torch import save_file

        path.mkdir(parents=True)
        shard = "model-00001-of-00001.safetensors"
        save_file({"weight": state_dict["weight"]}, path / shard)
        (path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": shard}})
        )
        (path / "config.json").write_text("{}")
        (path / sentinel_filename).write_text(json.dumps({"export_id": "pilot"}))


class Actor(ColocatedActor):
    def _build_sft_data_loader(self):
        self.data_loader = torch.utils.data.DataLoader(
            [{"action": torch.tensor(1.0)}] * 256, batch_size=2
        )
        self.sft_iterator = iter(self.data_loader)
        self._sft_steps = self.gradient_accumulation
        self.sft_loss_weight = self.cfg.actor.sft_loss_weight

    def run_training(self):
        self.metrics = super().run_training()
        return self.metrics


def test_ready_queue(config):
    event = threading.Event()
    pools = [Pool(i, event) for i in range(4)]
    rollouts = OvenRollouts(config, pools)
    model = Policy().bfloat16()
    for update in range(2):
        batch, metrics = rollouts.collect(model)
        assert metrics["env/num_trajectories"] == 16
        assert metrics["env/physics_steps"] == 48
        assert metrics["time/env/stage_busy_max"] > 0
        for step in range(2):
            for epoch in range(2):
                for stage in range(4):
                    i = (epoch * 4 + stage) * 2
                    x = stage * 10 + 8 * update + epoch * 4 + 2 * step
                    assert batch["forward_inputs"][_FEATURES][
                        step, i : i + 2
                    ].flatten().tolist() == [x, x + 1]
                    assert batch["prev_logprobs"][step, i, 1] == 0
                    assert batch["prev_values"][step, i] == x / 8
                    if step == 1:
                        assert batch["prev_values"][2, i] == (x + 3) / 8
        assert all(e.resets == 1 and e.boundaries == (update + 1) * 2 for e in pools)


def test_local_updates_and_resume(config):
    actor = Actor(config, Policy())
    runner = ColocatedEmbodiedRunner(config, actor)
    runner.run([Pool(i) for i in range(4)])
    assert runner.global_step == 2 and actor.optimizer_steps == 4
    assert actor.metrics["actor/rollout_train_logprob_gap"] == 0.0
    assert actor.metrics["actor/sft_consumed_windows"] == 64
    path = runner._checkpoints_root() / "global_step_2"
    assert inspect_checkpoint_dir(path, save_interval=2, max_steps=2).valid
    assert (path / "actor/deploy_gr00t/.export_complete").exists()
    restored = Actor(config, Policy())
    config.runner.resume_dir = str(path)
    ColocatedEmbodiedRunner(config, restored).run([Pool(i) for i in range(4)])
    assert restored.optimizer_steps == 4
    assert restored.sft_windows == 128
    for key, master in actor.masters.items():
        torch.testing.assert_close(master, restored.masters[key], rtol=0, atol=0)
        assert master.item() != (0.25 if key == "weight" else 0.125)
        torch.testing.assert_close(
            actor.optimizer.state[master],
            restored.optimizer.state[restored.masters[key]],
            rtol=0,
            atol=0,
        )


def test_fsdp_no_shard_loss_and_gradients(config):
    from contextlib import nullcontext
    from copy import deepcopy

    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
    )
    from torch.distributed.fsdp import (
        MixedPrecision,
        ShardingStrategy,
    )
    from torch.testing._internal.distributed.fake_pg import FakeStore

    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedPPO

    local = Actor(config, Policy())
    local._build_sft_data_loader()
    rollouts = OvenRollouts(config, [Pool(i) for i in range(4)])
    local.rollout_batch, _ = rollouts.collect(local.model)
    local.compute_advantages_and_returns()
    ref = Actor(config, Policy())
    ref._build_sft_data_loader()
    ref.rollout_batch = deepcopy(local.rollout_batch)
    grads = []

    def capture(model):
        def step():
            grads.append([p.grad.float().clone() for p in model])
            for p in model:
                p.grad = None
            return 0.0, [0.0]

        return step

    local.optimizer_step = capture(local.live)
    metrics = local.run_training()
    torch.distributed.init_process_group(
        "fake", store=FakeStore(), rank=0, world_size=1
    )
    try:
        ref.model = FSDP(
            Policy(),
            device_id=torch.device("cpu"),
            use_orig_params=True,
            sharding_strategy=ShardingStrategy.NO_SHARD,
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
                cast_root_forward_inputs=False,
            ),
        )
        ref.before_micro_batch = lambda model, is_last_micro_batch: (
            nullcontext() if is_last_micro_batch else model.no_sync()
        )
        ref.optimizer = torch.optim.AdamW(ref.model.parameters())
        ref.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(ref.optimizer, lambda _: 1)
        ref.optimizer_step = capture(list(ref.model.parameters()))
        ref.train_micro_batch = EmbodiedPPO.train_micro_batch.__get__(ref)
        expected = EmbodiedPPO.run_training(ref)
        for name in (
            "ppo_loss",
            "sft_loss",
            "actor/total_loss",
            "actor/rollout_train_logprob_gap",
        ):
            assert metrics[name] == expected[name]
        torch.testing.assert_close(grads[:2], grads[2:], rtol=0, atol=0)
    finally:
        torch.distributed.destroy_process_group()


def test_local_verification_precedes_adam(config):
    actor = Actor(config, Policy())
    actor._build_sft_data_loader()
    actor.rollout_batch, _ = OvenRollouts(config, [Pool(i) for i in range(4)]).collect(
        actor.model
    )
    actor.compute_advantages_and_returns()
    actor.rollout_batch["prev_logprobs"][0, 0, 0, 0] += 0.001
    with pytest.raises(ValueError, match="verification failed before optimizer_step"):
        actor.run_training()
    assert actor.optimizer_steps == 0 and not actor.optimizer.state
    assert all(p.grad is None for p in actor.live)


def test_async_publication(config, tmp_path):
    from omegaconf import open_dict

    with open_dict(config.runner):
        config.runner.async_eval_notify_on_save = True
    config.runner.save_interval = 1
    runner = ColocatedEmbodiedRunner(config, Actor(config, Policy()))
    runner.run([Pool(i) for i in range(4)])
    ready = json.loads((tmp_path / "ASYNC_EVAL_READY_step_1.json").read_text())
    assert ready["async_non_blocking"] and ready["export_id"] == "pilot"
    assert (tmp_path / "AWAITING_FINAL_AUDIT_step_2.json").is_file()


def test_invalid_budget_and_guard(config):
    config.algorithm.max_recompute_logprob_gap = 0.0001
    with pytest.raises(ValueError, match="exact"):
        _validate(config)
    config.algorithm.max_recompute_logprob_gap = 0.0
    config.rollout.pipeline_stage_num = 3
    with pytest.raises(ValueError, match="microbatches"):
        _validate(config)


def test_recovery_resume(config):
    # Interrupt before update two. The rolling DCP should be usable before
    # the first formal checkpoint has ever been published.
    class StopPool(Pool):
        def chunk_step(self, *args, **kwargs):
            if self.boundaries == 2:
                raise RuntimeError("interrupt")
            return super().chunk_step(*args, **kwargs)

    runner = ColocatedEmbodiedRunner(config, Actor(config, Policy()))
    with pytest.raises(RuntimeError, match="interrupt"):
        runner.run([StopPool(i) for i in range(4)])
    path = runner._checkpoints_root() / "global_step_1"
    assert (path / "actor/.recovery_complete").exists()
    assert not (path / "actor/deploy_gr00t").exists()
    config.runner.resume_dir = str(path)
    actor = Actor(config, Policy())
    resumed = ColocatedEmbodiedRunner(config, actor)
    resumed.run([Pool(i) for i in range(4)])
    assert resumed.global_step == 2 and actor.optimizer_steps == 4
    assert actor.metrics["actor/rollout_train_logprob_gap"] == 0.0
