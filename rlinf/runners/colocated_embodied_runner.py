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

"""Single-device Oven PPO without Ray channels or a second policy."""

import os
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from queue import SimpleQueue

import numpy as np
import torch
from omegaconf import DictConfig

from rlinf.models import get_model
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.scheduler import Worker
from rlinf.workers.actor.colocated_actor import ColocatedActor


def _validate(cfg):
    actor, algo, env = cfg.actor, cfg.algorithm, cfg.env.train
    head = actor.model.rl_head_config
    if (
        int(os.environ.get("WORLD_SIZE", "1")) != 1
        or cfg.cluster.num_nodes != 1
        or actor.model.model_type != "gr00t_n1d7"
        or env.env_type != "r2s2r_oven"
        or actor.model.precision != "fp32"
        or actor.model.obs_converter_type != "r2s2r_oven"
        or head.stochastic_denoise_step != "last"
        or head.joint_logprob
        or actor.enable_offload
        or cfg.runner.val_check_interval > 0
        or not env.auto_reset
        or env.ignore_terminations
        or algo.filter_rewards
        or algo.adv_type != "gae"
        or algo.loss_type != "actor_critic"
        or algo.reward_type != "chunk_level"
        or algo.group_size != 1
        or actor.optim.get("lr_scheduler", "constant") != "constant"
        or actor.optim.critic_warmup_steps
        or cfg.reward.use_reward_model
        or not head.cache_frozen_backbone_features
        or not head.disable_dropout
        or not algo.verify_logprob_in_first_epoch
        or algo.recompute_logprobs
        or algo.max_recompute_logprob_gap != 0
    ):
        raise ValueError(
            "Local mode requires single-device Oven PPO, external eval, resident actor and exact frozen-feature replay"
        )
    stages = cfg.rollout.pipeline_stage_num
    chunks, rem = divmod(env.max_steps_per_rollout_epoch, actor.model.num_action_chunks)
    if (
        rem
        or stages < 1
        or actor.micro_batch_size < 1
        or head.rollout_micro_batch_size != actor.micro_batch_size
        or env.total_num_envs % (stages * actor.micro_batch_size)
        or chunks * env.total_num_envs * algo.rollout_epoch != actor.global_batch_size
    ):
        raise ValueError(
            "Expected full matched inference and PPO microbatches and one global batch per epoch"
        )


class OvenRollouts:
    """Feed ready stages to one inference thread and address replay by time and lane."""

    def __init__(self, cfg: DictConfig, envs: list):
        self.envs = envs
        self.obs = [env.reset()[0] for env in envs]
        self.steps = (
            cfg.env.train.max_steps_per_rollout_epoch
            // cfg.actor.model.num_action_chunks
        )
        self.width = cfg.env.train.total_num_envs // len(envs)
        self.epochs = cfg.algorithm.rollout_epoch

    def collect(self, model: torch.nn.Module) -> tuple[dict, dict]:
        """Run at most one chunk per pool concurrently. Keep post-reset observations."""
        model.eval()
        ready = SimpleQueue()
        stages = len(self.envs)
        columns = self.epochs * stages * self.width
        batch = {"forward_inputs": {}}
        episodes = defaultdict(list)
        predict_time = ready_wait = 0.0
        busy = [0.0] * stages

        def interact(stage, actions):
            start = time.perf_counter()
            result = self.envs[stage].chunk_step(actions, final_only=True)
            busy[stage] += time.perf_counter() - start
            return result

        def write(dest, key, tensor, step, lanes):
            if key not in dest:
                length = self.steps + int(key in ("dones", "prev_values"))
                dest[key] = torch.empty(
                    (length, columns, *tensor.shape[1:]),
                    dtype=tensor.dtype,
                    pin_memory=tensor.is_cuda,
                )
                if key == "dones":
                    dest[key][0].zero_()
            dest[key][step, lanes].copy_(tensor, non_blocking=True)

        def dispatch(stage, index):
            nonlocal predict_time
            epoch, step = divmod(index, self.steps)
            start = (epoch * stages + stage) * self.width
            lanes = slice(start, start + self.width)
            begin = time.perf_counter()
            with torch.inference_mode():
                actions, output = model.predict_action_batch(
                    self.obs[stage], mode="train"
                )
            predict_time += time.perf_counter() - begin
            future = pool.submit(interact, stage, actions)
            future.add_done_callback(lambda f: ready.put((stage, index, lanes, f)))
            for key, value in output["forward_inputs"].items():
                write(batch["forward_inputs"], key, value, step, lanes)
            for key in ("prev_logprobs", "prev_values"):
                write(batch, key, output[key], step, lanes)

        with ThreadPoolExecutor(max_workers=stages) as pool:
            for stage in range(stages):
                dispatch(stage, 0)
            for _ in range(stages * self.steps * self.epochs):
                waiting = time.perf_counter()
                stage, index, lanes, future = ready.get()
                ready_wait += time.perf_counter() - waiting
                obs, rewards, terms, truncs, infos = future.result()
                step = index % self.steps
                self.obs[stage], info = obs[-1], infos[-1]
                # Oven deadlines are terminal failures, never time-limit truncations.
                if truncs.any():
                    raise ValueError(
                        "Unexpected Oven truncation requiring value bootstrap"
                    )
                write(batch, "rewards", rewards, step, lanes)
                write(batch, "dones", terms, step + 1, lanes)
                write(
                    batch["forward_inputs"],
                    "executed_mask",
                    info["executed_mask"],
                    step,
                    lanes,
                )
                if "final_info" in info:
                    for key, values in info["final_info"]["episode"].items():
                        episodes[key].append(values[terms[:, -1]])
                if step + 1 == self.steps:
                    begin = time.perf_counter()
                    with torch.inference_mode():
                        values = model.predict_value_batch(
                            info.get("final_observation", self.obs[stage])
                        )
                    predict_time += time.perf_counter() - begin
                    write(batch, "prev_values", values, step + 1, lanes)
                    self.envs[stage].update_reset_state_ids()
                elif "final_info" in info:
                    model.skip_terminal_values(self.width)
                if index + 1 < self.steps * self.epochs:
                    dispatch(stage, index + 1)

        if batch["prev_logprobs"].is_pinned():
            Worker.torch_platform.current_stream().synchronize()
        mask = batch["forward_inputs"]["executed_mask"]
        batch["prev_logprobs"].masked_fill_(~mask.unsqueeze(-1), 0)
        metrics = {
            f"env/{key}": torch.cat(seq).float().mean().item()
            for key, seq in episodes.items()
        }
        metrics["env/num_trajectories"] = int(batch["dones"].sum())
        metrics["env/physics_steps"] = int(mask.sum())
        metrics["time/env/stage_busy_max"] = max(busy)
        metrics["time/rollout/predict"] = predict_time
        metrics["time/rollout/ready_wait"] = ready_wait
        return batch, metrics


class ColocatedEmbodiedRunner(EmbodiedRunner):
    """Reuse the normal logging, pause protocol and two-phase checkpoint publisher."""

    def __init__(self, cfg: DictConfig, actor: ColocatedActor):
        self.cfg, self.actor = cfg, actor
        self._init_run_state()

    def _load_actor_checkpoint(self, actor_checkpoint_path: str) -> None:
        self.actor.load_checkpoint(actor_checkpoint_path)

    def _save_actor_checkpoint(self, path: str, step: int, **kwargs) -> None:
        self.actor.save_checkpoint(path, step, **kwargs)

    def run(self, envs: list) -> None:
        """Run blocking updates, draining every stage before switching to training."""
        try:
            self._resume_actor()
            if (
                not self._reconcile_resume_hold_and_pause()
                or self.global_step >= self.max_steps
            ):
                return
            if self.actor.enable_sft_co_train:
                self.actor._build_sft_data_loader()
            rollouts = OvenRollouts(self.cfg, envs)
            profile = self.cfg.actor.profile_update and self.actor.device.type == "cuda"
            start_step, start_time = self.global_step, time.time()
            for step in range(start_step, self.max_steps):
                self.actor.set_global_step(step)
                if profile:
                    self.actor.torch_platform.reset_peak_memory_stats()
                begin = time.perf_counter()
                self.actor.rollout_batch, metrics = rollouts.collect(self.actor.model)
                metrics["time/generate_rollouts"] = time.perf_counter() - begin
                if profile:
                    metrics["rollout/peak_allocated_gib"] = (
                        self.actor.torch_platform.max_memory_allocated() / 2**30
                    )
                    metrics["rollout/peak_reserved_gib"] = (
                        self.actor.torch_platform.max_memory_reserved() / 2**30
                    )
                rollout = self.actor.compute_advantages_and_returns()
                metrics.update({f"rollout/{k}": v for k, v in rollout.items()})
                training = time.perf_counter()
                train = self.actor.run_training()
                metrics.update({f"train/{k}": v for k, v in train.items()})
                metrics["time/actor_training"] = time.perf_counter() - training
                metrics["time/step"] = time.perf_counter() - begin
                self.global_step += 1
                self.metric_logger.log(metrics, step)
                self.print_metrics_table_async(
                    step, self.max_steps, start_time, metrics, start_step
                )
                self._enforce_step_guards(metrics)
                if self._has_active_abort_before_save() or not self._maybe_checkpoint():
                    break
                if not self._maybe_hold_for_checkpoint_approval():
                    break
        finally:
            self._finish_run()


def _feature_only(module, args, kwargs):
    # GR00T consumes only decoder activations. Avoid a B x 202 x vocab projection.
    return args, {**kwargs, "use_cache": False, "logits_to_keep": 1}


def run_colocated(cfg: DictConfig) -> None:
    """Enter the single-GPU path before distributed placement or Ray initialization."""
    from rlinf.envs.sim.maniskill.r2s2r_oven_env import R2S2ROvenEnv

    _validate(cfg)
    if Worker.torch_device_type != "cuda" or Worker.torch_platform.device_count() != 1:
        raise ValueError("Expected one visible CUDA device for colocated training")
    random.seed(cfg.actor.seed)
    np.random.seed(cfg.actor.seed)
    torch.manual_seed(cfg.actor.seed)
    model = get_model(cfg.actor.model)
    if cfg.actor.fsdp_config.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.backbone.model.register_forward_pre_hook(_feature_only, with_kwargs=True)
    actor = ColocatedActor(cfg, model)
    core = model.backbone.model.model
    actor.logger.info(
        "Local GR00T dtype=%s, FP32 matmul=%s, vision=%s, text=%s, autocast=%s, DiT SDPA=%s",
        model.dtype,
        torch.get_float32_matmul_precision(),
        core.visual.config._attn_implementation,
        core.language_model.config._attn_implementation,
        torch.is_autocast_enabled(),
        os.environ.get("GR00T_DIT_SDPA_MODE", "auto"),
    )
    stages = cfg.rollout.pipeline_stage_num
    width = cfg.env.train.total_num_envs // stages
    with ExitStack() as stack:
        envs = []
        for stage in range(stages):
            env = R2S2ROvenEnv(cfg.env.train, width, stage, stages, None)
            stack.callback(env.close)
            envs.append(env)
        ColocatedEmbodiedRunner(cfg, actor).run(envs)
