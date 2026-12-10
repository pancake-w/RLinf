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

import logging
import os
import queue
import threading
import time
from collections import defaultdict
from typing import TYPE_CHECKING, Union

from omegaconf.dictconfig import DictConfig

from rlinf.data.schema.embodied_trajectory import (
    select_trajectory_collector,
    select_trajectory_dispatcher,
)
from rlinf.scheduler import Channel
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.checkpoint import parse_global_step_from_checkpoint_path
from rlinf.utils.distributed import ScopedTimer
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.metric_utils import compute_evaluate_metrics, print_metrics_table
from rlinf.utils.runner_utils import check_progress
from rlinf.utils.timers import Timer

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from rlinf.workers.actor.async_fsdp_sac_policy_worker import (
        AsyncEmbodiedSACFSDPPolicy,
    )
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
    from rlinf.workers.actor.fsdp_nft_policy_worker import EmbodiedNFTFSDPPolicy
    from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy
    from rlinf.workers.env.async_env_worker import AsyncEnvWorker
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.reward.reward_worker import EmbodiedRewardWorker
    from rlinf.workers.rollout.hf.async_huggingface_worker import (
        AsyncMultiStepRolloutWorker,
    )
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


class EmbodiedRunner:
    def __init__(
        self,
        cfg: DictConfig,
        actor: Union[
            "EmbodiedFSDPActor",
            "EmbodiedNFTFSDPPolicy",
            "EmbodiedSACFSDPPolicy",
            "AsyncEmbodiedSACFSDPPolicy",
        ],
        rollout: Union["MultiStepRolloutWorker", "AsyncMultiStepRolloutWorker"],
        env: Union["EnvWorker", "AsyncEnvWorker"],
        reward: Union["EmbodiedRewardWorker"] = None,
        critic=None,
    ):
        self.cfg = cfg
        self.actor = actor
        self.rollout = rollout
        self.env = env
        self.critic = critic
        self.reward = reward
        self.weight_sync_interval = self.cfg.runner.weight_sync_interval
        self.overlap_env_bootstrap = bool(
            self.cfg.runner.get("overlap_env_bootstrap", False)
        )

        # Step-gated profiling: ``cluster.profiling.steps`` lists the global step
        profiling_raw = self.cfg.cluster.get("profiling", None)
        profiling_enabled = profiling_raw is not None and bool(
            profiling_raw.get("enabled", True)
        )
        profile_steps_raw = (
            profiling_raw.get("steps", None) if profiling_enabled else None
        )
        self._profile_all_steps = profiling_enabled and profile_steps_raw is None
        self._profile_steps: set[int] | None = (
            {int(s) for s in profile_steps_raw}
            if profile_steps_raw is not None
            else None
        )

        # Data channels
        self.env_channel = Channel.create("Env")
        self.rollout_channel = Channel.create("Rollout")
        # Trajectory assembly runs on the channel worker, so neither the env
        # nor the rollout worker has to hold partial trajectory state.
        self.actor_channel = Channel.create(
            "Actor",
            collector=select_trajectory_collector(self.cfg),
            dispatcher=select_trajectory_dispatcher(self.cfg),
            cfg=self.cfg,
            producers=[self.rollout],
            consumers=[self.actor],
        )
        if self.reward is not None:
            self.reward_channel = Channel.create("Reward")
        else:
            self.reward_channel = None

        # this timer checks if we should stop training
        self.run_timer = Timer(None)  # Timer that checks if we should stop training

        self.consumed_samples = 0
        # the step here is GRPO step
        self.global_step = 0

        # compute `max_steps`
        self.set_max_steps()

        self.timer = ScopedTimer(reduction="max", sync_cuda=False)

        self.logger = get_logger()
        self.metric_logger = MetricLogger(cfg)
        self.enable_per_worker_metric_log = bool(
            self.cfg.runner.get("per_worker_log", False)
        )

        # Async logging setup
        self.log_queue = queue.Queue()
        self.log_thread = threading.Thread(target=self._log_worker, daemon=True)
        self.log_thread.start()

    def _log_worker(self):
        """Background thread for processing log messages."""
        while True:
            task = self.log_queue.get()
            try:
                if task is None:
                    return
                log_func, args = task
                log_func(*args)
            except Exception:
                self.logger.exception("Logging callback failed.")
            finally:
                self.log_queue.task_done()

    def print_metrics_table_async(
        self,
        step: int,
        total_steps: int,
        start_time: float,
        metrics: dict,
        start_step: int = 0,
    ):
        """Async version that puts table printing in queue."""
        self.log_queue.put(
            (
                print_metrics_table,
                (
                    step,
                    total_steps,
                    start_time,
                    metrics,
                    start_step,
                    self.metric_logger.log_path,
                ),
            )
        )

    def init_workers(self):
        # create worker in order to decrease the maximum memory usage
        rollout_handle = self.rollout.init_worker()
        env_handle = self.env.init_worker()

        if self.reward is not None:
            self.reward.init_worker().wait()

        rollout_handle.wait()
        env_handle.wait()
        self.actor.init_worker().wait()

        resume_dir = self.cfg.runner.get("resume_dir", None)
        if resume_dir is None:
            return

        self.logger.info(f"Resuming training from checkpoint directory {resume_dir}.")
        self._resumed_from_dir = str(resume_dir)
        self.global_step = parse_global_step_from_checkpoint_path(resume_dir)
        actor_checkpoint_path = os.path.join(resume_dir, "actor")
        assert os.path.exists(actor_checkpoint_path), (
            f"resume_dir {actor_checkpoint_path} does not exist."
        )
        self.actor.load_checkpoint(actor_checkpoint_path).wait()

    def update_rollout_weights(self):
        rollout_handle: Handle = self.rollout.sync_model_from_actor()
        actor_handle: Handle = self.actor.sync_model_to_rollout()
        actor_handle.wait()
        rollout_handle.wait()

    def evaluate(self):
        env_handle: Handle = self.env.evaluate(
            input_channel=self.env_channel,
            rollout_channel=self.rollout_channel,
        )
        rollout_handle: Handle = self.rollout.evaluate(
            input_channel=self.rollout_channel,
            output_channel=self.env_channel,
        )
        env_results = env_handle.wait()
        rollout_handle.wait()
        eval_metrics_list = [results for results in env_results if results is not None]
        eval_metrics = compute_evaluate_metrics(eval_metrics_list)
        return eval_metrics

    def _log_ranked_metrics(
        self,
        metrics_list: list[dict] | None,
        step: int,
        prefix: str,
        worker_group_name: str,
        add_prefix: bool = True,
    ):
        if not self.enable_per_worker_metric_log or not metrics_list:
            return
        for rank, metrics in enumerate(metrics_list):
            if not metrics:
                continue
            metrics_to_log = (
                {f"{prefix}/{k}": v for k, v in metrics.items()}
                if add_prefix
                else metrics
            )
            self.metric_logger.log(
                data=metrics_to_log,
                step=step,
                worker_group_name=worker_group_name,
                rank=rank,
            )

    def _aggregate_numeric_metrics(self, metrics_list: list[dict] | None) -> dict:
        if not metrics_list:
            return {}
        merged_metrics = defaultdict(list)
        for metrics in metrics_list:
            if not metrics:
                continue
            for key, value in metrics.items():
                merged_metrics[key].append(value)
        return {
            key: (sum(values) / len(values))
            for key, values in merged_metrics.items()
            if values
        }

    def _process_ranked_numeric_results(
        self, results: list[dict], metric_field: str
    ) -> tuple[dict, list[dict]]:
        metric_list: list[dict] = []
        per_rank_metrics: dict[int, list[dict]] = defaultdict(list)
        for result in results:
            metrics = result.get(metric_field, None)
            if not metrics:
                continue
            metric_list.append(metrics)
            rank = result.get("rank", None)
            if rank is not None:
                per_rank_metrics[int(rank)].append(metrics)

        aggregated_metrics = self._aggregate_numeric_metrics(metric_list)
        ranked_metrics_list: list[dict] = []
        if per_rank_metrics:
            max_rank = max(per_rank_metrics.keys())
            ranked_metrics_list = [{} for _ in range(max_rank + 1)]
            for rank, metrics_list in per_rank_metrics.items():
                ranked_metrics_list[rank] = self._aggregate_numeric_metrics(
                    metrics_list
                )
        return aggregated_metrics, ranked_metrics_list

    def _process_ranked_eval_results(
        self, results: list[dict], metric_field: str
    ) -> tuple[dict, list[dict]]:
        metric_list: list[dict] = []
        per_rank_metrics: dict[int, list[dict]] = defaultdict(list)
        for result in results:
            metrics = result.get(metric_field, None)
            if not metrics:
                continue
            metric_list.append(metrics)
            rank = result.get("rank", None)
            if rank is not None:
                per_rank_metrics[int(rank)].append(metrics)

        aggregated_metrics = (
            compute_evaluate_metrics(metric_list) if metric_list else {}
        )
        ranked_metrics_list: list[dict] = []
        if per_rank_metrics:
            max_rank = max(per_rank_metrics.keys())
            ranked_metrics_list = [{} for _ in range(max_rank + 1)]
            for rank, metrics_list in per_rank_metrics.items():
                ranked_metrics_list[rank] = compute_evaluate_metrics(metrics_list)
        return aggregated_metrics, ranked_metrics_list

    @staticmethod
    def _split_pipeline_actor_results(
        results: list[dict] | None,
    ) -> tuple[list[dict], list[dict]]:
        if not results:
            return [], []
        rollout_metrics = [result.get("rollout_metrics", {}) for result in results]
        training_metrics = [result.get("training_metrics", {}) for result in results]
        return rollout_metrics, training_metrics

    def _maybe_eval_and_checkpoint(self, step: int) -> dict:
        run_val, save_model, _ = check_progress(
            self.global_step,
            self.max_steps,
            self.cfg.runner.val_check_interval,
            self.cfg.runner.save_interval,
            1.0,
            run_time_exceeded=False,
        )

        eval_metrics = {}
        if run_val:
            with self.timer("eval"):
                self.update_rollout_weights()
                eval_metrics = self.evaluate()
                eval_metrics = {f"eval/{k}": v for k, v in eval_metrics.items()}
                self.metric_logger.log(data=eval_metrics, step=step)

        self._last_saved_step = None

        if save_model:
            self._save_checkpoint()
            self._last_saved_step = int(self.global_step)

        return eval_metrics

    def _write_atomic_runner_json(self, filename: str, payload: dict) -> str:
        import json
        from pathlib import Path

        out_dir = Path(str(self.cfg.runner.logger.log_path))
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_dir / f".{filename}.tmp"
        dst = out_dir / filename
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp, dst)
        return str(dst)

    def _enforce_step_guards(self, logging_metrics: dict) -> None:
        """Enforce in-process stop/pause invariants immediately after each update."""
        import math

        step_num = int(self.global_step)
        if bool(self.cfg.runner.get("fail_on_nonfinite_metrics", False)):
            checked_keys = (
                "train/actor/total_loss",
                "train/actor/policy_loss",
                "train/actor/approx_kl",
                "train/actor/clip_fraction",
                "train/actor/grad_norm",
                "train/critic/value_loss",
                "train/sft_loss",
                "train/ppo_loss",
            )
            bad = {}
            for key in checked_keys:
                if key in logging_metrics:
                    val = float(logging_metrics[key])
                    if not math.isfinite(val):
                        bad[key] = repr(logging_metrics[key])
            if bad:
                reason = {
                    "action": "STOP",
                    "reason": "nonfinite_metric",
                    "global_step": step_num,
                    "bad_metrics": bad,
                }
                self._write_atomic_runner_json("PAUSE_REASON.json", reason)
                raise RuntimeError(f"Non-finite training metric(s) at step {step_num}: {bad}")

        max_kl = self.cfg.runner.get("max_update_approx_kl", None)
        if max_kl is not None and "train/actor/approx_kl" in logging_metrics:
            kl_val = float(logging_metrics["train/actor/approx_kl"])
            if not math.isfinite(kl_val) or kl_val > float(max_kl):
                reason = {
                    "action": "PAUSE",
                    "reason": "approx_kl_exceeded",
                    "global_step": step_num,
                    "value": kl_val,
                    "threshold": float(max_kl),
                }
                self._write_atomic_runner_json("PAUSE_REASON.json", reason)
                raise RuntimeError(
                    f"Paused at step {step_num}: train/actor/approx_kl={kl_val:.6f} > {float(max_kl):.6f}"
                )

        max_clip = self.cfg.runner.get("max_update_clip_fraction", None)
        if max_clip is not None and "train/actor/clip_fraction" in logging_metrics:
            clip_val = float(logging_metrics["train/actor/clip_fraction"])
            if not math.isfinite(clip_val) or clip_val > float(max_clip):
                reason = {
                    "action": "PAUSE",
                    "reason": "clip_fraction_exceeded",
                    "global_step": step_num,
                    "value": clip_val,
                    "threshold": float(max_clip),
                }
                self._write_atomic_runner_json("PAUSE_REASON.json", reason)
                raise RuntimeError(
                    f"Paused at step {step_num}: train/actor/clip_fraction={clip_val:.6f} > {float(max_clip):.6f}"
                )

        block_n = self.cfg.runner.get("zero_progress_block_steps", None)
        if block_n is not None and int(block_n) > 0:
            raw_n_traj = logging_metrics.get("env/num_trajectories", 0.0)
            raw_succ = logging_metrics.get(
                "env/success_once",
                logging_metrics.get("env/cross_boundary_success", 0.0),
            )
            n_traj = 0.0 if raw_n_traj is None else float(raw_n_traj)
            succ_rate = 0.0 if raw_succ is None else float(raw_succ)
            if not math.isfinite(n_traj) or not math.isfinite(succ_rate):
                reason = {
                    "action": "STOP",
                    "reason": "nonfinite_progress_metric",
                    "global_step": step_num,
                    "env/num_trajectories": repr(raw_n_traj),
                    "env/success_rate": repr(raw_succ),
                }
                self._write_atomic_runner_json("PAUSE_REASON.json", reason)
                raise RuntimeError(
                    f"Non-finite progress metric at step {step_num}: "
                    f"num_trajectories={raw_n_traj!r}, success_rate={raw_succ!r}"
                )
            self._guard_block_completions = getattr(self, "_guard_block_completions", 0.0) + n_traj
            self._guard_block_successes = getattr(self, "_guard_block_successes", 0.0) + (n_traj * succ_rate)
            self._guard_block_updates = getattr(self, "_guard_block_updates", 0) + 1
            if self._guard_block_updates >= int(block_n):
                comps = self._guard_block_completions
                succs = self._guard_block_successes
                self._guard_block_completions = 0.0
                self._guard_block_successes = 0.0
                self._guard_block_updates = 0
                if (
                    not math.isfinite(comps)
                    or not math.isfinite(succs)
                    or comps <= 0.0
                    or succs <= 0.0
                ):
                    reason = {
                        "action": "PAUSE",
                        "reason": "zero_completions_or_successes_in_block",
                        "global_step": step_num,
                        "block_steps": int(block_n),
                        "block_completions": comps,
                        "block_successes": succs,
                    }
                    self._write_atomic_runner_json("PAUSE_REASON.json", reason)
                    raise RuntimeError(
                        f"Paused at step {step_num}: {int(block_n)}-update block had "
                        f"completions={comps:.1f}, successes={succs:.1f}"
                    )

    @staticmethod
    def _is_valid_checkpoint_approval(
        data: object, expected_step: int, expected_export_id: str
    ) -> bool:
        return (
            isinstance(data, dict)
            and type(data.get("step")) is int
            and data.get("step") == int(expected_step)
            and isinstance(expected_export_id, str)
            and bool(expected_export_id)
            and isinstance(data.get("export_id"), str)
            and data.get("export_id") == expected_export_id
            and data.get("gate_continue_pass") is True
            and data.get("astra_verdict") == "GO"
        )

    def _reconcile_resume_hold_and_pause(self) -> bool:
        """Enforce pending PAUSE_REASON, ABORT, or checkpoint approval BEFORE any resumed rollout.

        Returns True to proceed with training loop, False to abort cleanly.
        """
        from pathlib import Path

        out_dir = Path(str(self.cfg.runner.logger.log_path))
        pause_path = out_dir / "PAUSE_REASON.json"
        if pause_path.is_file():
            raise RuntimeError(
                f"Refusing to start/resume while unresolved pause file exists: "
                f"{pause_path} ({pause_path.read_text().strip()})"
            )

        if int(self.global_step) <= 0 or not bool(
            self.cfg.runner.get("hold_after_save_for_approval", False)
        ):
            return True

        step_now = int(self.global_step)
        abort_path = out_dir / f"ABORT_step_{step_now}.json"
        if abort_path.is_file():
            self.logger.warning(
                "[CHECKPOINT_HOLD] Abort marker present on resume at step %d: %s",
                step_now,
                abort_path.read_text(),
            )
            return False

        save_interval = int(self.cfg.runner.get("save_interval", -1) or -1)
        await_path = out_dir / f"AWAITING_APPROVAL_step_{step_now}.json"
        at_checkpoint_boundary = (
            (save_interval > 0 and step_now % save_interval == 0)
            or await_path.is_file()
        )
        if at_checkpoint_boundary:
            self._last_saved_step = step_now
            return self._maybe_hold_for_checkpoint_approval()
        return True

    def _maybe_hold_for_checkpoint_approval(self) -> bool:
        """Block after checkpoint save until n200 gate_continue_pass + Astra GO approval file arrives.

        Returns True to continue training, False to abort cleanly.
        """
        saved_step = getattr(self, "_last_saved_step", None)
        self._last_saved_step = None
        if saved_step is None or not bool(
            self.cfg.runner.get("hold_after_save_for_approval", False)
        ):
            return True

        import json
        from pathlib import Path

        out_dir = Path(str(self.cfg.runner.logger.log_path))
        default_ckpt_dir = (
            out_dir
            / str(self.cfg.runner.logger.experiment_name)
            / f"checkpoints/global_step_{saved_step}"
        )
        resumed_dir = getattr(self, "_resumed_from_dir", None)
        if (
            resumed_dir
            and parse_global_step_from_checkpoint_path(resumed_dir) == int(saved_step)
            and Path(resumed_dir).is_dir()
        ):
            ckpt_dir = Path(resumed_dir)
        else:
            ckpt_dir = default_ckpt_dir
        deploy_dir = ckpt_dir / "actor" / "deploy_gr00t"
        sentinel = deploy_dir / ".export_complete"
        if not sentinel.is_file():
            raise RuntimeError(
                f"Checkpoint export at step {saved_step} missing atomic sentinel: {sentinel}"
            )
        try:
            sentinel_meta = json.loads(sentinel.read_text())
        except Exception as exc:
            raise RuntimeError(
                f"Checkpoint export at step {saved_step} has unreadable sentinel {sentinel}: {exc}"
            ) from exc
        export_id = sentinel_meta.get("export_id") if isinstance(sentinel_meta, dict) else None
        if not isinstance(export_id, str) or not export_id.strip():
            raise RuntimeError(
                f"Checkpoint export at step {saved_step} missing valid export_id in {sentinel}: {sentinel_meta!r}"
            )

        payload = {
            "global_step": int(saved_step),
            "max_steps": int(self.max_steps),
            "checkpoint_dir": str(ckpt_dir),
            "deploy_gr00t_dir": str(deploy_dir),
            "export_complete": True,
            "export_id": export_id,
            "requires": {
                "step": int(saved_step),
                "export_id": export_id,
                "frozen_n200_vid8_gate_continue_pass": True,
                "min_successes_out_of_200": 120,
                "astra_verdict": "GO",
            },
        }
        if int(saved_step) >= int(self.max_steps):
            self._write_atomic_runner_json(
                f"AWAITING_FINAL_AUDIT_step_{saved_step}.json", payload
            )
            self.logger.info(
                "[CHECKPOINT_HOLD] Final step %d (export_id=%s) saved & marked awaiting final n200 + Astra acceptance.",
                saved_step,
                export_id,
            )
            return True

        await_path = self._write_atomic_runner_json(
            f"AWAITING_APPROVAL_step_{saved_step}.json", payload
        )
        approve_path = out_dir / f"APPROVED_step_{saved_step}.json"
        abort_path = out_dir / f"ABORT_step_{saved_step}.json"
        poll_s = float(self.cfg.runner.get("approval_poll_interval_s", 15.0))
        self.logger.info(
            "[CHECKPOINT_HOLD] Holding BEFORE step %d (%s, export_id=%s). Waiting for %s (step=%d, export_id=%s, gate_continue_pass=true, astra_verdict='GO') or %s.",
            saved_step + 1,
            await_path,
            export_id,
            approve_path,
            saved_step,
            export_id,
            abort_path,
        )
        while True:
            if abort_path.is_file():
                self.logger.warning(
                    "[CHECKPOINT_HOLD] Abort marker detected at step %d: %s",
                    saved_step,
                    abort_path.read_text(),
                )
                return False
            if approve_path.is_file():
                try:
                    data = json.loads(approve_path.read_text())
                except Exception:
                    time.sleep(1.0)
                    continue
                if self._is_valid_checkpoint_approval(data, saved_step, export_id):
                    self.logger.info(
                        "[CHECKPOINT_HOLD] Approval verified for step %d (export_id=%s, %s). Resuming into step %d.",
                        saved_step,
                        export_id,
                        data,
                        saved_step + 1,
                    )
                    return True
                self.logger.warning(
                    "[CHECKPOINT_HOLD] Ignoring invalid/stale approval file %s (expected step=%d, export_id=%s): %s",
                    approve_path,
                    saved_step,
                    export_id,
                    data,
                )
            time.sleep(poll_s)

    def _log_step_metrics(
        self,
        step: int,
        start_time: float,
        start_step: int,
        env_handle: Handle,
        rollout_handle: Handle,
        actor_training_handle: Handle,
        reward_handle: Handle | None,
        actor_rollout_metrics: list[dict],
        actor_training_metrics: list[dict],
        eval_metrics: dict,
    ) -> None:
        time_metrics = self.timer.consume_durations()
        time_metrics = {f"time/{k}": v for k, v in time_metrics.items()}
        env_time_metrics, env_time_metrics_per_rank = env_handle.consume_durations(
            return_per_rank=True
        )
        rollout_time_metrics, rollout_time_metrics_per_rank = (
            rollout_handle.consume_durations(return_per_rank=True)
        )
        actor_time_metrics, actor_time_metrics_per_rank = (
            actor_training_handle.consume_durations(return_per_rank=True)
        )
        time_metrics.update({f"time/env/{k}": v for k, v in env_time_metrics.items()})
        time_metrics.update(
            {f"time/rollout/{k}": v for k, v in rollout_time_metrics.items()}
        )
        time_metrics.update(
            {f"time/actor/{k}": v for k, v in actor_time_metrics.items()}
        )
        if self.reward is not None:
            assert reward_handle is not None
            reward_time_metrics, reward_time_metrics_per_rank = (
                reward_handle.consume_durations(return_per_rank=True)
            )
            time_metrics.update(
                {f"time/reward/{k}": v for k, v in reward_time_metrics.items()}
            )

        env_results = env_handle.wait()
        env_results_list = [results for results in env_results if results is not None]
        env_metrics = compute_evaluate_metrics(env_results_list)
        env_metrics = {f"env/{k}": v for k, v in env_metrics.items()}
        ranked_env_results = [
            {"rank": rank, "env": rank_metrics}
            for rank, rank_metrics in enumerate(env_results)
            if rank_metrics is not None
        ]
        _, env_metrics_per_rank = self._process_ranked_eval_results(
            ranked_env_results, metric_field="env"
        )

        rollout_metrics = {
            f"rollout/{k}": v
            for k, v in self._aggregate_numeric_metrics(actor_rollout_metrics).items()
        }
        training_metrics = {
            f"train/{k}": v
            for k, v in self._aggregate_numeric_metrics(actor_training_metrics).items()
        }

        self.metric_logger.log(env_metrics, step)
        self.metric_logger.log(rollout_metrics, step)
        self.metric_logger.log(time_metrics, step)
        self.metric_logger.log(training_metrics, step)
        self._log_ranked_metrics(
            metrics_list=actor_rollout_metrics,
            step=step,
            prefix="rollout",
            worker_group_name=self.actor.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=actor_training_metrics,
            step=step,
            prefix="train",
            worker_group_name=self.actor.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=actor_time_metrics_per_rank,
            step=step,
            prefix="time/actor",
            worker_group_name=self.actor.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=rollout_time_metrics_per_rank,
            step=step,
            prefix="time/rollout",
            worker_group_name=self.rollout.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=env_time_metrics_per_rank,
            step=step,
            prefix="time/env",
            worker_group_name=self.env.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=env_metrics_per_rank,
            step=step,
            prefix="env",
            worker_group_name=self.env.worker_group_name,
        )
        if self.reward is not None:
            self._log_ranked_metrics(
                metrics_list=reward_time_metrics_per_rank,
                step=step,
                prefix="time/reward",
                worker_group_name=self.reward.worker_group_name,
            )

        logging_metrics = time_metrics
        logging_metrics.update(eval_metrics)
        logging_metrics.update(env_metrics)
        logging_metrics.update(rollout_metrics)
        logging_metrics.update(training_metrics)

        self.print_metrics_table_async(
            step, self.max_steps, start_time, logging_metrics, start_step
        )
        self._enforce_step_guards(logging_metrics)

    def _finish_run(self) -> None:
        self.metric_logger.finish()

        self.log_queue.put(None)
        self.log_queue.join()
        self.log_thread.join(timeout=1.0)

    def _should_profile_step(self, step_idx: int) -> bool:
        return self._profile_all_steps or (
            self._profile_steps is not None and step_idx in self._profile_steps
        )

    def _open_profiling_window(self, step_idx: int) -> None:
        """Dispatch ``start_profile`` to all compute worker groups for this step."""
        self.logger.info(f"Opening profiling window at step {step_idx}")
        self.actor.start_profile(step_idx).wait()
        self.rollout.start_profile(step_idx).wait()
        self.env.start_profile(step_idx).wait()

    def _close_profiling_window(self, step_idx: int) -> None:
        """Dispatch ``stop_profile`` to all compute worker groups."""
        self.actor.stop_profile().wait()
        self.rollout.stop_profile().wait()
        self.env.stop_profile().wait()
        self.logger.info(f"Closed profiling window at step {step_idx}")

    def run(self):
        if self.cfg.runner.get("use_training_pipeline", False):
            return self.run_pipeline()

        if not self._reconcile_resume_hold_and_pause():
            self._finish_run()
            return

        start_step = self.global_step
        start_time = time.time()
        for _step in range(start_step, self.max_steps):
            # set global step
            self.actor.set_global_step(self.global_step).wait()
            self.rollout.set_global_step(self.global_step).wait()
            self.env.set_global_step(self.global_step).wait()

            profiled_step = (
                self.global_step
                if self._should_profile_step(self.global_step)
                else None
            )
            if profiled_step is not None:
                self._open_profiling_window(profiled_step)

            with self.timer("step", trace_args={"step_idx": _step}):
                with self.timer("sync_weights"):
                    if _step % self.weight_sync_interval == 0:
                        self.update_rollout_weights()
                with self.timer("generate_rollouts"):
                    env_handle: Handle = self.env.interact(
                        input_channel=self.env_channel,
                        rollout_channel=self.rollout_channel,
                        reward_channel=self.reward_channel,
                    )
                    rollout_handle: Handle = self.rollout.generate(
                        input_channel=self.rollout_channel,
                        output_channel=self.env_channel,
                        actor_channel=self.actor_channel,
                    )
                    reward_handle = None
                    if self.reward is not None:
                        reward_handle: Handle = self.reward.compute_rewards(
                            input_channel=self.reward_channel,
                            output_channel=self.env_channel,
                        )
                    self.actor.recv_rollout_trajectories(
                        input_channel=self.actor_channel
                    ).wait()
                    rollout_handle.wait()
                    if self.reward is not None:
                        reward_handle.wait()

                # compute advantages and returns.
                with self.timer("cal_adv_and_returns"):
                    actor_rollout_metrics = (
                        self.actor.compute_advantages_and_returns().wait()
                    )

                # actor training.
                with self.timer("actor_training"):
                    actor_training_handle: Handle = self.actor.run_training()
                    env_bootstrap_handle: Handle | None = None
                    if self.overlap_env_bootstrap and _step + 1 < self.max_steps:
                        env_bootstrap_handle = self.env.prefetch_train_bootstrap(
                            rollout_channel=self.rollout_channel,
                        )

                    actor_training_metrics = actor_training_handle.wait()
                    if env_bootstrap_handle is not None:
                        env_bootstrap_handle.wait()

                self.global_step += 1
                eval_metrics = self._maybe_eval_and_checkpoint(_step)

            if profiled_step is not None:
                self._close_profiling_window(profiled_step)

            self._log_step_metrics(
                step=_step,
                start_time=start_time,
                start_step=start_step,
                env_handle=env_handle,
                rollout_handle=rollout_handle,
                actor_training_handle=actor_training_handle,
                reward_handle=reward_handle,
                actor_rollout_metrics=actor_rollout_metrics,
                actor_training_metrics=actor_training_metrics,
                eval_metrics=eval_metrics,
            )
            if not self._maybe_hold_for_checkpoint_approval():
                break

        parity_panel = self.cfg.runner.get("post_update_sync_parity_panel", None)
        if parity_panel:
            from pathlib import Path

            parity_mb = int(
                self.cfg.runner.get(
                    "post_update_sync_parity_micro_batch",
                    self.cfg.actor.micro_batch_size,
                )
            )
            parity_n_obs = int(
                self.cfg.runner.get(
                    "post_update_sync_parity_n_obs",
                    max(8, parity_mb),
                )
            )
            self.update_rollout_weights()
            out_pt = str(
                Path(self.cfg.runner.logger.log_path) / "post_sync_rollout_panel.pt"
            )
            self.rollout.score_cached_panel(
                panel_pt=str(parity_panel),
                out_pt=out_pt,
                n_obs=parity_n_obs,
                micro_batch=parity_mb,
            ).wait()

        self._finish_run()

    def run_pipeline(self):
        if not self._reconcile_resume_hold_and_pause():
            self._finish_run()
            return

        start_step = self.global_step
        start_time = time.time()
        for _step in range(start_step, self.max_steps):
            # set global step
            self.actor.set_global_step(self.global_step).wait()
            self.rollout.set_global_step(self.global_step).wait()
            self.env.set_global_step(self.global_step).wait()

            profiled_step = (
                self.global_step
                if self._should_profile_step(self.global_step)
                else None
            )
            if profiled_step is not None:
                self._open_profiling_window(profiled_step)

            with self.timer("step", trace_args={"step_idx": _step}):
                with self.timer("sync_weights"):
                    if _step % self.weight_sync_interval == 0:
                        self.update_rollout_weights()
                env_handle: Handle = self.env.interact(
                    input_channel=self.env_channel,
                    rollout_channel=self.rollout_channel,
                    reward_channel=self.reward_channel,
                )
                rollout_handle: Handle = self.rollout.generate(
                    input_channel=self.rollout_channel,
                    output_channel=self.env_channel,
                    actor_channel=self.actor_channel,
                )
                reward_handle = None
                if self.reward is not None:
                    reward_handle: Handle = self.reward.compute_rewards(
                        input_channel=self.reward_channel,
                        output_channel=self.env_channel,
                    )
                # actor training.
                actor_training_handle: Handle = self.actor.run_training(
                    input_channel=self.actor_channel
                )
                with self.timer("generate_rollouts"):
                    rollout_handle.wait()
                    if self.reward is not None:
                        reward_handle.wait()

                env_bootstrap_handle: Handle | None = None
                if self.overlap_env_bootstrap and _step + 1 < self.max_steps:
                    env_bootstrap_handle = self.env.prefetch_train_bootstrap(
                        rollout_channel=self.rollout_channel,
                    )

                actor_results = actor_training_handle.wait()
                actor_rollout_metrics, actor_training_metrics = (
                    self._split_pipeline_actor_results(actor_results)
                )
                if env_bootstrap_handle is not None:
                    env_bootstrap_handle.wait()

                self.global_step += 1
                eval_metrics = self._maybe_eval_and_checkpoint(_step)

            if profiled_step is not None:
                self._close_profiling_window(profiled_step)

            self._log_step_metrics(
                step=_step,
                start_time=start_time,
                start_step=start_step,
                env_handle=env_handle,
                rollout_handle=rollout_handle,
                actor_training_handle=actor_training_handle,
                reward_handle=reward_handle,
                actor_rollout_metrics=actor_rollout_metrics,
                actor_training_metrics=actor_training_metrics,
                eval_metrics=eval_metrics,
            )
            if not self._maybe_hold_for_checkpoint_approval():
                break

        parity_panel = self.cfg.runner.get("post_update_sync_parity_panel", None)
        if parity_panel:
            from pathlib import Path

            parity_mb = int(
                self.cfg.runner.get(
                    "post_update_sync_parity_micro_batch",
                    self.cfg.actor.micro_batch_size,
                )
            )
            parity_n_obs = int(
                self.cfg.runner.get(
                    "post_update_sync_parity_n_obs",
                    max(8, parity_mb),
                )
            )
            self.update_rollout_weights()
            out_pt = str(
                Path(self.cfg.runner.logger.log_path) / "post_sync_rollout_panel.pt"
            )
            self.rollout.score_cached_panel(
                panel_pt=str(parity_panel),
                out_pt=out_pt,
                n_obs=parity_n_obs,
                micro_batch=parity_mb,
            ).wait()

        self._finish_run()

    def _save_checkpoint(self):
        self.logger.info(f"Saving checkpoint at step {self.global_step}.")
        base_output_dir = os.path.join(
            self.cfg.runner.logger.log_path,
            self.cfg.runner.logger.experiment_name,
            f"checkpoints/global_step_{self.global_step}",
        )
        actor_save_path = os.path.join(base_output_dir, "actor")
        os.makedirs(actor_save_path, exist_ok=True)
        self.actor.save_checkpoint(actor_save_path, self.global_step).wait()

    def set_max_steps(self):
        self.num_steps_per_epoch = 1
        self.max_steps = self.num_steps_per_epoch * self.cfg.runner.max_epochs

        if (max_steps := self.cfg.runner.get("max_steps", -1)) >= 0:
            self.max_steps = min(self.max_steps, max_steps)

    @property
    def epoch(self):
        return self.global_step // self.num_steps_per_epoch
