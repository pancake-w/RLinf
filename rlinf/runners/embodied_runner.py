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
from rlinf.utils.checkpoint import (
    find_matching_abort_marker,
    inspect_checkpoint_dir,
    is_formal_checkpoint_step,
    is_valid_checkpoint_approval,
    parse_global_step_from_checkpoint_path,
    parse_recovery_marker,
    preceding_formal_step,
    read_deploy_export_meta,
    read_deploy_export_sentinel,
    validate_dcp_checkpoint,
)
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

        self._init_run_state()

    def _init_run_state(self) -> None:
        cfg = self.cfg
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
        self._resume_actor()

    def _resume_actor(self) -> None:
        resume_dir = self.cfg.runner.get("resume_dir", None)
        if resume_dir is None:
            return

        self.logger.info(f"Resuming training from checkpoint directory {resume_dir}.")
        self._resumed_from_dir = str(resume_dir)
        self._resumed_checkpoint_inspection = None
        self._active_formal_lineage = {}
        self.global_step = parse_global_step_from_checkpoint_path(resume_dir)
        actor_checkpoint_path = os.path.join(resume_dir, "actor")
        assert os.path.exists(actor_checkpoint_path), (
            f"resume_dir {actor_checkpoint_path} does not exist."
        )
        if self._strict_checkpoint_validation_enabled(resume_dir):
            insp = self._inspect_resume_checkpoint(resume_dir)
            if not insp.valid:
                raise RuntimeError(
                    f"Refusing to resume from invalid checkpoint {resume_dir}: {insp.reason}"
                )
            self._resumed_checkpoint_inspection = insp
            self._record_resumed_formal_lineage(insp)
            if insp.kind == "recovery" and insp.recovery_meta:
                self._restore_guard_state_from_recovery_meta(insp.recovery_meta)
        self._load_actor_checkpoint(actor_checkpoint_path)

    def _load_actor_checkpoint(self, actor_checkpoint_path: str) -> None:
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

    def _checkpoints_root(self):
        from pathlib import Path

        return (
            Path(str(self.cfg.runner.logger.log_path))
            / str(self.cfg.runner.logger.experiment_name)
            / "checkpoints"
        )

    def _strict_checkpoint_validation_enabled(self, resume_dir: str | os.PathLike[str]) -> bool:
        from pathlib import Path

        if bool(self.cfg.runner.get("hold_after_save_for_approval", False)):
            return True
        if int(self.cfg.runner.get("recovery_save_interval", -1) or -1) > 0:
            return True
        actor_dir = Path(resume_dir) / "actor"
        return (actor_dir / ".recovery_complete").is_file() or (
            actor_dir / "deploy_gr00t"
        ).is_dir()

    def _inspect_resume_checkpoint(self, resume_dir: str | os.PathLike[str]):
        from pathlib import Path

        resume_path = Path(resume_dir)
        save_interval = int(self.cfg.runner.get("save_interval", -1) or -1)
        out_dir = Path(str(self.cfg.runner.logger.log_path))
        hold_enabled, async_notify = self._eval_protocol_enabled()
        ckpts_root = (
            resume_path.parent
            if resume_path.parent.is_dir()
            else self._checkpoints_root()
        )
        return inspect_checkpoint_dir(
            resume_path,
            save_interval=save_interval,
            max_steps=int(self.max_steps),
            out_dir=out_dir,
            require_formal_approval_for_recovery=hold_enabled,
            checkpoints_root=ckpts_root,
            check_abort_markers=(hold_enabled or async_notify),
        )

    def _record_formal_ancestry_chain(
        self,
        lineage: dict[int, tuple[str, str]],
        ckpts_root,
        start_step: int,
        start_eid: str,
    ) -> None:
        from pathlib import Path

        root = Path(ckpts_root)
        cur_step: int | None = int(start_step)
        cur_eid: str | None = str(start_eid)
        visited: set[int] = set()
        while (
            cur_step is not None
            and cur_step > 0
            and cur_step not in visited
            and isinstance(cur_eid, str)
            and cur_eid.strip()
        ):
            visited.add(cur_step)
            cand_path = root / f"global_step_{cur_step}"
            lineage[cur_step] = (str(cand_path.resolve()), cur_eid.strip())
            ok_m, meta, _ = read_deploy_export_meta(cand_path / "actor" / "deploy_gr00t")
            if not ok_m or not meta or str(meta.get("export_id", "")).strip() != cur_eid.strip():
                break
            nxt_step = meta.get("parent_formal_step")
            nxt_eid = meta.get("parent_formal_export_id")
            if (
                type(nxt_step) is int
                and 0 < nxt_step < cur_step
                and isinstance(nxt_eid, str)
                and nxt_eid.strip()
            ):
                cur_step = nxt_step
                cur_eid = nxt_eid.strip()
            else:
                break

    def _record_resumed_formal_lineage(self, insp) -> None:

        lineage = getattr(self, "_active_formal_lineage", None)
        if lineage is None:
            lineage = {}
            self._active_formal_lineage = lineage

        save_interval = int(self.cfg.runner.get("save_interval", -1) or -1)
        if insp.kind == "formal" and insp.export_id:
            dest_same_step = self._checkpoints_root() / f"global_step_{insp.step}"
            if dest_same_step.is_dir() and dest_same_step.resolve() != insp.path.resolve():
                dest_ok, dest_eid, _ = read_deploy_export_sentinel(
                    dest_same_step / "actor" / "deploy_gr00t"
                )
                if dest_ok and dest_eid and dest_eid != insp.export_id:
                    raise RuntimeError(
                        f"Cross-tree formal checkpoint collision at step {insp.step}: "
                        f"loaded {insp.path} (export_id={insp.export_id!r}) conflicts with "
                        f"destination {dest_same_step} (export_id={dest_eid!r})"
                    )
            self._record_formal_ancestry_chain(
                lineage, insp.path.parent, int(insp.step), str(insp.export_id)
            )
        elif insp.kind == "recovery" and insp.recovery_meta:
            p_step = insp.recovery_meta.get("parent_formal_step")
            p_eid = insp.recovery_meta.get("parent_formal_export_id")
            if type(p_step) is int and p_step > 0 and isinstance(p_eid, str) and p_eid:
                self._record_formal_ancestry_chain(
                    lineage, insp.path.parent, int(p_step), str(p_eid)
                )
        elif insp.kind == "formal_off_interval":
            if insp.export_id:
                self._record_formal_ancestry_chain(
                    lineage, insp.path.parent, int(insp.step), str(insp.export_id)
                )
            p_step = preceding_formal_step(insp.step, save_interval)
            if p_step > 0 and p_step not in lineage:
                parent_path = insp.path.parent / f"global_step_{p_step}"
                p_ok, p_eid, _ = read_deploy_export_sentinel(
                    parent_path / "actor" / "deploy_gr00t"
                )
                if p_ok and p_eid:
                    self._record_formal_ancestry_chain(
                        lineage, insp.path.parent, int(p_step), str(p_eid)
                    )

    def _restore_guard_state_from_recovery_meta(self, recovery_meta: dict) -> None:
        guard_state = recovery_meta.get("guard_state")
        if not isinstance(guard_state, dict):
            raise RuntimeError(
                f"Recovery checkpoint marker missing mandatory guard_state: {recovery_meta!r}"
            )
        self._guard_block_updates = int(guard_state["block_updates"])
        self._guard_block_completions = float(guard_state["block_completions"])
        self._guard_block_successes = float(guard_state["block_successes"])
        self.logger.info(
            "[RECOVERY_RESUME] Restored progress-guard state from recovery marker: "
            "block_updates=%d block_completions=%.1f block_successes=%.1f",
            self._guard_block_updates,
            self._guard_block_completions,
            self._guard_block_successes,
        )

    def _maybe_eval(self, step: int) -> dict:
        run_val, _, _ = check_progress(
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

        return eval_metrics

    def _should_save_recovery_checkpoint(self, step_now: int) -> bool:
        recovery_interval = int(self.cfg.runner.get("recovery_save_interval", -1) or -1)
        if recovery_interval <= 0 or step_now <= 0:
            return False
        if step_now % recovery_interval != 0:
            return False
        if int(self.max_steps) > 0 and step_now >= int(self.max_steps):
            return False
        save_interval = int(self.cfg.runner.get("save_interval", -1) or -1)
        if is_formal_checkpoint_step(step_now, save_interval, int(self.max_steps)):
            return False
        return True

    def _maybe_checkpoint(self) -> bool:
        """Save formal or rolling DCP recovery checkpoint STRICTLY AFTER step guards pass.

        Returns False if a matching late ABORT marker cancelled recovery publication.
        """
        _, save_model, _ = check_progress(
            self.global_step,
            self.max_steps,
            self.cfg.runner.val_check_interval,
            self.cfg.runner.save_interval,
            1.0,
            run_time_exceeded=False,
        )

        self._last_saved_step = None

        if save_model:
            self._save_checkpoint()
            self._last_saved_step = int(self.global_step)
        elif self._should_save_recovery_checkpoint(int(self.global_step)):
            return self._save_recovery_checkpoint()
        return True

    def _maybe_eval_and_checkpoint(self, step: int) -> dict:
        eval_metrics = self._maybe_eval(step)
        self._maybe_checkpoint()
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
        return is_valid_checkpoint_approval(data, expected_step, expected_export_id)

    def _eval_protocol_enabled(self) -> tuple[bool, bool]:
        hold_enabled = bool(self.cfg.runner.get("hold_after_save_for_approval", False))
        async_notify = bool(self.cfg.runner.get("async_eval_notify_on_save", False))
        return hold_enabled, async_notify

    def _find_active_abort_marker(self, up_to_step: int):
        """Return a matching ABORT_step_<k>.json for active formal ancestry k <= up_to_step.

        Preserves loaded source ancestors even when the destination tree mirrors the same
        step, and walks recorded ``parent_formal_step`` / ``parent_formal_export_id`` links
        so verdicts targeting an ancestor generation A are never lost when step k is
        later replaced by generation B.
        """
        from pathlib import Path

        hold_enabled, async_notify = self._eval_protocol_enabled()
        if not (hold_enabled or async_notify) or int(up_to_step) <= 0:
            return None

        out_dir = Path(str(self.cfg.runner.logger.log_path))
        exp_name = str(self.cfg.runner.logger.experiment_name)
        dest_ckpts = out_dir / exp_name / "checkpoints"
        save_interval = int(self.cfg.runner.get("save_interval", -1) or -1)
        resumed_dir = getattr(self, "_resumed_from_dir", None)
        resumed_insp = getattr(self, "_resumed_checkpoint_inspection", None)
        resumed_ckpts = Path(resumed_dir).parent if resumed_dir else None
        lineage = getattr(self, "_active_formal_lineage", None) or {}

        # Preserve every distinct (step_k, export_id, ckpts_root) in active ancestry.
        checks: list[tuple[int, str | None, Path | None]] = []
        seen_checks: set[tuple[int, str | None, str | None]] = set()

        def _add_check(step_k: int, eid: str | None, ck_root: Path | None) -> None:
            if step_k <= 0 or step_k > int(up_to_step):
                return
            eid_norm = eid.strip() if isinstance(eid, str) and eid.strip() else None
            root_norm = str(ck_root.resolve()) if ck_root is not None else None
            key = (int(step_k), eid_norm, root_norm)
            if key in seen_checks:
                return
            seen_checks.add(key)
            checks.append((int(step_k), eid_norm, ck_root))

        def _add_with_recorded_parents(
            step_k: int, ck_root: Path, expected_eid: str | None = None
        ) -> None:
            cur_step: int | None = int(step_k)
            cur_expected = expected_eid
            visited: set[int] = set()
            while cur_step is not None and 0 < cur_step <= int(up_to_step) and cur_step not in visited:
                visited.add(cur_step)
                cand = ck_root / f"global_step_{cur_step}"
                ok_m, meta, _ = read_deploy_export_meta(cand / "actor" / "deploy_gr00t")
                found_eid = str(meta["export_id"]).strip() if (ok_m and meta) else None
                eff_eid = cur_expected or found_eid
                if eff_eid is None:
                    break
                _add_check(cur_step, eff_eid, ck_root)
                if not (ok_m and meta):
                    break
                # Only walk metadata parent links belonging to the matched generation.
                if found_eid != eff_eid:
                    break
                p_step = meta.get("parent_formal_step")
                p_eid = meta.get("parent_formal_export_id")
                if (
                    type(p_step) is int
                    and 0 < p_step < cur_step
                    and isinstance(p_eid, str)
                    and p_eid.strip()
                ):
                    cur_step = p_step
                    cur_expected = p_eid.strip()
                else:
                    break

        # 1) Recorded in-run & resumed formal lineage (retains source checkpoints_root!).
        for l_step, (l_path_str, l_eid) in lineage.items():
            if int(l_step) <= int(up_to_step):
                l_root = Path(l_path_str).parent
                _add_with_recorded_parents(int(l_step), l_root, expected_eid=l_eid)

        # 2) Resumed checkpoint inspection (formal or recovery parent).
        if resumed_insp is not None and resumed_insp.valid and resumed_ckpts is not None:
            if (
                resumed_insp.kind in ("formal", "formal_off_interval")
                and resumed_insp.step <= int(up_to_step)
            ):
                _add_with_recorded_parents(
                    int(resumed_insp.step), resumed_ckpts, expected_eid=resumed_insp.export_id
                )
            elif resumed_insp.kind == "recovery" and resumed_insp.recovery_meta:
                p_step = resumed_insp.recovery_meta.get("parent_formal_step")
                p_eid = resumed_insp.recovery_meta.get("parent_formal_export_id")
                if isinstance(p_step, int) and 0 < p_step <= int(up_to_step):
                    _add_with_recorded_parents(
                        int(p_step),
                        resumed_ckpts,
                        expected_eid=(str(p_eid) if isinstance(p_eid, str) else None),
                    )

        # 3) Current destination formal exports (and resumed tree exports if distinct).
        formal_steps: list[int] = []
        if save_interval > 0:
            k = save_interval
            while k <= int(up_to_step):
                formal_steps.append(k)
                k += save_interval
        if int(up_to_step) >= int(self.max_steps) and int(self.max_steps) not in formal_steps:
            formal_steps.append(int(self.max_steps))

        resumed_step = (
            int(resumed_insp.step)
            if (resumed_insp is not None and resumed_insp.valid)
            else (
                parse_global_step_from_checkpoint_path(resumed_dir)
                if resumed_dir
                else -1
            )
        )
        for k in formal_steps:
            _add_with_recorded_parents(k, dest_ckpts)
            if (
                resumed_ckpts is not None
                and resumed_ckpts.resolve() != dest_ckpts.resolve()
                and k <= resumed_step
            ):
                _add_with_recorded_parents(k, resumed_ckpts)

        for k, eid, ck_root in sorted(checks, key=lambda item: item[0], reverse=True):
            matched = find_matching_abort_marker(
                k,
                out_dir=out_dir,
                checkpoints_root=ck_root,
                expected_export_id=eid,
                expected_experiment_name=exp_name,
            )
            if matched is not None:
                return matched
        return None

    def _has_active_abort_before_save(self) -> bool:
        """Poll matching late ABORT markers BEFORE checkpoint publication/pruning."""
        active_abort = self._find_active_abort_marker(int(self.global_step))
        if active_abort is not None:
            self.logger.warning(
                "[CHECKPOINT_HOLD] Active abort marker detected before checkpoint save at step %d: %s (%s). Halting cleanly without saving/pruning.",
                int(self.global_step),
                active_abort,
                active_abort.read_text().strip(),
            )
            return True
        return False

    def _reconcile_resume_hold_and_pause(self) -> bool:
        """Enforce pending PAUSE_REASON, ABORT, recovery validation, or formal approval/notification BEFORE any resumed rollout.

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

        step_now = int(self.global_step)
        resumed_dir = getattr(self, "_resumed_from_dir", None)
        resumed_insp = None
        if step_now > 0 and resumed_dir and self._strict_checkpoint_validation_enabled(resumed_dir):
            resumed_insp = self._inspect_resume_checkpoint(resumed_dir)
            if not resumed_insp.valid:
                raise RuntimeError(
                    f"Refusing to resume from invalid checkpoint {resumed_dir}: "
                    f"{resumed_insp.reason}"
                )
            self._resumed_checkpoint_inspection = resumed_insp
            self._record_resumed_formal_lineage(resumed_insp)
            if resumed_insp.kind == "recovery" and resumed_insp.recovery_meta:
                self._restore_guard_state_from_recovery_meta(resumed_insp.recovery_meta)

        hold_enabled, async_notify = self._eval_protocol_enabled()
        if step_now <= 0 or not (hold_enabled or async_notify):
            return True

        active_abort = self._find_active_abort_marker(step_now)
        if active_abort is not None:
            self.logger.warning(
                "[CHECKPOINT_HOLD] Active abort marker present on resume at step %d: %s (%s)",
                step_now,
                active_abort,
                active_abort.read_text().strip(),
            )
            return False

        if resumed_insp is not None and resumed_insp.kind == "recovery":
            self.logger.info(
                "[RECOVERY_RESUME] Resuming from verified recovery checkpoint at step %d "
                "(parent_formal_step=%s). Proceeding into step %d without approval hold.",
                step_now,
                (resumed_insp.recovery_meta or {}).get("parent_formal_step"),
                step_now + 1,
            )
            return True

        save_interval = int(self.cfg.runner.get("save_interval", -1) or -1)
        await_path = out_dir / f"AWAITING_APPROVAL_step_{step_now}.json"
        await_final_path = out_dir / f"AWAITING_FINAL_AUDIT_step_{step_now}.json"
        async_ready_path = out_dir / f"ASYNC_EVAL_READY_step_{step_now}.json"
        at_checkpoint_boundary = (
            is_formal_checkpoint_step(step_now, save_interval, int(self.max_steps))
            or (
                resumed_insp is not None
                and resumed_insp.kind in ("formal", "formal_off_interval")
            )
            or await_path.is_file()
            or await_final_path.is_file()
            or async_ready_path.is_file()
        )
        if at_checkpoint_boundary:
            self._last_saved_step = step_now
            return self._maybe_hold_for_checkpoint_approval()
        return True

    def _maybe_hold_for_checkpoint_approval(self) -> bool:
        """Enforce checkpoint approval/async-export markers and matching late ABORT markers.

        Returns True to continue training, False to abort cleanly.
        """
        saved_step = getattr(self, "_last_saved_step", None)
        self._last_saved_step = None
        hold_enabled, async_notify = self._eval_protocol_enabled()
        if not (hold_enabled or async_notify):
            return True

        active_abort = self._find_active_abort_marker(int(self.global_step))
        if active_abort is not None:
            self.logger.warning(
                "[CHECKPOINT_HOLD] Active abort marker detected at step %d: %s (%s). Halting cleanly.",
                int(self.global_step),
                active_abort,
                active_abort.read_text().strip(),
            )
            return False

        if saved_step is None:
            return True

        import json
        from pathlib import Path

        out_dir = Path(str(self.cfg.runner.logger.log_path))
        exp_name = str(self.cfg.runner.logger.experiment_name)
        default_ckpt_dir = (
            out_dir / exp_name / f"checkpoints/global_step_{saved_step}"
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
            "experiment_name": exp_name,
            "run_dir": str(out_dir),
            "global_step": int(saved_step),
            "max_steps": int(self.max_steps),
            "checkpoint_dir": str(ckpt_dir),
            "deploy_gr00t_dir": str(deploy_dir),
            "export_complete": True,
            "export_id": export_id,
            "async_non_blocking": not hold_enabled,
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

        if not hold_enabled:
            ready_path = self._write_atomic_runner_json(
                f"ASYNC_EVAL_READY_step_{saved_step}.json", payload
            )
            self.logger.info(
                "[ASYNC_EVAL] Formal checkpoint step %d (export_id=%s) exported -> %s. Continuing non-stop into step %d.",
                saved_step,
                export_id,
                ready_path,
                saved_step + 1,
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
            matched_abort = find_matching_abort_marker(
                int(saved_step),
                out_dir=out_dir,
                checkpoints_root=ckpt_dir.parent,
                expected_export_id=export_id,
                expected_experiment_name=exp_name,
            ) or self._find_active_abort_marker(int(saved_step))
            if matched_abort is not None:
                self.logger.warning(
                    "[CHECKPOINT_HOLD] Abort marker detected at step %d (export_id=%s): %s (%s)",
                    saved_step,
                    export_id,
                    matched_abort,
                    matched_abort.read_text().strip(),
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
                eval_metrics = self._maybe_eval(_step)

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
            if self._has_active_abort_before_save():
                break
            if not self._maybe_checkpoint():
                break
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
                eval_metrics = self._maybe_eval(_step)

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
            if self._has_active_abort_before_save():
                break
            if not self._maybe_checkpoint():
                break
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

    def _is_gr00t_formal_export_actor(self) -> bool:
        """Return True when this run uses GR00T formal deploy exports or formal eval protocol."""
        actor_cfg = self.cfg.get("actor", None)
        model_cfg = actor_cfg.get("model", None) if actor_cfg is not None else None
        model_type = model_cfg.get("model_type", None) if model_cfg is not None else None
        if isinstance(model_type, str) and model_type.strip().lower() == "gr00t_n1d7":
            return True
        hold_enabled, async_notify = self._eval_protocol_enabled()
        return bool(hold_enabled or async_notify)

    @staticmethod
    def _compute_deploy_artifact_digests(deploy_dir) -> tuple[str, dict[str, str]]:
        """Compute SHA256 of model.safetensors.index.json and every shard in a nonempty weight_map."""
        import hashlib
        import json
        from pathlib import Path

        dep = Path(deploy_dir)
        idx_path = dep / "model.safetensors.index.json"
        if not idx_path.is_file() or idx_path.stat().st_size <= 0:
            raise RuntimeError(f"Deploy export {dep} missing or empty model.safetensors.index.json")

        def _sha256(p: Path) -> str:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()

        idx_sha = _sha256(idx_path)
        try:
            idx_data = json.loads(idx_path.read_text())
        except Exception as exc:
            raise RuntimeError(f"Deploy export {dep} has unreadable model.safetensors.index.json: {exc}") from exc
        wmap = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
        if not isinstance(wmap, dict) or len(wmap) == 0:
            raise RuntimeError(
                f"Deploy export {dep} has missing or empty weight_map in model.safetensors.index.json"
            )
        shard_set: set[str] = set()
        for k, v in wmap.items():
            if not isinstance(k, str) or not k.strip():
                raise RuntimeError(f"Deploy export {dep} has invalid weight_map key: {k!r}")
            if (
                not isinstance(v, str)
                or not v.strip()
                or Path(v).is_absolute()
                or Path(v).name != v
                or v in (".", "..")
                or not v.endswith(".safetensors")
            ):
                raise RuntimeError(
                    f"Deploy export {dep} has malformed or non-.safetensors shard reference in weight_map[{k!r}]={v!r}"
                )
            shard_set.add(v)
        shard_digests: dict[str, str] = {}
        for name in sorted(shard_set):
            sp = dep / name
            if not sp.is_file() or sp.stat().st_size <= 0:
                raise RuntimeError(
                    f"Deploy export {dep} references missing/empty safetensors shard: {sp}"
                )
            shard_digests[name] = _sha256(sp)
        return idx_sha, shard_digests

    def _save_actor_checkpoint(self, path: str, step: int, **kwargs) -> None:
        self.actor.save_checkpoint(path, step, **kwargs).wait()

    def _save_checkpoint(self):
        import json
        import shutil
        from pathlib import Path

        step_now = int(self.global_step)
        save_interval = int(self.cfg.runner.get("save_interval", -1) or -1)
        parent_step = preceding_formal_step(step_now, save_interval)
        ckpts_root = self._checkpoints_root()
        lineage = getattr(self, "_active_formal_lineage", None) or {}
        is_off_interval = save_interval > 0 and (step_now % save_interval != 0)
        is_formal_deploy_run = self._is_gr00t_formal_export_actor()
        require_parent = (
            is_formal_deploy_run
            and parent_step > 0
            and (
                is_off_interval
                or (parent_step in lineage)
                or (ckpts_root / f"global_step_{parent_step}").exists()
            )
        )
        # Resolve & validate preceding formal lineage BEFORE invoking actor save.
        parent_eid = (
            self._resolve_parent_formal_export_id(ckpts_root, parent_step)
            if require_parent
            else None
        )

        self.logger.info(f"Saving checkpoint at step {self.global_step}.")
        base_output_dir = os.path.join(
            self.cfg.runner.logger.log_path,
            self.cfg.runner.logger.experiment_name,
            f"checkpoints/global_step_{self.global_step}",
        )
        actor_save_path = Path(base_output_dir) / "actor"
        actor_save_path.mkdir(parents=True, exist_ok=True)
        deploy_dir = actor_save_path / "deploy_gr00t"
        staged_path = deploy_dir / ".export_staged"
        sentinel_path = deploy_dir / ".export_complete"
        # Invalidate completion/staged sentinels and stale DCP state BEFORE writing new shards
        # so an interrupted re-export can never leave a previous export looking complete.
        for stale_marker in (
            actor_save_path / ".recovery_complete",
            sentinel_path,
            staged_path,
        ):
            if stale_marker.exists():
                stale_marker.unlink()
        stale_dcp = actor_save_path / "dcp_checkpoint"
        if stale_dcp.exists():
            shutil.rmtree(stale_dcp)

        if is_formal_deploy_run:
            # Runner owns public .export_complete publication: actor writes private
            # .export_staged so hashing and final parent validation complete BEFORE
            # .export_complete ever becomes visible to inspection or async watchers.
            self._save_actor_checkpoint(
                str(actor_save_path),
                self.global_step,
                publish_export_sentinel=False,
            )
        else:
            self._save_actor_checkpoint(str(actor_save_path), self.global_step)

        # Check private staged sentinel first (normal runner-owned publication path), or
        # fallback to legacy direct sentinel if a custom actor ignored publish_export_sentinel.
        meta_source = staged_path if staged_path.is_file() else (
            sentinel_path if sentinel_path.is_file() else None
        )
        if meta_source is not None:
            raw_meta = json.loads(meta_source.read_text())
            fresh_eid = raw_meta.get("export_id") if isinstance(raw_meta, dict) else None
            if not isinstance(fresh_eid, str) or not fresh_eid.strip():
                if sentinel_path.exists():
                    sentinel_path.unlink()
                raise RuntimeError(
                    f"Staged deploy export at {deploy_dir} missing valid export_id: {raw_meta!r}"
                )
            try:
                idx_sha, shard_digests = self._compute_deploy_artifact_digests(deploy_dir)
                # Re-validate original parent lineage & active ABORT status AFTER hashing,
                # immediately before exposing public .export_complete!
                if require_parent:
                    verified_parent_eid = self._resolve_parent_formal_export_id(
                        ckpts_root, parent_step
                    )
                    if parent_eid is not None and verified_parent_eid != parent_eid:
                        raise RuntimeError(
                            f"Preceding formal parent step {parent_step} changed during export "
                            f"from {parent_eid!r} to {verified_parent_eid!r}"
                        )
                    parent_eid = verified_parent_eid
                late_abort = self._find_active_abort_marker(step_now)
                if late_abort is not None:
                    raise RuntimeError(
                        f"Active abort marker visible before formal export publication at step {step_now}: {late_abort}"
                    )
                meta = dict(raw_meta)
                meta["step"] = step_now
                meta["parent_formal_step"] = int(parent_step)
                meta["parent_formal_export_id"] = parent_eid
                meta["index_sha256"] = idx_sha
                meta["shard_sha256s"] = shard_digests
                tmp_sentinel = sentinel_path.with_name(".export_complete.tmp")
                with open(tmp_sentinel, "w") as f:
                    f.write(json.dumps(meta, indent=2) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_sentinel, sentinel_path)
                if staged_path.exists():
                    staged_path.unlink()
            except Exception:
                if sentinel_path.exists():
                    sentinel_path.unlink()
                raise

            lineage_map = getattr(self, "_active_formal_lineage", None)
            if lineage_map is None:
                lineage_map = {}
                self._active_formal_lineage = lineage_map
            lineage_map[step_now] = (
                str(Path(base_output_dir).resolve()),
                fresh_eid,
            )

    def _resolve_parent_formal_export_id(
        self, ckpts_dir, parent_step: int
    ) -> str | None:
        import json
        from pathlib import Path

        if parent_step <= 0:
            return None

        dest_parent = Path(ckpts_dir) / f"global_step_{parent_step}"
        lineage = getattr(self, "_active_formal_lineage", None) or {}
        save_interval = int(self.cfg.runner.get("save_interval", -1) or -1)
        out_dir = Path(str(self.cfg.runner.logger.log_path))
        resolved_eid: str | None = None

        hold_enabled, async_notify = self._eval_protocol_enabled()
        exp_name = str(self.cfg.runner.logger.experiment_name)
        check_aborts = hold_enabled or async_notify

        # Run the selector's FULL formal-parent validation (including DCP metadata +
        # shard extent verification, NOT just the deploy sentinel!) so any published
        # recovery checkpoint is guaranteed selectable by AUTO_RESUME on restart.
        dest_insp = inspect_checkpoint_dir(
            dest_parent,
            save_interval=save_interval,
            max_steps=int(self.max_steps),
            out_dir=out_dir,
            require_formal_approval_for_recovery=False,
            checkpoints_root=Path(ckpts_dir),
            check_abort_markers=check_aborts,
        )
        if not dest_insp.valid or dest_insp.kind != "formal" or not dest_insp.export_id:
            raise RuntimeError(
                f"Cannot publish recovery/off-interval checkpoint after formal step {parent_step}: "
                f"destination tree missing valid preceding formal checkpoint at {dest_parent} "
                f"({dest_insp.reason}); keep complete formal checkpoints inside the same run directory"
            )
        dest_eid = dest_insp.export_id
        loaded_ckpts_root: Path | None = None

        if parent_step in lineage:
            loaded_path_str, loaded_eid = lineage[parent_step]
            loaded_path = Path(loaded_path_str)
            loaded_ckpts_root = loaded_path.parent
            loaded_insp = inspect_checkpoint_dir(
                loaded_path,
                save_interval=save_interval,
                max_steps=int(self.max_steps),
                out_dir=out_dir,
                require_formal_approval_for_recovery=False,
                checkpoints_root=loaded_path.parent,
                check_abort_markers=check_aborts,
            )
            if not loaded_insp.valid or loaded_insp.export_id != loaded_eid:
                raise RuntimeError(
                    f"Loaded formal ancestor step {parent_step} at {loaded_path} changed or "
                    f"became invalid (expected export_id={loaded_eid!r}, got {loaded_insp.export_id!r}: {loaded_insp.reason})"
                )
            if dest_eid != loaded_eid:
                raise RuntimeError(
                    f"Refusing to stamp checkpoint with mismatched destination formal step "
                    f"{parent_step}: loaded {loaded_path} (export_id={loaded_eid!r}) vs "
                    f"destination {dest_parent} (export_id={dest_eid!r})"
                )
            resolved_eid = loaded_eid
        else:
            resolved_eid = dest_eid

        if check_aborts:
            for ck_root in (Path(ckpts_dir), loaded_ckpts_root):
                if ck_root is None:
                    continue
                matched_abort = find_matching_abort_marker(
                    parent_step,
                    out_dir=out_dir,
                    checkpoints_root=ck_root,
                    expected_export_id=resolved_eid,
                    expected_experiment_name=exp_name,
                )
                if matched_abort is not None:
                    raise RuntimeError(
                        f"Cannot publish recovery/off-interval checkpoint after aborted formal step "
                        f"{parent_step} (export_id={resolved_eid!r}): {matched_abort}"
                    )

        if hold_enabled:
            approve_path = out_dir / f"APPROVED_step_{parent_step}.json"
            if not approve_path.is_file():
                raise RuntimeError(
                    f"Cannot publish recovery checkpoint after unapproved formal step {parent_step}: "
                    f"missing {approve_path}"
                )
            approve_data = json.loads(approve_path.read_text())
            if not is_valid_checkpoint_approval(approve_data, parent_step, resolved_eid):
                raise RuntimeError(
                    f"Cannot publish recovery checkpoint: {approve_path} does not match "
                    f"loaded formal step {parent_step} export_id={resolved_eid!r}"
                )
        return resolved_eid

    def _save_recovery_checkpoint(self) -> bool:
        import json
        import shutil

        step_now = int(self.global_step)
        save_interval = int(self.cfg.runner.get("save_interval", -1) or -1)
        if is_formal_checkpoint_step(step_now, save_interval, int(self.max_steps)):
            raise RuntimeError(
                f"Refusing to write recovery checkpoint on formal boundary step {step_now}"
            )

        ckpts_dir = self._checkpoints_root()
        ckpt_dir = ckpts_dir / f"global_step_{step_now}"
        actor_dir = ckpt_dir / "actor"
        # Protect any pre-existing formal deploy export at this path from being clobbered
        # or left certifying replaced DCP weights.
        if (actor_dir / "deploy_gr00t").exists():
            raise RuntimeError(
                f"Refusing to overwrite existing formal deploy_gr00t generation at "
                f"{actor_dir} with a recovery checkpoint at step {step_now}"
            )
        # Validate preceding formal lineage in the destination tree BEFORE writing DCP
        # so an un-resumable cross-tree recovery checkpoint is never even written to disk.
        parent_step = preceding_formal_step(step_now, save_interval)
        parent_eid = self._resolve_parent_formal_export_id(ckpts_dir, parent_step)
        actor_dir.mkdir(parents=True, exist_ok=True)

        # Invalidate any prior marker & stale DCP shards BEFORE writing the new generation.
        marker_path = actor_dir / ".recovery_complete"
        if marker_path.exists():
            marker_path.unlink()
        stale_dcp = actor_dir / "dcp_checkpoint"
        if stale_dcp.exists():
            shutil.rmtree(stale_dcp)

        self.logger.info(
            "[RECOVERY_SAVE] Saving DCP-only recovery checkpoint at step %d -> %s",
            step_now,
            actor_dir,
        )
        t0 = time.monotonic()
        self._save_actor_checkpoint(
            str(actor_dir),
            step_now,
            export_deploy=False,
            save_full_model_weights=False,
        )

        # Re-check matching late ABORT BEFORE committing .recovery_complete OR pruning
        # the prior recovery checkpoint (an ABORT can arrive while DCP save is running).
        late_abort = self._find_active_abort_marker(step_now)
        if late_abort is not None:
            self.logger.warning(
                "[CHECKPOINT_HOLD] Active abort marker arrived during recovery save at step %d: "
                "%s (%s). Aborting publication and retaining prior recovery checkpoint.",
                step_now,
                late_abort,
                late_abort.read_text().strip(),
            )
            if stale_dcp.exists():
                shutil.rmtree(stale_dcp, ignore_errors=True)
            return False

        dcp_ok, dcp_reason = validate_dcp_checkpoint(actor_dir / "dcp_checkpoint")
        if not dcp_ok:
            raise RuntimeError(
                f"Recovery checkpoint at step {step_now} failed DCP validation: {dcp_reason}"
            )

        # Re-verify parent lineage immediately before committing the recovery marker.
        parent_eid = self._resolve_parent_formal_export_id(ckpts_dir, parent_step)

        marker_payload = {
            "step": step_now,
            "recovery_only": True,
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "parent_formal_step": int(parent_step),
            "parent_formal_export_id": parent_eid,
            "guard_state": {
                "block_updates": int(getattr(self, "_guard_block_updates", 0)),
                "block_completions": float(
                    getattr(self, "_guard_block_completions", 0.0)
                ),
                "block_successes": float(getattr(self, "_guard_block_successes", 0.0)),
            },
        }
        tmp_marker = actor_dir / ".recovery_complete.tmp"
        tmp_marker.write_text(json.dumps(marker_payload, indent=2) + "\n")
        os.replace(tmp_marker, marker_path)
        elapsed = time.monotonic() - t0
        self.logger.info(
            "[RECOVERY_SAVE] Committed step %d (.recovery_complete written in %.1fs, "
            "parent_formal=%d export_id=%s).",
            step_now,
            elapsed,
            parent_step,
            parent_eid,
        )
        # Recheck active ancestry right before pruning so a verdict arriving between
        # publication and pruning never deletes the prior recovery checkpoint.
        post_pub_abort = self._find_active_abort_marker(step_now)
        if post_pub_abort is not None:
            self.logger.warning(
                "[CHECKPOINT_HOLD] Active abort marker visible before recovery prune at step %d: "
                "%s (%s). Retaining prior recovery checkpoints and halting.",
                step_now,
                post_pub_abort,
                post_pub_abort.read_text().strip(),
            )
            return False
        self._prune_older_recovery_checkpoints(ckpts_dir, current_step=step_now)
        return True

    def _prune_older_recovery_checkpoints(self, ckpts_dir, *, current_step: int) -> None:
        import shutil
        from pathlib import Path

        root = Path(ckpts_dir)
        if not root.is_dir():
            return
        save_interval = int(self.cfg.runner.get("save_interval", -1) or -1)
        max_steps = int(self.max_steps)

        for cand in sorted(root.iterdir()):
            if not cand.is_dir():
                continue
            try:
                cand_step = parse_global_step_from_checkpoint_path(cand)
            except ValueError:
                continue
            if cand_step >= int(current_step):
                continue
            # Never prune scheduled formal or final checkpoints, even if a stray
            # .recovery_complete marker is present.
            if is_formal_checkpoint_step(cand_step, save_interval, max_steps):
                continue
            if (cand / "actor" / "deploy_gr00t" / ".export_complete").exists():
                continue
            rec_ok, _, _ = parse_recovery_marker(cand / "actor", expected_step=cand_step)
            if not rec_ok:
                continue
            shutil.rmtree(cand)
            self.logger.info(
                "[RECOVERY_PRUNE] Pruned superseded recovery checkpoint %s after step %d committed.",
                cand,
                current_step,
            )

    def set_max_steps(self):
        self.num_steps_per_epoch = 1
        self.max_steps = self.num_steps_per_epoch * self.cfg.runner.max_epochs

        if (max_steps := self.cfg.runner.get("max_steps", -1)) >= 0:
            self.max_steps = min(self.max_steps, max_steps)

    @property
    def epoch(self):
        return self.global_step // self.num_steps_per_epoch
