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

"""Unit tests for F4R Stage II GR00T-N1.7 operational guards and export atomicity."""

import json
import multiprocessing as mp
import os
import signal
import struct
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from torch.distributed import checkpoint as dcp

import rlinf.runners.embodied_runner as embodied_runner_mod
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.utils.checkpoint import (
    inspect_checkpoint_dir,
    select_latest_valid_checkpoint,
    validate_dcp_checkpoint,
)
from rlinf.utils.logging import get_logger


def _write_tiny_dcp(actor_dir: Path, step: int) -> Path:
    dcp_dir = actor_dir / "dcp_checkpoint"
    dcp_dir.mkdir(parents=True, exist_ok=True)
    dcp.save({"step_marker": torch.tensor([float(step)])}, checkpoint_id=str(dcp_dir))
    return dcp_dir


def _subproc_ordered_worker(conn, worker_idx: int, delay_s: float) -> None:
    try:
        cmd, payload = conn.recv()
        time.sleep(delay_s)
        conn.send(("ok", (worker_idx, cmd, payload)))
    finally:
        conn.close()


def _subproc_silent_sigterm_ignored_worker(conn, reply_immediately: bool) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        conn.send(("ready", None))
        cmd, payload = conn.recv()
        if reply_immediately:
            conn.send(("ok", (cmd, payload)))
        while True:
            time.sleep(60.0)
    finally:
        conn.close()


def _subproc_never_read_worker(conn) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        conn.send(("ready", None))
        # Intentionally NEVER call conn.recv() so parent send buffer stays 100% saturated.
        while True:
            time.sleep(60.0)
    finally:
        conn.close()


def _subproc_midframe_stall_worker(conn) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        # Write a valid 4-byte length header (1024 bytes) + 1 byte of payload so
        # parent Connection.poll(0) returns True while Connection.recv() blocks forever.
        os.write(conn.fileno(), struct.pack("!I", 1024) + b"X")
        while True:
            time.sleep(60.0)
    finally:
        conn.close()


class _StubHandle:
    def __init__(self, result=None, durations=None):
        self._result = result
        self._durations = durations or {}

    def wait(self):
        return self._result

    def consume_durations(self, return_per_rank=False):
        if return_per_rank:
            return dict(self._durations), [dict(self._durations)]
        return dict(self._durations)


class _StubMetricLogger:
    def __init__(self, cfg):
        self.log_path = cfg.runner.logger.log_path
        self.logged = []
        self.finished = False

    def log(self, data, step):
        self.logged.append((step, dict(data)))

    def finish(self):
        self.finished = True


class _StubEnv:
    worker_group_name = "env"

    def __init__(self, *, success_fn=None, fail_on_step: int | None = None):
        self.global_step = 0
        self.interact_steps = []
        self._success_fn = success_fn
        self._fail_on_step = fail_on_step

    def init_worker(self):
        return _StubHandle()

    def set_global_step(self, step):
        self.global_step = step
        return _StubHandle()

    def interact(self, **kwargs):
        step_idx = self.global_step
        if self._fail_on_step is not None and step_idx == self._fail_on_step:
            raise TimeoutError(f"SAPIEN_SUBPROC_TIMEOUT simulated at step_idx={step_idx}")
        self.interact_steps.append(step_idx)
        succ = 1.0 if self._success_fn is None else float(self._success_fn(step_idx))
        return _StubHandle(
            result=[
                {
                    "num_trajectories": torch.tensor([1.0]),
                    "success_once": torch.tensor([succ]),
                }
            ],
            durations={"interact": 0.01},
        )

    def prefetch_train_bootstrap(self, **kwargs):
        return _StubHandle()


class _StubRollout:
    worker_group_name = "rollout"

    def __init__(self):
        self.global_step = 0

    def init_worker(self):
        return _StubHandle()

    def set_global_step(self, step):
        self.global_step = step
        return _StubHandle()

    def sync_model_from_actor(self):
        return _StubHandle()

    def generate(self, **kwargs):
        return _StubHandle(durations={"generate": 0.01})


class _StubActor:
    worker_group_name = "actor"

    def __init__(self, *, metrics_fn=None, fail_save_steps=None):
        self.global_step = 0
        self.loaded_checkpoints = []
        self.saved_checkpoints = []
        self._metrics_fn = metrics_fn
        self._fail_save_steps = set(fail_save_steps or ())

    def init_worker(self):
        return _StubHandle()

    def load_checkpoint(self, path):
        self.loaded_checkpoints.append(path)
        return _StubHandle()

    def save_checkpoint(
        self,
        path,
        step,
        export_deploy: bool = True,
        save_full_model_weights: bool | None = None,
    ):
        self.saved_checkpoints.append(
            (path, step, export_deploy, save_full_model_weights)
        )
        if int(step) in self._fail_save_steps:
            raise IOError(f"simulated DCP save failure at step {step}")
        actor_dir = Path(path)
        _write_tiny_dcp(actor_dir, int(step))
        if export_deploy:
            deploy_dir = actor_dir / "deploy_gr00t"
            deploy_dir.mkdir(parents=True, exist_ok=True)
            (deploy_dir / "config.json").write_text('{"architectures": ["Gr00tN1d7"]}\n')
            (deploy_dir / "model.safetensors.index.json").write_text(
                '{"weight_map": {}}\n'
            )
            (deploy_dir / ".export_complete").write_text(
                json.dumps(
                    {"export_id": f"stub-export-{uuid.uuid4().hex}", "n_tensors": 1}
                )
                + "\n"
            )
        return _StubHandle()

    def set_global_step(self, step):
        self.global_step = step
        return _StubHandle()

    def sync_model_to_rollout(self):
        return _StubHandle()

    def recv_rollout_trajectories(self, **kwargs):
        return _StubHandle()

    def compute_advantages_and_returns(self):
        return _StubHandle(result=[{"advantages_mean": 0.0}])

    def run_training(self, **kwargs):
        metrics = {
            "actor/total_loss": 0.01,
            "actor/approx_kl": 0.005,
            "actor/clip_fraction": 0.05,
            "actor/grad_norm": 1.0,
            "sft_loss": 0.02,
            "ppo_loss": 0.01,
        }
        if self._metrics_fn is not None:
            metrics.update(self._metrics_fn(self.global_step))
        if "input_channel" in kwargs:
            return _StubHandle(
                result=[
                    {
                        "rollout_metrics": {"advantages_mean": 0.0},
                        "training_metrics": metrics,
                    }
                ],
                durations={"train": 0.01},
            )
        return _StubHandle(result=[metrics], durations={"train": 0.01})


def _make_complete_ckpt(
    out_dir: Path,
    exp_name: str,
    step: int,
    export_id: str | None = None,
    *,
    parent_formal_step: int | None = None,
    parent_formal_export_id: str | None = None,
) -> tuple[Path, str]:
    eid = export_id or f"export-{step}-{uuid.uuid4().hex}"
    ckpt_dir = out_dir / exp_name / "checkpoints" / f"global_step_{step}"
    actor_dir = ckpt_dir / "actor"
    _write_tiny_dcp(actor_dir, step)
    deploy_dir = actor_dir / "deploy_gr00t"
    deploy_dir.mkdir(parents=True, exist_ok=True)
    (deploy_dir / "config.json").write_text('{"architectures": ["Gr00tN1d7"]}\n')
    (deploy_dir / "model.safetensors.index.json").write_text('{"weight_map": {}}\n')
    sentinel_payload = {"export_id": eid, "n_tensors": 1, "step": int(step)}
    if parent_formal_step is not None:
        sentinel_payload["parent_formal_step"] = int(parent_formal_step)
        sentinel_payload["parent_formal_export_id"] = parent_formal_export_id
    (deploy_dir / ".export_complete").write_text(json.dumps(sentinel_payload) + "\n")
    return ckpt_dir, eid


def _make_recovery_ckpt(
    out_dir: Path,
    exp_name: str,
    step: int,
    *,
    parent_formal_step: int,
    parent_formal_export_id: str | None,
    guard_state: dict | None = None,
) -> Path:
    ckpt_dir = out_dir / exp_name / "checkpoints" / f"global_step_{step}"
    actor_dir = ckpt_dir / "actor"
    _write_tiny_dcp(actor_dir, step)
    payload = {
        "step": int(step),
        "recovery_only": True,
        "parent_formal_step": int(parent_formal_step),
        "parent_formal_export_id": parent_formal_export_id,
        "guard_state": guard_state
        or {"block_updates": 0, "block_completions": 0.0, "block_successes": 0.0},
    }
    _write_json(actor_dir / ".recovery_complete", payload)
    return ckpt_dir


def _write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload) + "\n")
    tmp.replace(path)


class TestGr00tN1d7F4RGuards(unittest.TestCase):
    def _build_runner(
        self,
        tmp_path: Path,
        *,
        max_epochs: int = 52,
        save_interval: int = 50,
        recovery_save_interval: int = -1,
        resume_dir: Path | None = None,
        use_training_pipeline: bool = False,
        hold_after_save: bool = True,
        env_success_fn=None,
        env_fail_on_step: int | None = None,
        actor_metrics_fn=None,
        actor_fail_save_steps=None,
    ):
        exp_name = "test_exp"
        cfg = OmegaConf.create(
            {
                "cluster": {"profiling": {"enabled": False}},
                "algorithm": {"rollout_epoch": 1},
                "actor": {"micro_batch_size": 4},
                "runner": {
                    "weight_sync_interval": 1,
                    "overlap_env_bootstrap": False,
                    "use_training_pipeline": use_training_pipeline,
                    "max_epochs": max_epochs,
                    "max_steps": -1,
                    "save_interval": save_interval,
                    "recovery_save_interval": recovery_save_interval,
                    "val_check_interval": -1,
                    "resume_dir": str(resume_dir) if resume_dir is not None else None,
                    "per_worker_log": False,
                    "fail_on_nonfinite_metrics": True,
                    "max_update_approx_kl": 0.025,
                    "max_update_clip_fraction": 0.20,
                    "zero_progress_block_steps": 50,
                    "hold_after_save_for_approval": hold_after_save,
                    "approval_poll_interval_s": 0.02,
                    "logger": {
                        "log_path": str(tmp_path),
                        "experiment_name": exp_name,
                    },
                },
            }
        )
        env = _StubEnv(success_fn=env_success_fn, fail_on_step=env_fail_on_step)
        rollout = _StubRollout()
        actor = _StubActor(
            metrics_fn=actor_metrics_fn,
            fail_save_steps=actor_fail_save_steps,
        )
        with (
            patch.object(
                embodied_runner_mod.Channel, "create", side_effect=lambda *a, **kw: object()
            ),
            patch.object(embodied_runner_mod, "MetricLogger", _StubMetricLogger),
            patch.object(
                embodied_runner_mod, "print_metrics_table", side_effect=lambda *a, **kw: None
            ),
        ):
            runner = EmbodiedRunner(cfg=cfg, actor=actor, rollout=rollout, env=env)
        return runner, env, actor, exp_name

    def test_restart_at_step50_blocks_until_valid_approval(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ckpt_dir, export_id = _make_complete_ckpt(tmp_path, "test_exp", 50)
            runner, env, actor, _ = self._build_runner(
                tmp_path, max_epochs=52, save_interval=50, resume_dir=ckpt_dir
            )
            runner.init_workers()
            self.assertEqual(runner.global_step, 50)
            self.assertEqual(actor.loaded_checkpoints, [str(ckpt_dir / "actor")])

            errors = []

            def _target():
                try:
                    runner.run()
                except Exception as exc:
                    errors.append(exc)

            t = threading.Thread(target=_target, daemon=True)
            t.start()

            await_path = tmp_path / "AWAITING_APPROVAL_step_50.json"
            deadline = time.time() + 3.0
            while not await_path.is_file() and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(
                await_path.is_file(),
                "Resumed step 50 must publish AWAITING_APPROVAL_step_50.json",
            )
            self.assertEqual(
                json.loads(await_path.read_text())["export_id"], export_id
            )
            self.assertEqual(
                env.interact_steps, [], "No rollout may begin before approval arrives"
            )

            approve_path = tmp_path / "APPROVED_step_50.json"
            for invalid_payload in (
                {"step": 50.9, "export_id": export_id, "gate_continue_pass": True, "astra_verdict": "GO"},
                {"step": 50, "export_id": export_id, "gate_continue_pass": True, "astra_verdict": "go"},
                {"step": 50, "export_id": export_id, "gate_continue_pass": False, "astra_verdict": "GO"},
                {"step": True, "export_id": export_id, "gate_continue_pass": True, "astra_verdict": "GO"},
                {"step": 51, "export_id": export_id, "gate_continue_pass": True, "astra_verdict": "GO"},
                {"step": 50, "gate_continue_pass": True, "astra_verdict": "GO"},
                {"step": 50, "export_id": "wrong-export-id", "gate_continue_pass": True, "astra_verdict": "GO"},
            ):
                _write_json(approve_path, invalid_payload)
                time.sleep(0.06)
                self.assertTrue(
                    t.is_alive(),
                    f"Invalid approval {invalid_payload!r} must NOT unblock hold",
                )
                self.assertEqual(
                    env.interact_steps,
                    [],
                    f"Rollout started on invalid approval {invalid_payload!r}",
                )

            _write_json(
                approve_path,
                {
                    "step": 50,
                    "export_id": export_id,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive(), "Valid approval must unblock resumed training")
            self.assertEqual(errors, [])
            self.assertEqual(env.interact_steps, [50, 51])
            self.assertEqual(runner.global_step, 52)

    def test_reexported_step100_rejects_stale_approval_while_approved_restart_proceeds(
        self,
    ):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            # Seed approved preceding formal step 50 so off-interval step 99 is eligible.
            _, eid_50 = _make_complete_ckpt(tmp_path, "test_exp", 50)
            _write_json(
                tmp_path / "APPROVED_step_50.json",
                {
                    "step": 50,
                    "export_id": eid_50,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )
            # Pre-seed an approval belonging to a PREVIOUS step-100 export.
            approve_path = tmp_path / "APPROVED_step_100.json"
            _write_json(
                approve_path,
                {
                    "step": 100,
                    "export_id": "previous-step100-export-id",
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )
            # Run update 100 (step index 99 -> global_step 100) from verified recovery step 99
            # so a NEW step-100 formal export is written.
            ckpt_99 = _make_recovery_ckpt(
                tmp_path,
                "test_exp",
                99,
                parent_formal_step=50,
                parent_formal_export_id=eid_50,
            )
            runner, env, _, _ = self._build_runner(
                tmp_path, max_epochs=101, save_interval=50, resume_dir=ckpt_99
            )
            runner.init_workers()
            self.assertEqual(runner.global_step, 99)

            errors = []

            def _target():
                try:
                    runner.run()
                except Exception as exc:
                    errors.append(exc)

            t = threading.Thread(target=_target, daemon=True)
            t.start()

            await_path = tmp_path / "AWAITING_APPROVAL_step_100.json"
            deadline = time.time() + 3.0
            while not await_path.is_file() and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(await_path.is_file())
            new_export_id = json.loads(await_path.read_text())["export_id"]
            self.assertNotEqual(new_export_id, "previous-step100-export-id")

            # Runner MUST remain held on the stale step-100 approval; update 101 (step 100) must NOT run.
            time.sleep(0.10)
            self.assertTrue(
                t.is_alive(),
                "Re-exported step 100 must NOT inherit approval from a previous export",
            )
            self.assertEqual(env.interact_steps, [99])

            # Bind approval to the new export_id -> update 101 proceeds cleanly.
            _write_json(
                approve_path,
                {
                    "step": 100,
                    "export_id": new_export_id,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(env.interact_steps, [99, 100])
            self.assertEqual(runner.global_step, 101)

            # Restarting from that EXACT approved step-100 export proceeds without hanging.
            ckpt_100 = tmp_path / "test_exp" / "checkpoints" / "global_step_100"
            runner2, env2, _, _ = self._build_runner(
                tmp_path, max_epochs=101, save_interval=50, resume_dir=ckpt_100
            )
            runner2.init_workers()
            self.assertEqual(runner2.global_step, 100)
            runner2.run()
            self.assertEqual(env2.interact_steps, [100])
            self.assertEqual(runner2.global_step, 101)

    def test_restart_via_run_pipeline_blocks_until_valid_approval(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ckpt_dir, export_id = _make_complete_ckpt(tmp_path, "test_exp", 50)
            runner, env, _, _ = self._build_runner(
                tmp_path,
                max_epochs=51,
                save_interval=50,
                resume_dir=ckpt_dir,
                use_training_pipeline=True,
            )
            runner.init_workers()
            self.assertEqual(runner.global_step, 50)

            errors = []

            def _target():
                try:
                    runner.run()
                except Exception as exc:
                    errors.append(exc)

            t = threading.Thread(target=_target, daemon=True)
            t.start()

            await_path = tmp_path / "AWAITING_APPROVAL_step_50.json"
            deadline = time.time() + 3.0
            while not await_path.is_file() and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(await_path.is_file())
            self.assertEqual(env.interact_steps, [])

            _write_json(
                tmp_path / "APPROVED_step_50.json",
                {
                    "step": 50,
                    "export_id": export_id,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(env.interact_steps, [50])
            self.assertEqual(runner.global_step, 51)

    def test_restart_at_step50_with_abort_marker_runs_zero_rollouts(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ckpt_dir, _ = _make_complete_ckpt(tmp_path, "test_exp", 50)
            _write_json(tmp_path / "ABORT_step_50.json", {"reason": "gate_failed"})
            runner, env, _, _ = self._build_runner(
                tmp_path, max_epochs=52, save_interval=50, resume_dir=ckpt_dir
            )
            runner.init_workers()
            runner.run()
            self.assertEqual(env.interact_steps, [])
            self.assertEqual(runner.global_step, 50)

    def test_restart_with_pause_reason_raises_before_first_rollout(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ckpt_dir, _ = _make_complete_ckpt(tmp_path, "test_exp", 50)
            _write_json(
                tmp_path / "PAUSE_REASON.json",
                {"action": "PAUSE", "reason": "approx_kl_exceeded", "global_step": 50},
            )
            runner, env, _, _ = self._build_runner(
                tmp_path, max_epochs=52, save_interval=50, resume_dir=ckpt_dir
            )
            runner.init_workers()
            with self.assertRaisesRegex(RuntimeError, "unresolved pause file"):
                runner.run()
            self.assertEqual(env.interact_steps, [])
            runner._finish_run()

    def test_step_guards_thresholds_nonfinite_and_nan_progress(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            runner, _, _, _ = self._build_runner(tmp_path, max_epochs=60)
            pause_file = tmp_path / "PAUSE_REASON.json"

            # Equality passes for both KL and clip_fraction.
            runner.global_step = 1
            runner._enforce_step_guards(
                {
                    "train/actor/approx_kl": 0.025,
                    "train/actor/clip_fraction": 0.20,
                    "train/ppo_loss": 0.01,
                    "train/sft_loss": 0.02,
                    "env/num_trajectories": 2.0,
                    "env/success_once": 0.5,
                }
            )
            self.assertFalse(pause_file.exists())

            # KL > 0.025 pauses.
            with self.assertRaisesRegex(RuntimeError, "approx_kl"):
                runner._enforce_step_guards({"train/actor/approx_kl": 0.0251})
            self.assertEqual(
                json.loads(pause_file.read_text())["reason"], "approx_kl_exceeded"
            )
            pause_file.unlink()

            # clip_fraction > 0.20 pauses.
            with self.assertRaisesRegex(RuntimeError, "clip_fraction"):
                runner._enforce_step_guards({"train/actor/clip_fraction": 0.201})
            self.assertEqual(
                json.loads(pause_file.read_text())["reason"], "clip_fraction_exceeded"
            )
            pause_file.unlink()

            # NaN PPO loss stops.
            with self.assertRaisesRegex(RuntimeError, "Non-finite training metric"):
                runner._enforce_step_guards({"train/ppo_loss": float("nan")})
            self.assertEqual(
                json.loads(pause_file.read_text())["reason"], "nonfinite_metric"
            )
            pause_file.unlink()

            # Non-finite env/success_once stops immediately rather than poisoning 50-step sum.
            runner._guard_block_completions = 0.0
            runner._guard_block_successes = 0.0
            runner._guard_block_updates = 0
            with self.assertRaisesRegex(RuntimeError, "Non-finite progress metric"):
                runner._enforce_step_guards(
                    {"env/num_trajectories": 1.0, "env/success_once": float("nan")}
                )
            self.assertEqual(
                json.loads(pause_file.read_text())["reason"],
                "nonfinite_progress_metric",
            )
            pause_file.unlink()

            # Finite 50-step block with zero successes pauses on update 50.
            runner._guard_block_completions = 0.0
            runner._guard_block_successes = 0.0
            runner._guard_block_updates = 0
            for s in range(1, 50):
                runner.global_step = s
                runner._enforce_step_guards(
                    {"env/num_trajectories": 1.0, "env/success_once": 0.0}
                )
            runner.global_step = 50
            with self.assertRaisesRegex(RuntimeError, "50-update block"):
                runner._enforce_step_guards(
                    {"env/num_trajectories": 1.0, "env/success_once": 0.0}
                )
            self.assertEqual(
                json.loads(pause_file.read_text())["reason"],
                "zero_completions_or_successes_in_block",
            )
            runner._finish_run()

    def test_export_deployment_checkpoint_invalidates_sentinel_and_replaces_partial_metadata(
        self,
    ):
        from rlinf.models.embodiment.gr00t.gr00t_n1d7 import gr00t_action_model as gam

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            src = tmp_path / "src_ckpt"
            (src / "processor").mkdir(parents=True)
            (src / "processor" / "a.txt").write_text("fresh_a")
            (src / "processor" / "b.txt").write_text("fresh_b")
            (src / "experiment_cfg").mkdir(parents=True)
            (src / "experiment_cfg" / "meta.json").write_text('{"ok": true}\n')
            (src / "config.json").write_text(
                json.dumps(
                    {
                        "r2s2r_task_prompt": "oven prompt",
                        "r2s2r_image_only": True,
                        "r2s2r_action_convention": "eef_delta_6d",
                    }
                )
            )
            (src / "statistics.json").write_text('{"v": 2}\n')

            dst = tmp_path / "dst_ckpt"
            (dst / "processor").mkdir(parents=True)
            # Simulate an interrupted previous export + a stale completion marker.
            (dst / "processor" / "a.txt").write_text("corrupt_partial")
            (dst / "processor" / "stale_orphan.txt").write_text("must_be_removed")
            (dst / ".export_complete").write_text('{"stale": true}\n')

            sentinel_seen_during_save = []

            def _fake_save_pretrained(_self, out_dir, state_dict):
                out = Path(out_dir)
                sentinel_seen_during_save.append((out / ".export_complete").exists())
                assert "action_head.value_head.weight" not in state_dict
                assert "action_head.reinflow_explore_noise_net.w" not in state_dict
                assert "action_head.model.weight" in state_dict
                (out / "config.json").write_text(json.dumps({"architectures": ["Old"]}))
                (out / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {}})
                )

            dummy = SimpleNamespace(model_path=str(src))
            raw_sd = {
                "action_head.model.weight": torch.zeros(2),
                "action_head.value_head.weight": torch.ones(2),
                "action_head.reinflow_explore_noise_net.w": torch.ones(2),
            }

            # 1) Interrupted export leaves .export_complete absent.
            def _failing_save(_self, out_dir, state_dict):
                assert not (Path(out_dir) / ".export_complete").exists()
                raise IOError("simulated disk interruption")

            with patch.object(gam.Gr00tN1d7, "save_pretrained", _failing_save):
                with self.assertRaisesRegex(IOError, "simulated disk interruption"):
                    gam.GR00T_N1_7_ForRLActionPrediction.export_deployment_checkpoint(
                        dummy, dst, source_checkpoint_dir=src, state_dict=raw_sd
                    )
            self.assertFalse((dst / ".export_complete").exists())

            # 2) Retry fully replaces partial processor/ and publishes fresh .export_complete.
            (dst / ".export_complete").write_text('{"stale": true}\n')
            with patch.object(gam.Gr00tN1d7, "save_pretrained", _fake_save_pretrained):
                gam.GR00T_N1_7_ForRLActionPrediction.export_deployment_checkpoint(
                    dummy, dst, source_checkpoint_dir=src, state_dict=raw_sd
                )
            self.assertEqual(sentinel_seen_during_save, [False])
            self.assertTrue((dst / ".export_complete").is_file())
            meta1 = json.loads((dst / ".export_complete").read_text())
            self.assertIsInstance(meta1.get("export_id"), str)
            self.assertTrue(len(meta1["export_id"]) >= 16)
            self.assertEqual((dst / "processor" / "a.txt").read_text(), "fresh_a")
            self.assertEqual((dst / "processor" / "b.txt").read_text(), "fresh_b")
            self.assertFalse((dst / "processor" / "stale_orphan.txt").exists())
            cfg_written = json.loads((dst / "config.json").read_text())
            self.assertEqual(cfg_written["r2s2r_task_prompt"], "oven prompt")
            self.assertEqual(cfg_written["architectures"], ["Gr00tN1d7"])

            # 3) A subsequent re-export rotates export_id cleanly.
            with patch.object(gam.Gr00tN1d7, "save_pretrained", _fake_save_pretrained):
                gam.GR00T_N1_7_ForRLActionPrediction.export_deployment_checkpoint(
                    dummy, dst, source_checkpoint_dir=src, state_dict=raw_sd
                )
            meta2 = json.loads((dst / ".export_complete").read_text())
            self.assertNotEqual(meta1["export_id"], meta2["export_id"])

    def test_backbone_freeze_latch_and_exact_202_token_guard(self):
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
            _CACHED_BACKBONE_PREFIX,
            GR00T_N1_7_ForRLActionPrediction,
        )

        class _DummyModel:
            def __init__(self, tune_llm=False, tune_visual=False, trainable_param=False):
                self.config = SimpleNamespace(
                    tune_llm=tune_llm, tune_visual=tune_visual, tune_top_llm_layers=0
                )
                self.backbone = torch.nn.Linear(2, 2)
                for p in self.backbone.parameters():
                    p.requires_grad = trainable_param
                self._verified_backbone_strictly_frozen = None
                self.obs_converter_type = "r2s2r_oven"
                self.padding_value = 202

        # Unlatched with a trainable backbone weight denies cache.
        m_train = _DummyModel(trainable_param=True)
        self.assertFalse(
            GR00T_N1_7_ForRLActionPrediction._backbone_is_strictly_frozen(m_train)
        )
        self.assertFalse(
            GR00T_N1_7_ForRLActionPrediction.verify_and_latch_backbone_freeze_status(
                m_train
            )
        )
        self.assertFalse(
            GR00T_N1_7_ForRLActionPrediction._backbone_is_strictly_frozen(m_train)
        )

        # Frozen weights + optimizer containing a backbone param still latches False.
        m_opt = _DummyModel(trainable_param=False)
        opt = torch.optim.SGD(list(m_opt.backbone.parameters()), lr=1e-3)
        self.assertFalse(
            GR00T_N1_7_ForRLActionPrediction.verify_and_latch_backbone_freeze_status(
                m_opt, optimizer=opt
            )
        )
        self.assertFalse(
            GR00T_N1_7_ForRLActionPrediction._backbone_is_strictly_frozen(m_opt)
        )

        # Frozen weights + disjoint optimizer latches True.
        m_frozen = _DummyModel(trainable_param=False)
        other_head = torch.nn.Linear(2, 2)
        opt_head = torch.optim.SGD(list(other_head.parameters()), lr=1e-3)
        self.assertTrue(
            GR00T_N1_7_ForRLActionPrediction.verify_and_latch_backbone_freeze_status(
                m_frozen, optimizer=opt_head
            )
        )
        self.assertTrue(
            GR00T_N1_7_ForRLActionPrediction._backbone_is_strictly_frozen(m_frozen)
        )

        # Exact 202-token check accepts full-ones (B, 202) and rejects short/padded masks.
        assert_exact = GR00T_N1_7_ForRLActionPrediction._assert_oven_exact_token_length
        ok_mask = torch.ones(2, 202, dtype=torch.long)
        assert_exact(m_frozen, {"attention_mask": ok_mask})
        assert_exact(
            m_frozen, {f"{_CACHED_BACKBONE_PREFIX}backbone_attention_mask": ok_mask}
        )

        with self.assertRaisesRegex(ValueError, "exact 202 valid tokens"):
            assert_exact(
                m_frozen, {"attention_mask": torch.ones(2, 570, dtype=torch.long)}
            )

        short_mask = torch.ones(2, 202, dtype=torch.long)
        short_mask[1, -1] = 0
        with self.assertRaisesRegex(ValueError, "exact 202 valid tokens"):
            assert_exact(
                m_frozen,
                {f"{_CACHED_BACKBONE_PREFIX}backbone_attention_mask": short_mask},
            )

    def test_subproc_watchdog_out_of_order_silent_sigterm_ignored_and_midframe_stall(
        self,
    ):
        from rlinf.envs.sim.maniskill.r2s2r_oven_env import R2S2ROvenEnv

        ctx = mp.get_context("spawn")

        # 1) Readiness-order reply draining preserves strict worker/lane index order.
        env_ord = R2S2ROvenEnv.__new__(R2S2ROvenEnv)
        env_ord._worker_procs = []
        env_ord._worker_conns = []
        env_ord._worker_slices = [(0, 1), (1, 2), (2, 3)]
        delays = [0.20, 0.30, 0.02]
        for idx, delay_s in enumerate(delays):
            p_conn, c_conn = ctx.Pipe(duplex=True)
            proc = ctx.Process(
                target=_subproc_ordered_worker, args=(c_conn, idx, delay_s), daemon=True
            )
            proc.start()
            c_conn.close()
            env_ord._worker_procs.append(proc)
            env_ord._worker_conns.append(p_conn)
        try:
            cmds = [("chunk_step", f"lane_{i}") for i in range(3)]
            replies = env_ord._exchange_with_workers("chunk_step", cmds, timeout_s=5.0)
            self.assertEqual(
                replies,
                [
                    ("ok", (0, "chunk_step", "lane_0")),
                    ("ok", (1, "chunk_step", "lane_1")),
                    ("ok", (2, "chunk_step", "lane_2")),
                ],
            )
        finally:
            env_ord.close()

        # 2) Silent worker ignoring SIGTERM triggers SAPIEN_SUBPROC_TIMEOUT + SIGKILL.
        env_silent = R2S2ROvenEnv.__new__(R2S2ROvenEnv)
        env_silent._worker_procs = []
        env_silent._worker_conns = []
        env_silent._worker_slices = [(0, 1), (1, 2)]
        pids_silent = []
        for reply_now in (True, False):
            p_conn, c_conn = ctx.Pipe(duplex=True)
            proc = ctx.Process(
                target=_subproc_silent_sigterm_ignored_worker,
                args=(c_conn, reply_now),
                daemon=True,
            )
            proc.start()
            c_conn.close()
            env_silent._worker_procs.append(proc)
            env_silent._worker_conns.append(p_conn)
            pids_silent.append(proc.pid)

        # Wait for both spawned workers to boot and install SIG_IGN before timing chunk_step.
        ready_replies = env_silent._exchange_with_workers("ready", None, timeout_s=10.0)
        self.assertEqual(ready_replies, [("ready", None), ("ready", None)])

        t0 = time.monotonic()
        with self.assertLogs(get_logger(), level="ERROR") as cm:
            with self.assertRaisesRegex(TimeoutError, "SAPIEN_SUBPROC_TIMEOUT"):
                env_silent._exchange_with_workers(
                    "chunk_step",
                    [("chunk_step", 0), ("chunk_step", 1)],
                    timeout_s=0.4,
                )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 6.0, f"Silent watchdog took too long: {elapsed:.2f}s")
        err_text = "\n".join(cm.output)
        self.assertIn("SAPIEN_SUBPROC_TIMEOUT", err_text)
        self.assertIn(f"pending=[w1(pid={pids_silent[1]})]", err_text)
        self.assertEqual(env_silent._worker_procs, [])
        self.assertEqual(env_silent._worker_conns, [])
        for pid in pids_silent:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

        # 3) Mid-frame stalled child (poll()==True then recv() blocks) unblocks and dies.
        env_mid = R2S2ROvenEnv.__new__(R2S2ROvenEnv)
        p_conn, c_conn = ctx.Pipe(duplex=True)
        proc_mid = ctx.Process(
            target=_subproc_midframe_stall_worker, args=(c_conn,), daemon=True
        )
        proc_mid.start()
        c_conn.close()
        mid_pid = proc_mid.pid
        env_mid._worker_procs = [proc_mid]
        env_mid._worker_conns = [p_conn]
        env_mid._worker_slices = [(0, 1)]

        # Confirm the partial frame arrived so poll() is genuinely True before recv().
        self.assertTrue(
            p_conn.poll(3.0), "Expected partial frame bytes to make poll() return True"
        )
        t0 = time.monotonic()
        with self.assertLogs(get_logger(), level="ERROR") as cm_mid:
            with self.assertRaisesRegex(TimeoutError, "SAPIEN_SUBPROC_TIMEOUT"):
                env_mid._exchange_with_workers("chunk_step", None, timeout_s=0.4)
        elapsed_mid = time.monotonic() - t0
        self.assertLess(
            elapsed_mid, 6.0, f"Mid-frame watchdog took too long: {elapsed_mid:.2f}s"
        )
        mid_log = "\n".join(cm_mid.output)
        self.assertIn("SAPIEN_SUBPROC_TIMEOUT", mid_log)
        self.assertIn(f"w0(pid={mid_pid})", mid_log)
        with self.assertRaises(ProcessLookupError):
            os.kill(mid_pid, 0)

        # 4) Saturated duplex pipe with a synchronized NEVER-reading SIG_IGN peer AND
        #    one extra peer descriptor held open (plus EPERM at socket.shutdown):
        #    close() MUST stay bounded (< 5.5s) without mocking any internal RLinf helper,
        #    kill the worker, and return even while the extra peer descriptor stays open!
        env_sat = R2S2ROvenEnv.__new__(R2S2ROvenEnv)
        p_conn, c_conn = ctx.Pipe(duplex=True)
        extra_peer_fd = os.dup(c_conn.fileno())
        proc_sat = ctx.Process(
            target=_subproc_never_read_worker,
            args=(c_conn,),
            daemon=True,
        )
        proc_sat.start()
        c_conn.close()
        sat_pid = proc_sat.pid
        env_sat._worker_procs = [proc_sat]
        env_sat._worker_conns = [p_conn]
        env_sat._worker_slices = [(0, 1)]
        try:
            self.assertEqual(
                env_sat._exchange_with_workers("ready", None, timeout_s=10.0),
                [("ready", None)],
            )
            os.set_blocking(p_conn.fileno(), False)
            hit_eagain = False
            try:
                chunk = b"A" * 65536
                for _ in range(512):
                    try:
                        os.write(p_conn.fileno(), chunk)
                    except BlockingIOError:
                        hit_eagain = True
                        break
            finally:
                os.set_blocking(p_conn.fileno(), True)
            self.assertTrue(hit_eagain, "Expected duplex pipe send buffer to saturate")

            import errno
            import socket as _socket_mod

            def _eperm_shutdown(_self, _how):
                raise PermissionError(errno.EPERM, "Operation not permitted")

            t0 = time.monotonic()
            with patch.object(_socket_mod.socket, "shutdown", _eperm_shutdown):
                env_sat.close()
            elapsed_sat = time.monotonic() - t0
            self.assertGreaterEqual(
                elapsed_sat,
                1.4,
                f"Expected close() 1.5s send deadline on saturated pipe, finished in {elapsed_sat:.2f}s",
            )
            self.assertLess(
                elapsed_sat,
                6.5,
                f"close() hung on saturated pipe with open peer fd ({elapsed_sat:.2f}s)",
            )
            self.assertEqual(env_sat._worker_procs, [])
            self.assertEqual(env_sat._worker_conns, [])
            with self.assertRaises(ProcessLookupError):
                os.kill(sat_pid, 0)
        finally:
            os.close(extra_peer_fd)

        # Also confirm close() emits SAPIEN_SUBPROC_SURVIVORS via logger.error when a child stays alive.
        env_surv = R2S2ROvenEnv.__new__(R2S2ROvenEnv)
        fake_proc = SimpleNamespace(
            is_alive=lambda: True,
            pid=999999,
            terminate=lambda: None,
            kill=lambda: None,
            join=lambda timeout=None: None,
        )
        fake_conn = SimpleNamespace(send=lambda *_a: None, close=lambda: None, fileno=lambda: -1)
        env_surv._worker_procs = [fake_proc]
        env_surv._worker_conns = [fake_conn]
        env_surv._worker_slices = [(0, 1)]
        with (
            self.assertLogs(get_logger(), level="ERROR") as cm_surv,
            patch.object(time, "monotonic", side_effect=[0.0, 0.1, 0.0, 10.0, 10.0, 20.0, 20.0, 25.0, 30.0]),
        ):
            env_surv.close()
        self.assertIn(
            "SAPIEN_SUBPROC_SURVIVORS op=close surviving_pids=[999999]",
            "\n".join(cm_surv.output),
        )

    def test_recovery_lifecycle_50_60_70_guard_fail_and_100_protection(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            exp_name = "test_exp"
            ckpts_root = tmp_path / exp_name / "checkpoints"

            # Seed approved formal step 50 (+ plant a stray .recovery_complete on 50 to
            # verify formal checkpoints are NEVER pruned by recovery rotation).
            ckpt_50, eid_50 = _make_complete_ckpt(tmp_path, exp_name, 50)
            _write_json(
                ckpt_50 / "actor" / ".recovery_complete",
                {"step": 50, "recovery_only": True},
            )
            _write_json(
                tmp_path / "APPROVED_step_50.json",
                {
                    "step": 50,
                    "export_id": eid_50,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )

            # 1) Run 50 -> 70 (max_epochs=200) and simulate a Vulkan hang on update 71
            #    (_step == 70, zero successes to verify guard_state persistence across recovery resume!).
            runner, env, actor, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_50,
                env_success_fn=lambda _step: 0.0,
                env_fail_on_step=70,
            )
            runner.init_workers()
            with self.assertRaisesRegex(TimeoutError, "SAPIEN_SUBPROC_TIMEOUT"):
                runner.run()
            runner._finish_run()
            self.assertEqual(runner.global_step, 70)
            self.assertEqual(env.interact_steps, list(range(50, 70)))
            # Both 60 and 70 must save DCP-only (export_deploy=False, save_full_model_weights=False).
            self.assertEqual(
                [(s, ed, sf) for _, s, ed, sf in actor.saved_checkpoints],
                [(60, False, False), (70, False, False)],
            )
            # 50 survives rotation (despite stray marker); 60 was pruned after 70 committed; 70 exists.
            self.assertTrue(ckpt_50.is_dir())
            self.assertFalse((ckpts_root / "global_step_60").exists())
            ckpt_70 = ckpts_root / "global_step_70"
            self.assertTrue((ckpt_70 / "actor" / ".recovery_complete").is_file())
            self.assertFalse((ckpt_70 / "actor" / "deploy_gr00t").exists())
            self.assertFalse((tmp_path / "AWAITING_APPROVAL_step_60.json").exists())
            self.assertFalse((tmp_path / "AWAITING_APPROVAL_step_70.json").exists())
            rec70 = json.loads((ckpt_70 / "actor" / ".recovery_complete").read_text())
            self.assertEqual(rec70["step"], 70)
            self.assertIs(rec70["recovery_only"], True)
            self.assertEqual(rec70["parent_formal_step"], 50)
            self.assertEqual(rec70["parent_formal_export_id"], eid_50)
            self.assertEqual(rec70["guard_state"]["block_updates"], 20)
            self.assertEqual(rec70["guard_state"]["block_completions"], 20.0)
            self.assertEqual(rec70["guard_state"]["block_successes"], 0.0)

            # 2) Failed save at step 80 (in max_epochs=200 run) must NOT prune 70 and must NOT publish 80 marker.
            runner_fail_io, _, _, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_70,
                actor_fail_save_steps={80},
            )
            runner_fail_io.init_workers()
            with self.assertRaisesRegex(IOError, "simulated DCP save failure at step 80"):
                runner_fail_io.run()
            runner_fail_io._finish_run()
            self.assertTrue(ckpt_70.is_dir(), "70 must NOT be pruned when 80 fails")
            self.assertFalse(
                (ckpts_root / "global_step_80" / "actor" / ".recovery_complete").exists()
            )

            # 3) Guard failure on step 80 (approx_kl > 0.025) writes PAUSE_REASON and
            #    publishes NOTHING for step 80 (guards execute BEFORE checkpoint save!).
            runner_guard, _, actor_guard, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_70,
                actor_metrics_fn=lambda s: {"actor/approx_kl": 0.05} if s == 79 else {},
            )
            runner_guard.init_workers()
            with self.assertRaisesRegex(RuntimeError, "approx_kl"):
                runner_guard.run()
            runner_guard._finish_run()
            self.assertEqual(actor_guard.saved_checkpoints, [])
            self.assertTrue((tmp_path / "PAUSE_REASON.json").is_file())
            self.assertFalse(
                (ckpts_root / "global_step_80" / "actor" / ".recovery_complete").exists()
            )
            self.assertTrue(ckpt_70.is_dir())
            (tmp_path / "PAUSE_REASON.json").unlink()

            # 4) Persisted progress-guard state across recovery resume: resuming from 70
            #    (already 20 zero-success updates) with 30 more zero-success updates MUST
            #    trip the 50-update zero-progress guard right at step 100 (and save NO 100!).
            runner_zero, _, actor_zero, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_70,
                env_success_fn=lambda _step: 0.0,
            )
            runner_zero.init_workers()
            self.assertEqual(runner_zero._guard_block_updates, 20)
            with self.assertRaisesRegex(RuntimeError, "50-update block"):
                runner_zero.run()
            runner_zero._finish_run()
            self.assertEqual(runner_zero.global_step, 100)
            self.assertEqual(
                json.loads((tmp_path / "PAUSE_REASON.json").read_text())["reason"],
                "zero_completions_or_successes_in_block",
            )
            self.assertFalse(
                (ckpts_root / "global_step_100" / "actor" / "deploy_gr00t" / ".export_complete").exists()
            )
            # Step 90 recovery was cleanly saved and pruned 70 & 80; 50 still survived.
            self.assertTrue((ckpts_root / "global_step_90" / "actor" / ".recovery_complete").is_file())
            self.assertTrue(ckpt_50.is_dir())
            (tmp_path / "PAUSE_REASON.json").unlink()

            # 5) Incomplete step 100 (valid DCP, missing .export_complete, even with a
            #    stray .recovery_complete) falls back to 90 and regenerates 100, which
            #    MUST hold before step 101!
            ckpt_100 = ckpts_root / "global_step_100"
            _write_tiny_dcp(ckpt_100 / "actor", 100)
            _write_json(
                ckpt_100 / "actor" / ".recovery_complete",
                {
                    "step": 100,
                    "recovery_only": True,
                    "parent_formal_step": 50,
                    "parent_formal_export_id": eid_50,
                },
            )
            selected, rejected, had_existing = select_latest_valid_checkpoint(
                ckpts_root,
                save_interval=50,
                max_steps=200,
                out_dir=tmp_path,
                require_formal_approval_for_recovery=True,
            )
            self.assertTrue(had_existing)
            self.assertIsNotNone(selected)
            self.assertEqual(selected.step, 90)
            self.assertEqual(selected.kind, "recovery")
            self.assertEqual([r.step for r in rejected], [100])

            # Explicit resume on incomplete 100 must also fail closed.
            runner_bad100, _, _, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_100,
            )
            with self.assertRaisesRegex(RuntimeError, "invalid checkpoint"):
                runner_bad100.init_workers()
            runner_bad100._finish_run()

            # Resume from 90 (with successes=1.0) -> regenerates 100 and holds BEFORE step 101.
            runner_regen, env_regen, _, _ = self._build_runner(
                tmp_path,
                max_epochs=101,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=selected.path,
            )
            runner_regen.init_workers()
            errors = []

            def _run_regen():
                try:
                    runner_regen.run()
                except Exception as exc:
                    errors.append(exc)

            t = threading.Thread(target=_run_regen, daemon=True)
            t.start()
            await_100 = tmp_path / "AWAITING_APPROVAL_step_100.json"
            deadline = time.time() + 5.0
            while not await_100.is_file() and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(await_100.is_file())
            eid_100_v1 = json.loads(await_100.read_text())["export_id"]
            self.assertFalse((ckpt_100 / "actor" / ".recovery_complete").exists())
            time.sleep(0.08)
            self.assertTrue(t.is_alive())
            self.assertEqual(env_regen.interact_steps, list(range(90, 100)))

            # Abort cleanly to finish thread, then test stale recovery 110 rejection.
            _write_json(tmp_path / "ABORT_step_100.json", {"reason": "test_hold"})
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            (tmp_path / "ABORT_step_100.json").unlink()

            # 6) Stale/unapproved recovery 110 CANNOT bypass unresolved or re-exported 100!
            ckpt_110 = _make_recovery_ckpt(
                tmp_path,
                exp_name,
                110,
                parent_formal_step=100,
                parent_formal_export_id=eid_100_v1,
            )
            # 6a: step 100 has NO APPROVED_step_100.json -> 110 rejected, falls back to 100.
            sel_unapp, rej_unapp, _ = select_latest_valid_checkpoint(
                ckpts_root,
                save_interval=50,
                max_steps=200,
                out_dir=tmp_path,
                require_formal_approval_for_recovery=True,
            )
            self.assertEqual(sel_unapp.step, 100)
            self.assertEqual([r.step for r in rej_unapp], [110])
            runner_110_unapp, _, _, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_110,
            )
            with self.assertRaisesRegex(RuntimeError, "missing approval file"):
                runner_110_unapp.init_workers()
            runner_110_unapp._finish_run()

            # 6b: step 100 is re-exported with a NEW export_id and approved for the new ID ->
            #     stale 110 (still bound to eid_100_v1) MUST still be rejected!
            _, eid_100_v2 = _make_complete_ckpt(tmp_path, exp_name, 100)
            self.assertNotEqual(eid_100_v1, eid_100_v2)
            _write_json(
                tmp_path / "APPROVED_step_100.json",
                {
                    "step": 100,
                    "export_id": eid_100_v2,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )
            sel_reexp, rej_reexp, _ = select_latest_valid_checkpoint(
                ckpts_root,
                save_interval=50,
                max_steps=200,
                out_dir=tmp_path,
                require_formal_approval_for_recovery=True,
            )
            self.assertEqual(sel_reexp.step, 100)
            self.assertEqual([r.step for r in rej_reexp], [110])
            self.assertIn("stale parent_formal_export_id", rej_reexp[0].reason)

            # 7) Existing run directory corruption cases ALL fail closed (never restart at 0):
            # 7a: corrupt DCP metadata.
            corrupt_root = tmp_path / "corrupt_exp" / "checkpoints"
            bad_50 = corrupt_root / "global_step_50" / "actor" / "dcp_checkpoint"
            bad_50.mkdir(parents=True)
            (bad_50 / ".metadata").write_bytes(b"corrupt")
            sel_c, rej_c, had_c = select_latest_valid_checkpoint(
                corrupt_root,
                save_interval=50,
                max_steps=200,
                out_dir=tmp_path / "corrupt_exp",
                require_formal_approval_for_recovery=True,
            )
            self.assertTrue(had_c)
            self.assertIsNone(sel_c)
            self.assertEqual(len(rej_c), 1)

            # 7b: empty checkpoints dir fails closed.
            empty_out = tmp_path / "empty_ckpts_run"
            (empty_out / "empty_ckpts_run" / "checkpoints").mkdir(parents=True)
            sel_e, _, had_e = select_latest_valid_checkpoint(
                empty_out / "empty_ckpts_run" / "checkpoints",
                save_interval=50,
                max_steps=200,
                out_dir=empty_out,
                require_formal_approval_for_recovery=True,
            )
            self.assertTrue(had_e)
            self.assertIsNone(sel_e)

            # 7c: malformed-only checkpoint entry fails closed.
            malf_out = tmp_path / "malformed_run"
            (malf_out / "malformed_run" / "checkpoints" / "global_step_bad").mkdir(parents=True)
            sel_m, rej_m, had_m = select_latest_valid_checkpoint(
                malf_out / "malformed_run" / "checkpoints",
                save_interval=50,
                max_steps=200,
                out_dir=malf_out,
                require_formal_approval_for_recovery=True,
            )
            self.assertTrue(had_m)
            self.assertIsNone(sel_m)
            self.assertEqual(len(rej_m), 1)

            # 7d: missing checkpoints dir with surviving train.log or APPROVED_step_50.json fails closed.
            log_only_out = tmp_path / "log_only_run"
            log_only_out.mkdir(parents=True)
            (log_only_out / "train.log").write_text("prior training output\n")
            sel_l, _, had_l = select_latest_valid_checkpoint(
                log_only_out / "log_only_run" / "checkpoints",
                save_interval=50,
                max_steps=200,
                out_dir=log_only_out,
                require_formal_approval_for_recovery=True,
            )
            self.assertTrue(had_l)
            self.assertIsNone(sel_l)

            # 8) Off-interval formal export at step 110 CANNOT bypass unapproved 100,
            #    holds on AWAITING_FINAL_AUDIT_step_110 until exact approval, CANNOT inherit
            #    a replacement 100's approval, and CANNOT be overwritten by recovery.
            off_dir = tmp_path / "off_interval_guard"
            off_ckpts = off_dir / exp_name / "checkpoints"
            _, eid_100_off = _make_complete_ckpt(off_dir, exp_name, 100)
            ckpt_110_off, eid_110_off = _make_complete_ckpt(
                off_dir,
                exp_name,
                110,
                parent_formal_step=100,
                parent_formal_export_id=eid_100_off,
            )
            # 8a: Without APPROVED_step_100.json, off-interval 110 MUST be rejected and fall back to 100!
            sel_off1, rej_off1, _ = select_latest_valid_checkpoint(
                off_ckpts,
                save_interval=50,
                max_steps=200,
                out_dir=off_dir,
                require_formal_approval_for_recovery=True,
            )
            self.assertEqual(sel_off1.step, 100)
            self.assertEqual([r.step for r in rej_off1], [110])
            self.assertIn("missing approval file", rej_off1[0].reason)

            # 8b: Approve 100 -> 110 becomes eligible, AND EVEN WITHOUT AWAITING_FINAL_AUDIT_step_110.json
            #     (simulating a crash between .export_complete update and awaiting-marker creation!),
            #     resuming formal_off_interval 110 MUST STILL hold before step 111 and advance into
            #     step 111 ONLY after exact APPROVED_step_110.json matching eid_110_off arrives!
            _write_json(
                off_dir / "APPROVED_step_100.json",
                {
                    "step": 100,
                    "export_id": eid_100_off,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )
            self.assertFalse((off_dir / "AWAITING_FINAL_AUDIT_step_110.json").exists())
            self.assertFalse((off_dir / "AWAITING_APPROVAL_step_110.json").exists())
            runner_off, env_off, _, _ = self._build_runner(
                off_dir,
                max_epochs=111,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_110_off,
            )
            runner_off.init_workers()
            off_errors = []

            def _run_off():
                try:
                    runner_off.run()
                except Exception as exc:
                    off_errors.append(exc)

            t_off = threading.Thread(target=_run_off, daemon=True)
            t_off.start()
            await_110 = off_dir / "AWAITING_APPROVAL_step_110.json"
            deadline = time.time() + 3.0
            while not await_110.is_file() and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(await_110.is_file())
            time.sleep(0.08)
            self.assertTrue(t_off.is_alive(), "formal_off_interval 110 MUST hold even without pre-existing awaiting marker")
            self.assertEqual(env_off.interact_steps, [])

            _write_json(
                off_dir / "APPROVED_step_110.json",
                {
                    "step": 110,
                    "export_id": eid_110_off,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )
            t_off.join(timeout=5.0)
            self.assertFalse(t_off.is_alive())
            self.assertEqual(off_errors, [])
            self.assertEqual(env_off.interact_steps, [110])

            # 8c: Recovery write at step 110 MUST refuse to overwrite pre-existing formal deploy_gr00t!
            runner_clobber, _, _, _ = self._build_runner(
                off_dir,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=off_ckpts / "global_step_100",
            )
            runner_clobber.init_workers()
            with self.assertRaisesRegex(RuntimeError, "Refusing to overwrite existing formal deploy_gr00t"):
                runner_clobber.run()
            runner_clobber._finish_run()
            self.assertEqual(
                json.loads((ckpt_110_off / "actor" / "deploy_gr00t" / ".export_complete").read_text())["export_id"],
                eid_110_off,
            )

            # 8d: Replacing step 100 with eid_100_v2 and approving eid_100_v2 MUST reject old
            #     off-interval 110 (still bound to eid_100_off) EVEN with holds disabled OR max_steps=110!
            _, eid_100_off_v2 = _make_complete_ckpt(off_dir, exp_name, 100)
            self.assertNotEqual(eid_100_off, eid_100_off_v2)
            _write_json(
                off_dir / "APPROVED_step_100.json",
                {
                    "step": 100,
                    "export_id": eid_100_off_v2,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )
            for max_s_case, req_hold_case in ((200, True), (200, False), (110, True), (110, False)):
                insp_old_110 = inspect_checkpoint_dir(
                    ckpt_110_off,
                    save_interval=50,
                    max_steps=max_s_case,
                    out_dir=off_dir,
                    require_formal_approval_for_recovery=req_hold_case,
                )
                self.assertFalse(
                    insp_old_110.valid,
                    f"Stale 110 must be rejected under max_steps={max_s_case}, hold={req_hold_case}",
                )
                self.assertIn("stale parent_formal_export_id", insp_old_110.reason)
            # Restore eid_100_off approval for test 9 below
            _make_complete_ckpt(off_dir, exp_name, 100, export_id=eid_100_off)
            _write_json(
                off_dir / "APPROVED_step_100.json",
                {
                    "step": 100,
                    "export_id": eid_100_off,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )

            # 9) Missing / null / partial guard_state in .recovery_complete MUST be rejected!
            for bad_guard in (None, {}, {"block_updates": 1}):
                bad_rec = _make_recovery_ckpt(
                    off_dir,
                    exp_name,
                    120,
                    parent_formal_step=100,
                    parent_formal_export_id=eid_100_off,
                )
                m = json.loads((bad_rec / "actor" / ".recovery_complete").read_text())
                if bad_guard is None:
                    del m["guard_state"]
                else:
                    m["guard_state"] = bad_guard
                _write_json(bad_rec / "actor" / ".recovery_complete", m)
                insp_bg = inspect_checkpoint_dir(
                    bad_rec,
                    save_interval=50,
                    max_steps=200,
                    out_dir=off_dir,
                    require_formal_approval_for_recovery=True,
                )
                self.assertFalse(
                    insp_bg.valid, f"Bad guard_state {bad_guard!r} must be rejected"
                )
                self.assertIn("guard_state", insp_bg.reason)

            # 10) Cross-tree formal collision: explicit resume from tree_A/global_step_50 (eid_A)
            #     into tree_B that has a different global_step_50 (eid_B) MUST fail loud!
            tree_a = tmp_path / "tree_a"
            tree_b = tmp_path / "tree_b"
            ckpt_50_a, eid_50_a = _make_complete_ckpt(tree_a, exp_name, 50)
            _, eid_50_b = _make_complete_ckpt(tree_b, exp_name, 50)
            self.assertNotEqual(eid_50_a, eid_50_b)
            _write_json(
                tree_b / "APPROVED_step_50.json",
                {
                    "step": 50,
                    "export_id": eid_50_a,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )
            runner_cross, _, _, _ = self._build_runner(
                tree_b,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_50_a,
            )
            with self.assertRaisesRegex(RuntimeError, "Cross-tree formal checkpoint collision"):
                runner_cross.init_workers()
            runner_cross._finish_run()

            # 10b) Cross-tree resume from approved A/50 into empty C (no C/50) MUST refuse to
            #      publish an un-resumable C/60 recovery checkpoint!
            tree_c = tmp_path / "tree_c"
            tree_c.mkdir()
            _write_json(
                tree_c / "APPROVED_step_50.json",
                {
                    "step": 50,
                    "export_id": eid_50_a,
                    "gate_continue_pass": True,
                    "astra_verdict": "GO",
                },
            )
            runner_cross_empty, _, _, _ = self._build_runner(
                tree_c,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_50_a,
            )
            runner_cross_empty.init_workers()
            with self.assertRaisesRegex(RuntimeError, "destination tree missing valid preceding formal checkpoint"):
                runner_cross_empty.run()
            runner_cross_empty._finish_run()
            self.assertFalse(
                (tree_c / exp_name / "checkpoints" / "global_step_60" / "actor" / ".recovery_complete").exists()
            )

            # 10c) Partially copied C/50 (matching deploy_gr00t + export_id + approval, but
            #      MISSING dcp_checkpoint!) MUST ALSO fail loud BEFORE writing C/60 DCP!
            partial_dep = tree_c / exp_name / "checkpoints" / "global_step_50" / "actor" / "deploy_gr00t"
            partial_dep.mkdir(parents=True, exist_ok=True)
            (partial_dep / "config.json").write_text('{"architectures": ["Gr00tN1d7"]}\n')
            (partial_dep / "model.safetensors.index.json").write_text('{"weight_map": {}}\n')
            (partial_dep / ".export_complete").write_text(
                json.dumps({"export_id": eid_50_a, "step": 50}) + "\n"
            )
            runner_cross_partial, _, actor_cross_partial, _ = self._build_runner(
                tree_c,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_50_a,
            )
            runner_cross_partial.init_workers()
            with self.assertRaisesRegex(RuntimeError, "missing dcp_checkpoint"):
                runner_cross_partial.run()
            runner_cross_partial._finish_run()
            self.assertEqual(actor_cross_partial.saved_checkpoints, [])
            self.assertFalse(
                (tree_c / exp_name / "checkpoints" / "global_step_60" / "actor" / ".recovery_complete").exists()
            )

            # 11) Off-interval final step (smoke max_epochs=5, save_interval=50) writes
            #     formal global_step_5 + AWAITING_FINAL_AUDIT_step_5.json and exits without hold.
            smoke_dir = tmp_path / "smoke_off_interval"
            smoke_dir.mkdir()
            runner_smoke, _, actor_smoke, _ = self._build_runner(
                smoke_dir,
                max_epochs=5,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=None,
            )
            runner_smoke.init_workers()
            runner_smoke.run()
            self.assertEqual(runner_smoke.global_step, 5)
            self.assertEqual(
                [(s, ed, sf) for _, s, ed, sf in actor_smoke.saved_checkpoints],
                [(5, True, None)],
            )
            self.assertTrue((smoke_dir / "AWAITING_FINAL_AUDIT_step_5.json").is_file())
            self.assertFalse((smoke_dir / "AWAITING_APPROVAL_step_5.json").exists())

    def test_real_dcp_save_load_roundtrip_restores_model_adamw_and_scheduler(self):
        from torch.distributed.checkpoint.state_dict import StateDictOptions
        from rlinf.hybrid_engines.fsdp.strategy.checkpoint import Checkpoint
        from rlinf.hybrid_engines.fsdp.utils import FSDPVersion

        def _make_stack(seed: int):
            torch.manual_seed(seed)
            model = torch.nn.Sequential(
                torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4)
            )
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)
            return model, opt, sched

        with tempfile.TemporaryDirectory() as td:
            dcp_dir = Path(td) / "actor" / "dcp_checkpoint"
            model_a, opt_a, sched_a = _make_stack(seed=1234)
            torch.manual_seed(99)
            inputs = [torch.randn(4, 8) for _ in range(8)]
            targets = [torch.randn(4, 4) for _ in range(8)]

            for i in range(7):
                opt_a.zero_grad()
                loss = torch.nn.functional.mse_loss(model_a(inputs[i]), targets[i])
                loss.backward()
                opt_a.step()
                sched_a.step()

            opts = StateDictOptions(full_state_dict=False, cpu_offload=True)
            ckpt_save = Checkpoint(
                model_a, opt_a, sched_a, opts, fsdp_version=FSDPVersion.FSDP
            )
            dcp.save({"fsdp_checkpoint": ckpt_save}, checkpoint_id=str(dcp_dir))

            ok, reason = validate_dcp_checkpoint(dcp_dir)
            self.assertTrue(ok, f"Real DCP validation failed unexpectedly: {reason}")

            # Restore into a freshly initialized model/optimizer/scheduler stack.
            model_b, opt_b, sched_b = _make_stack(seed=5678)
            ckpt_load = Checkpoint(
                model_b, opt_b, sched_b, opts, fsdp_version=FSDPVersion.FSDP
            )
            dcp.load({"fsdp_checkpoint": ckpt_load}, checkpoint_id=str(dcp_dir))

            for (na, pa), (nb, pb) in zip(
                model_a.named_parameters(), model_b.named_parameters()
            ):
                self.assertEqual(na, nb)
                self.assertTrue(torch.equal(pa, pb), f"Param mismatch for {na}")

            self.assertEqual(sched_a.last_epoch, sched_b.last_epoch)
            self.assertEqual(sched_a.get_last_lr(), sched_b.get_last_lr())
            for pa, pb in zip(model_a.parameters(), model_b.parameters()):
                sa, sb = opt_a.state[pa], opt_b.state[pb]
                self.assertEqual(set(sa.keys()), set(sb.keys()))
                for k in ("step", "exp_avg", "exp_avg_sq"):
                    self.assertTrue(
                        torch.equal(sa[k], sb[k]), f"AdamW state mismatch on {k}"
                    )

            # One additional step on both stacks must stay bit-for-bit identical.
            for m, o, s in ((model_a, opt_a, sched_a), (model_b, opt_b, sched_b)):
                o.zero_grad()
                torch.nn.functional.mse_loss(m(inputs[7]), targets[7]).backward()
                o.step()
                s.step()
            for pa, pb in zip(model_a.parameters(), model_b.parameters()):
                self.assertTrue(torch.equal(pa, pb))

            # Truncating the referenced shard (even to 1 byte, or by 1 byte short of
            # metadata max extent) MUST fail validate_dcp_checkpoint!
            shards = list(dcp_dir.glob("*.distcp"))
            self.assertTrue(shards)
            orig_bytes = shards[0].read_bytes()
            shards[0].write_bytes(orig_bytes[:-1])
            ok_short, reason_short = validate_dcp_checkpoint(dcp_dir)
            self.assertFalse(ok_short)
            self.assertIn("truncated DCP shard", reason_short)

            shards[0].write_bytes(b"X")
            ok_one, reason_one = validate_dcp_checkpoint(dcp_dir)
            self.assertFalse(ok_one)
            self.assertIn("truncated DCP shard", reason_one)

            shards[0].write_bytes(b"")
            ok_empty, reason_empty = validate_dcp_checkpoint(dcp_dir)
            self.assertFalse(ok_empty)
            self.assertIn("empty DCP shard", reason_empty)

    def test_fsdp_recovery_save_disables_both_full_weights_and_deploy_export(self):
        from rlinf.config import SupportedModel
        from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
        from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

        recorded_strategy_calls = []

        class _FakeStrategy:
            def save_checkpoint(
                self, model, optimizer, lr_scheduler, save_path, save_full_model_weights=True
            ):
                recorded_strategy_calls.append((save_path, save_full_model_weights))

        mgr = FSDPModelManager.__new__(FSDPModelManager)
        mgr._cfg = OmegaConf.create({"fsdp_config": {"save_full_model_weights": True}})
        mgr.is_weight_offloaded = False
        mgr.is_optimizer_offloaded = False
        mgr.model = object()
        mgr.optimizer = object()
        mgr.lr_scheduler = object()
        mgr._strategy = _FakeStrategy()

        FSDPModelManager.save_checkpoint(mgr, "/tmp/formal", step=50)
        FSDPModelManager.save_checkpoint(
            mgr, "/tmp/recovery", step=60, save_full_model_weights=False
        )
        self.assertEqual(
            recorded_strategy_calls,
            [("/tmp/formal", True), ("/tmp/recovery", False)],
        )

        # EmbodiedFSDPActor.save_checkpoint(..., export_deploy=False, save_full_model_weights=False)
        # must skip _export_gr00t_deploy_checkpoint and forward save_full_model_weights=False.
        actor = EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
        actor.cfg = OmegaConf.create(
            {"actor": {"model": {"model_type": SupportedModel.GR00T_N1D7.value}}}
        )
        actor._cfg = OmegaConf.create({"fsdp_config": {"save_full_model_weights": True}})
        actor.is_weight_offloaded = False
        actor.is_optimizer_offloaded = False
        actor.model = object()
        actor.optimizer = object()
        actor.lr_scheduler = object()
        actor._strategy = _FakeStrategy()
        deploy_calls = []
        actor._export_gr00t_deploy_checkpoint = lambda d: deploy_calls.append(str(d))

        recorded_strategy_calls.clear()
        actor.save_checkpoint(
            "/tmp/global_step_60/actor",
            60,
            export_deploy=False,
            save_full_model_weights=False,
        )
        self.assertEqual(recorded_strategy_calls, [("/tmp/global_step_60/actor", False)])
        self.assertEqual(deploy_calls, [])

        actor.save_checkpoint("/tmp/global_step_50/actor", 50)
        self.assertEqual(
            recorded_strategy_calls[-1], ("/tmp/global_step_50/actor", True)
        )
        self.assertEqual(deploy_calls, ["/tmp/global_step_50/actor/deploy_gr00t"])


if __name__ == "__main__":
    unittest.main()
