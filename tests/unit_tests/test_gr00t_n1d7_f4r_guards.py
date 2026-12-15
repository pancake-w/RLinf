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
        publish_export_sentinel: bool = True,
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
            (deploy_dir / "model-00001-of-00001.safetensors").write_bytes(
                f"STUB_SHARD_STEP_{int(step)}".encode()
            )
            (deploy_dir / "model.safetensors.index.json").write_text(
                '{"weight_map": {"w": "model-00001-of-00001.safetensors"}}\n'
            )
            marker_name = ".export_complete" if publish_export_sentinel else ".export_staged"
            (deploy_dir / marker_name).write_text(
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
        async_eval_notify_on_save: bool = False,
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
                    "async_eval_notify_on_save": async_eval_notify_on_save,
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

    def test_sft_resume_skips_consumed_windows_and_dropped_tail(self):
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.sft_dataloader import (
            _WindowSampler,
        )

        sampler = _WindowSampler(range(11), num_replicas=1, rank=0, seed=42)
        loader = torch.utils.data.DataLoader(
            sampler.dataset, batch_size=4, sampler=sampler, drop_last=True
        )
        sampler.set_epoch(1)
        expected = list(loader)
        sampler.seek(12, batch_size=4)
        torch.testing.assert_close(list(loader), expected[1:])
        sampler.set_epoch(2)
        self.assertEqual(len(list(loader)), 2)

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
        actor._export_gr00t_deploy_checkpoint = (
            lambda d, sentinel_filename=".export_complete": deploy_calls.append(
                (str(d), sentinel_filename)
            )
        )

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
        self.assertEqual(
            deploy_calls,
            [("/tmp/global_step_50/actor/deploy_gr00t", ".export_complete")],
        )

        actor.save_checkpoint(
            "/tmp/global_step_100/actor", 100, publish_export_sentinel=False
        )
        self.assertEqual(
            deploy_calls[-1],
            ("/tmp/global_step_100/actor/deploy_gr00t", ".export_staged"),
        )

    def test_first_epoch_logprob_verification_matches_recompute_and_fails_before_step(self):
        from contextlib import nullcontext

        from omegaconf import OmegaConf

        from rlinf.workers.actor.embodied_fsdp_actor_worker import (
            EmbodiedFSDPActor,
        )

        # Build a tiny fake actor exercising BOTH recompute_prev_logprobs and
        # _accumulate_first_epoch_logprob_gap + _finalize_first_epoch_logprob_check
        # side-by-side on identical tensors including terminal padding & NaNs in masked-out slots.
        B, C, D = 8, 4, 7
        torch.manual_seed(123)
        actor_lp_full = torch.randn(B, C, D, dtype=torch.float32)
        rollout_lp_full = actor_lp_full.clone()
        loss_mask_full = torch.ones(B, C, dtype=torch.bool)
        loss_mask_full[0, 2:] = False
        loss_mask_full[5, 1:] = False
        # Inject large finite garbage into masked-OUT slots — must be ignored identically by both paths!
        rollout_lp_full[0, 2:, :] = -1234.5
        rollout_lp_full[5, 1:, :] = 999.0

        def _make_actor(max_gap, *, recompute=False, verify_e0=True, is_fix=False, gbs=8):
            a = EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
            a.cfg = OmegaConf.create(
                {
                    "algorithm": {
                        "loss_type": "actor_critic",
                        "logprob_type": "chunk_level",
                        "recompute_logprobs": recompute,
                        "verify_logprob_in_first_epoch": verify_e0,
                        "max_recompute_logprob_gap": max_gap,
                        "importance_sampling_fix": is_fix,
                        "update_epoch": 2,
                    },
                    "actor": {
                        "seed": 42,
                        "micro_batch_size": 4,
                        "global_batch_size": gbs,
                        "model": {
                            "model_type": "gr00t_n1d7",
                            "num_action_chunks": C,
                            "action_dim": D,
                        },
                    },
                }
            )
            a.device = torch.device("cpu")
            a._world_size = 1
            a._rank = 0
            a.amp_context = nullcontext()
            a.zero_grad_calls = 0
            a._timer_metrics = {}
            a._accelerator_type = None

            class _Opt:
                def zero_grad(self_opt):
                    a.zero_grad_calls += 1

            a.optimizer = _Opt()
            return a

        # 1) Exact match (0.0 gap) with masked-out NaNs: recompute vs first-epoch agree identically.
        a_ref = _make_actor(0.0, recompute=True, verify_e0=False)
        cursor = {"i": 0}

        def _fake_model(forward_inputs=None, **_kw):
            i0 = cursor["i"]
            i1 = i0 + 4
            cursor["i"] = i1
            return {"logprobs": actor_lp_full[i0:i1]}

        a_ref.model = _fake_model
        a_ref.rollout_batch = {
            "prev_logprobs": rollout_lp_full.clone(),
            "loss_mask": loss_mask_full.clone(),
            "forward_inputs": {"x": torch.zeros(B, 1)},
        }
        recompute_fn = getattr(
            EmbodiedFSDPActor.recompute_prev_logprobs,
            "__wrapped__",
            EmbodiedFSDPActor.recompute_prev_logprobs,
        )
        # Unwrap nested Worker.timer / sync_func decorators if present
        while hasattr(recompute_fn, "__wrapped__"):
            recompute_fn = recompute_fn.__wrapped__
        import rlinf.workers.actor.embodied_fsdp_actor_worker as actor_mod

        with patch.object(actor_mod, "clear_memory", lambda: None):
            ref_metrics = recompute_fn(a_ref, batch_size_per_rank=B)
        self.assertEqual(ref_metrics["actor/rollout_train_logprob_gap"], 0.0)
        self.assertEqual(ref_metrics["actor/rollout_train_joint_logprob_gap_max"], 0.0)

        a_e0 = _make_actor(0.0, recompute=False, verify_e0=True)
        acc = {"abs_sum": None, "count": None, "joint_max": None, "elem_max": None, "nonfinite": None}
        for s in (0, 4):
            a_e0._accumulate_first_epoch_logprob_gap(
                acc, actor_lp_full[s : s + 4], rollout_lp_full[s : s + 4], loss_mask_full[s : s + 4]
            )
        e0_metrics: dict[str, list[float]] = {}
        a_e0._finalize_first_epoch_logprob_check(acc, e0_metrics)
        self.assertEqual(e0_metrics["actor/rollout_train_logprob_gap"], [0.0])
        self.assertEqual(e0_metrics["actor/rollout_train_joint_logprob_gap_max"], [0.0])
        self.assertEqual(a_e0.zero_grad_calls, 0)

        # 2) Non-zero injected mismatch on masked-IN slot: exact agreement with recompute AND
        #    fails closed with optimizer.zero_grad() BEFORE optimizer_step when > max_gap!
        rollout_lp_bad = rollout_lp_full.clone()
        rollout_lp_bad[3, 1, 2] += 1.5e-3
        a_ref2 = _make_actor(1.0, recompute=True, verify_e0=False)
        cursor["i"] = 0
        a_ref2.model = _fake_model
        a_ref2.rollout_batch = {
            "prev_logprobs": rollout_lp_bad.clone(),
            "loss_mask": loss_mask_full.clone(),
            "forward_inputs": {"x": torch.zeros(B, 1)},
        }
        with patch.object(actor_mod, "clear_memory", lambda: None):
            ref_m2 = recompute_fn(a_ref2, batch_size_per_rank=B)

        a_e0_ok = _make_actor(1.0, recompute=False, verify_e0=True)
        acc2 = {"abs_sum": None, "count": None, "joint_max": None, "elem_max": None, "nonfinite": None}
        for s in (0, 4):
            a_e0_ok._accumulate_first_epoch_logprob_gap(
                acc2, actor_lp_full[s : s + 4], rollout_lp_bad[s : s + 4], loss_mask_full[s : s + 4]
            )
        e0_m2: dict[str, list[float]] = {}
        a_e0_ok._finalize_first_epoch_logprob_check(acc2, e0_m2)
        self.assertAlmostEqual(
            e0_m2["actor/rollout_train_logprob_gap"][0],
            ref_m2["actor/rollout_train_logprob_gap"],
            places=6,
        )
        self.assertAlmostEqual(
            e0_m2["actor/rollout_train_joint_logprob_gap_max"][0],
            ref_m2["actor/rollout_train_joint_logprob_gap_max"],
            places=6,
        )

        # Now enforce max_gap=0.0 -> must raise ValueError and zero_grad!
        a_e0_fail = _make_actor(0.0, recompute=False, verify_e0=True)
        acc3 = {"abs_sum": None, "count": None, "joint_max": None, "elem_max": None, "nonfinite": None}
        for s in (0, 4):
            a_e0_fail._accumulate_first_epoch_logprob_gap(
                acc3, actor_lp_full[s : s + 4], rollout_lp_bad[s : s + 4], loss_mask_full[s : s + 4]
            )
        with self.assertRaisesRegex(ValueError, "max_recompute_logprob_gap"):
            a_e0_fail._finalize_first_epoch_logprob_check(acc3, {})
        self.assertEqual(a_e0_fail.zero_grad_calls, 1)

        # 3) Cancelling active errors (+1 and -1 -> joint_gap == 0.0, elem_gap == 1.0)
        #    MUST fail closed inside full run_training() BEFORE optimizer_step()!
        from rlinf.workers.actor.fsdp_actor_worker_pipeline import (
            PipelineEmbodiedFSDPActor,
        )

        rollout_lp_cancel = rollout_lp_full.clone()
        rollout_lp_cancel[1, 0, 0] += 1.0
        rollout_lp_cancel[1, 0, 1] -= 1.0
        a_cancel = _make_actor(0.0, recompute=False, verify_e0=True)
        a_cancel.is_weight_offloaded = False
        a_cancel.is_optimizer_offloaded = False
        a_cancel.enable_sft_co_train = False
        a_cancel.gradient_accumulation = 2
        a_cancel.critic_warmup_steps = 0
        a_cancel.optimizer_steps = 0
        a_cancel.loss_agg_func = lambda x, mask=None: x.mean()
        a_cancel.before_micro_batch = lambda _m, is_last_micro_batch=False: nullcontext()
        a_cancel.torch_platform = SimpleNamespace(empty_cache=lambda: None)

        class _NoopScaler:
            def scale(self, x):
                return x

        a_cancel.grad_scaler = _NoopScaler()
        opt_step_calls = {"n": 0}
        a_cancel.optimizer_step = lambda: (opt_step_calls.__setitem__("n", opt_step_calls["n"] + 1) or (0.0, [1e-7]))
        a_cancel.lr_scheduler = SimpleNamespace(step=lambda: None)
        a_cancel.cfg.algorithm.shuffle_rollout_batch = False
        a_cancel.cfg.algorithm.reward_type = "chunk_level"
        a_cancel.cfg.algorithm.adv_type = "gae"
        a_cancel.cfg.algorithm.entropy_bonus = 0.0
        a_cancel.cfg.algorithm.clip_ratio_low = 0.1
        a_cancel.cfg.algorithm.clip_ratio_high = 0.2
        a_cancel.cfg.env = OmegaConf.create({"train": {"max_episode_steps": 1200}})
        a_cancel.cfg.runner = OmegaConf.create({"task_type": "embodied"})

        exec_mask_full = torch.ones(B, C, D, dtype=torch.bool)
        exec_mask_full[0, 2:, :] = False
        exec_mask_full[5, 1:, :] = False

        class _CancelModel:
            def train(self):
                pass

            def __call__(self, forward_inputs=None, prev_logprobs=None, **_kw):
                idx = forward_inputs["idx"].reshape(-1).long()
                lp = actor_lp_full[idx].clone().requires_grad_(True)
                em = exec_mask_full[idx]
                return {
                    "logprobs": lp,
                    "prev_logprobs": prev_logprobs,
                    "values": torch.zeros(idx.shape[0], C, requires_grad=True),
                    "logprob_mask": em,
                }

        def _make_rollout_batch(prev_lp_flat: torch.Tensor) -> dict:
            # run_training() passes rollout_batch through process_nested_dict_for_train,
            # which expects (T=2, B_env=4, ...) and trims prev_values[:-1] from T+1=3 -> T=2.
            return {
                "prev_logprobs": prev_lp_flat.clone().reshape(2, 4, C, D),
                "advantages": torch.ones(2, 4, C),
                "returns": torch.zeros(2, 4, C),
                "prev_values": torch.zeros(3, 4, C),
                "loss_mask": loss_mask_full.clone().reshape(2, 4, C),
                "forward_inputs": {"idx": torch.arange(B, dtype=torch.long).reshape(2, 4)},
            }

        a_cancel.model = _CancelModel()
        a_cancel.rollout_batch = _make_rollout_batch(rollout_lp_cancel)
        run_train_fn = EmbodiedFSDPActor.run_training
        while hasattr(run_train_fn, "__wrapped__"):
            run_train_fn = run_train_fn.__wrapped__
        with (
            patch.object(actor_mod, "clear_memory", lambda: None),
            patch.object(torch.distributed, "get_world_size", lambda: 1),
            patch.object(
                actor_mod.Worker,
                "torch_platform",
                SimpleNamespace(current_device=lambda: torch.device("cpu")),
            ),
            patch.object(
                actor_mod,
                "policy_loss",
                lambda **kw: (kw["logprobs"].sum() * 0.0, {"actor/policy_loss": 0.0}),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "elem_gap=1.0"):
                run_train_fn(a_cancel)
        self.assertEqual(opt_step_calls["n"], 0, "optimizer_step MUST NOT run on cancelling mismatch!")
        self.assertGreaterEqual(a_cancel.zero_grad_calls, 2)

        # Clean run_training() with matching logprobs + logprob_mask + REAL HuggingFace
        # BatchFeature whose action batch size (3) != sft_micro_batch_size (16) and whose
        # first key pixel_values has packed patch length (999) MUST report 2*2*3 = 12.0!
        from transformers.feature_extraction_utils import BatchFeature

        opt_step_calls["n"] = 0
        a_cancel.rollout_batch = _make_rollout_batch(actor_lp_full)
        a_cancel.enable_sft_co_train = True
        a_cancel.sft_loss_weight = 0.1
        a_cancel.cfg.actor.sft_micro_batch_size = 16
        a_cancel.sft_iterator = iter(
            [
                BatchFeature(
                    data={
                        "inputs": {
                            "pixel_values": torch.zeros(999, 14),
                            "action": torch.zeros(3, 16, 7),
                            "state": torch.zeros(3, 7),
                        }
                    }
                )
                for _ in range(16)
            ]
        )
        orig_call = a_cancel.model.__call__

        class _CleanSftModel:
            def train(self):
                pass

            def __call__(self, forward_type=None, data=None, **kw):
                if data is not None:
                    return torch.tensor(0.05, requires_grad=True)
                return orig_call(**kw)

        a_cancel.model = _CleanSftModel()
        with (
            patch.object(actor_mod, "clear_memory", lambda: None),
            patch.object(torch.distributed, "get_world_size", lambda: 1),
            patch.object(
                actor_mod.Worker,
                "torch_platform",
                SimpleNamespace(current_device=lambda: torch.device("cpu")),
            ),
            patch.object(actor_mod, "all_reduce_dict", lambda d, **_kw: d),
            patch.object(
                actor_mod,
                "policy_loss",
                lambda **kw: (kw["logprobs"].sum() * 0.0, {"actor/policy_loss": 0.0}),
            ),
        ):
            ok_out = run_train_fn(a_cancel)
        self.assertEqual(opt_step_calls["n"], 2)
        self.assertEqual(ok_out["actor/rollout_train_logprob_gap"], 0.0)
        self.assertEqual(ok_out["actor/rollout_train_joint_logprob_gap_max"], 0.0)
        self.assertEqual(ok_out["actor/rollout_train_elem_logprob_gap_max"], 0.0)
        self.assertEqual(ok_out["actor/ppo_chunks"], float(B))
        self.assertEqual(ok_out["actor/opt_steps_in_update"], 2.0)
        # 2 epochs * 2 micro-batches * 3 actual BatchFeature action rows = 12 consumed D0 windows
        self.assertEqual(ok_out["actor/sft_consumed_windows"], 12.0)

        # Zero verified active entries MUST fail closed!
        a_zero_entries = _make_actor(0.0, recompute=False, verify_e0=True)
        acc_zero = {"abs_sum": None, "count": None, "joint_max": None, "elem_max": None, "nonfinite": None}
        a_zero_entries._accumulate_first_epoch_logprob_gap(
            acc_zero,
            actor_lp_full[:4],
            actor_lp_full[:4],
            torch.zeros(4, C, dtype=torch.bool),
        )
        with self.assertRaisesRegex(ValueError, "verified_entries=0"):
            a_zero_entries._finalize_first_epoch_logprob_check(acc_zero, {})
        self.assertEqual(a_zero_entries.zero_grad_calls, 1)

        # logprob_mask (executed-token mask) excludes zeroed unexecuted slots from mean denominator!
        a_exec_denom = _make_actor(10.0, recompute=False, verify_e0=True)
        acc_ed = {"abs_sum": None, "count": None, "joint_max": None, "elem_max": None, "nonfinite": None}
        lp_a = torch.zeros(2, 4, 2)
        lp_b = torch.zeros(2, 4, 2)
        lp_b[:, :2, :] = 1.0  # diff=1.0 on executed half (2*2*2=8 entries), 0.0 on unexecuted half
        em_half = torch.zeros(2, 4, 2, dtype=torch.bool)
        em_half[:, :2, :] = True
        a_exec_denom._accumulate_first_epoch_logprob_gap(
            acc_ed, lp_a, lp_b, torch.ones(2, 4, dtype=torch.bool), logprob_mask=em_half
        )
        m_ed: dict[str, list[float]] = {}
        a_exec_denom._finalize_first_epoch_logprob_check(acc_ed, m_ed)
        self.assertAlmostEqual(m_ed["actor/rollout_train_logprob_gap"][0], 1.0, places=6)

        # 4) NaN on a masked-IN slot must fail closed even when max_gap is generous!
        rollout_lp_nan = rollout_lp_full.clone()
        rollout_lp_nan[2, 0, 0] = float("nan")
        a_e0_nan = _make_actor(10.0, recompute=False, verify_e0=True)
        acc_nan = {"abs_sum": None, "count": None, "joint_max": None, "elem_max": None, "nonfinite": None}
        for s in (0, 4):
            a_e0_nan._accumulate_first_epoch_logprob_gap(
                acc_nan, actor_lp_full[s : s + 4], rollout_lp_nan[s : s + 4], loss_mask_full[s : s + 4]
            )
        with self.assertRaisesRegex(ValueError, "nonfinite=True"):
            a_e0_nan._finalize_first_epoch_logprob_check(acc_nan, {})
        self.assertEqual(a_e0_nan.zero_grad_calls, 1)

        # 5) Reject incompatible importance_sampling_fix=True, rollout_size != batch_size_per_rank,
        #    and pipeline actor worker (which bypasses the first-epoch accumulator).
        for bad_actor in (
            _make_actor(0.0, recompute=False, verify_e0=True, is_fix=True, gbs=8),
            _make_actor(0.0, recompute=False, verify_e0=True, is_fix=False, gbs=4),
        ):
            bad_actor.is_weight_offloaded = False
            bad_actor.is_optimizer_offloaded = False
            bad_actor.model = SimpleNamespace(train=lambda: None)
            bad_actor.rollout_batch = {
                "prev_logprobs": rollout_lp_full.clone(),
                "loss_mask": loss_mask_full.clone(),
            }
            bad_actor.cfg.algorithm.shuffle_rollout_batch = False
            with self.assertRaises(ValueError):
                run_train_fn(bad_actor)

        pipe_actor = PipelineEmbodiedFSDPActor.__new__(PipelineEmbodiedFSDPActor)
        pipe_actor.cfg = OmegaConf.create(
            {"algorithm": {"recompute_logprobs": False, "verify_logprob_in_first_epoch": True}}
        )
        pipe_run_fn = PipelineEmbodiedFSDPActor.run_training
        while hasattr(pipe_run_fn, "__wrapped__"):
            pipe_run_fn = pipe_run_fn.__wrapped__
        with self.assertRaisesRegex(ValueError, "pipeline actor"):
            pipe_run_fn(pipe_actor, None)

    def test_async_eval_hold_off_markers_recovery_and_late_abort(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            exp_name = "test_exp"
            ckpts_root = tmp_path / exp_name / "checkpoints"

            # Seed step 50 (approved) and run under hold_after_save=False through 110:
            # - Step 100 writes ASYNC_EVAL_READY_step_100.json (NO blocking hold!)
            # - Step 110 saves recovery while step 100 approval is still pending
            # - Auto-selector with require_formal_approval_for_recovery=False selects 110
            ckpt_50, eid_50 = _make_complete_ckpt(tmp_path, exp_name, 50)
            _write_json(
                tmp_path / "APPROVED_step_50.json",
                {"step": 50, "export_id": eid_50, "gate_continue_pass": True, "astra_verdict": "GO"},
            )
            runner, env, actor, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_50,
                hold_after_save=False,
                async_eval_notify_on_save=True,
                env_fail_on_step=112,
            )
            runner.init_workers()
            with self.assertRaisesRegex(TimeoutError, "SAPIEN_SUBPROC_TIMEOUT"):
                runner.run()
            runner._finish_run()
            self.assertEqual(runner.global_step, 112)
            self.assertTrue((tmp_path / "ASYNC_EVAL_READY_step_100.json").is_file())
            self.assertFalse((tmp_path / "AWAITING_APPROVAL_step_100.json").exists())
            ready_100 = json.loads((tmp_path / "ASYNC_EVAL_READY_step_100.json").read_text())
            self.assertEqual(ready_100["global_step"], 100)
            self.assertEqual(ready_100["experiment_name"], exp_name)
            self.assertIs(ready_100["async_non_blocking"], True)
            eid_100 = ready_100["export_id"]

            # Prior-run evidence MUST recognize a dir containing ONLY ASYNC_EVAL_READY_step_*.json!
            from rlinf.utils.checkpoint import find_prior_run_evidence

            with tempfile.TemporaryDirectory() as td_only_ready:
                only_dir = Path(td_only_ready)
                _write_json(only_dir / "ASYNC_EVAL_READY_step_100.json", ready_100)
                ev = find_prior_run_evidence(only_dir / "missing_ckpts", out_dir=only_dir)
                self.assertTrue(any("ASYNC_EVAL_READY_step_*.json" in item for item in ev), f"Missing ready evidence: {ev}")

            # Crash-after-.export_complete before marker publication: resuming formal 100 MUST reconcile missing marker!
            (tmp_path / "ASYNC_EVAL_READY_step_100.json").unlink()
            runner_rec100, _, _, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpts_root / "global_step_100",
                hold_after_save=False,
                async_eval_notify_on_save=True,
                env_fail_on_step=100,
            )
            runner_rec100.init_workers()
            with self.assertRaisesRegex(TimeoutError, "SAPIEN_SUBPROC_TIMEOUT"):
                runner_rec100.run()
            self.assertTrue((tmp_path / "ASYNC_EVAL_READY_step_100.json").is_file())
            self.assertEqual(
                json.loads((tmp_path / "ASYNC_EVAL_READY_step_100.json").read_text())["export_id"],
                eid_100,
            )

            # Pending approval: hold-off selector picks 110 cleanly; hold-on selector falls back to 100.
            sel_off, _, _ = select_latest_valid_checkpoint(
                ckpts_root, save_interval=50, max_steps=200, out_dir=tmp_path,
                require_formal_approval_for_recovery=False,
            )
            self.assertIsNotNone(sel_off)
            self.assertEqual(sel_off.step, 110)
            self.assertEqual(sel_off.kind, "recovery")

            sel_on, _, _ = select_latest_valid_checkpoint(
                ckpts_root, save_interval=50, max_steps=200, out_dir=tmp_path,
                require_formal_approval_for_recovery=True,
            )
            self.assertIsNotNone(sel_on)
            self.assertEqual(sel_on.step, 100)

            # Replacing step 100 with a new export_id MUST invalidate stale child 110 even with hold-off.
            _write_json(
                ckpts_root / "global_step_100" / "actor" / "deploy_gr00t" / ".export_complete",
                {"step": 100, "export_id": "replaced-eid-100"},
            )
            sel_stale, rej_stale, _ = select_latest_valid_checkpoint(
                ckpts_root, save_interval=50, max_steps=200, out_dir=tmp_path,
                require_formal_approval_for_recovery=False,
            )
            self.assertEqual(sel_stale.step, 100)
            self.assertTrue(any(r.step == 110 and "stale parent_formal_export_id" in r.reason for r in rej_stale))

            # An ABORT marker for superseded export A (eid_100) MUST NOT halt replacement export B (replaced-eid-100)!
            _write_json(
                tmp_path / "ABORT_step_100.json",
                {"step": 100, "export_id": eid_100, "experiment_name": exp_name, "reason": "stale_verdict_for_A"},
            )
            runner_repl, env_repl, _, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpts_root / "global_step_100",
                hold_after_save=False,
                async_eval_notify_on_save=True,
                env_fail_on_step=101,
            )
            runner_repl.init_workers()
            with self.assertRaisesRegex(TimeoutError, "SAPIEN_SUBPROC_TIMEOUT"):
                runner_repl.run()
            self.assertEqual(env_repl.interact_steps, [100], "Superseded ABORT for export A must NOT stop replacement B")
            # Restore original eid_100
            _write_json(
                ckpts_root / "global_step_100" / "actor" / "deploy_gr00t" / ".export_complete",
                {"step": 100, "export_id": eid_100},
            )

            # ABORT for a different experiment_name in a shared log dir MUST NOT halt test_exp!
            _write_json(
                tmp_path / "ABORT_step_100.json",
                {"step": 100, "export_id": eid_100, "experiment_name": "other_exp", "reason": "other_run"},
            )
            sel_other, _, _ = select_latest_valid_checkpoint(
                ckpts_root, save_interval=50, max_steps=200, out_dir=tmp_path,
                require_formal_approval_for_recovery=False,
            )
            self.assertEqual(sel_other.step, 110)

            # Matching late ABORT_step_100.json for active eid_100:
            # 1) Selector rejects 110 even with hold-off
            # 2) Resuming 100 runs zero rollouts
            # 3) Explicit cross-tree resume from aborted source into a CLEAN destination ALSO halts!
            _write_json(
                tmp_path / "ABORT_step_100.json",
                {"step": 100, "export_id": eid_100, "experiment_name": exp_name, "reason": "late_async_n200_below_floor"},
            )
            sel_aborted, rej_aborted, _ = select_latest_valid_checkpoint(
                ckpts_root, save_interval=50, max_steps=200, out_dir=tmp_path,
                require_formal_approval_for_recovery=False,
            )
            self.assertEqual(sel_aborted.step, 100)
            self.assertTrue(any(r.step == 110 and "abort marker" in r.reason for r in rej_aborted))

            runner_abort, env_abort, _, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpts_root / "global_step_100",
                hold_after_save=False,
                async_eval_notify_on_save=True,
            )
            runner_abort.init_workers()
            runner_abort.run()
            self.assertEqual(env_abort.interact_steps, [], "Late ABORT_step_100 must prevent any resumed steps")

            with tempfile.TemporaryDirectory() as td_clean_dest:
                dest_dir = Path(td_clean_dest)
                runner_xtree, env_xtree, _, _ = self._build_runner(
                    dest_dir,
                    max_epochs=200,
                    save_interval=50,
                    recovery_save_interval=10,
                    resume_dir=ckpts_root / "global_step_100",
                    hold_after_save=False,
                    async_eval_notify_on_save=True,
                )
                runner_xtree.init_workers()
                runner_xtree.run()
                self.assertEqual(env_xtree.interact_steps, [], "Cross-tree resume from aborted source must halt")
            (tmp_path / "ABORT_step_100.json").unlink()

            # Late ABORT arriving mid-update on step 120 MUST halt BEFORE saving/pruning step 120!
            def _inject_abort_on_119(step_idx: int):
                if step_idx == 119:
                    _write_json(
                        tmp_path / "ABORT_step_100.json",
                        {"step": 100, "export_id": eid_100, "experiment_name": exp_name, "reason": "late_mid_update"},
                    )
                return {}

            runner_mid_abort, _, actor_mid_abort, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpts_root / "global_step_110",
                hold_after_save=False,
                async_eval_notify_on_save=True,
                actor_metrics_fn=_inject_abort_on_119,
            )
            runner_mid_abort.init_workers()
            runner_mid_abort.run()
            self.assertEqual(runner_mid_abort.global_step, 120)
            self.assertEqual(actor_mid_abort.saved_checkpoints, [], "Late mid-update ABORT must halt BEFORE saving step 120")
            self.assertTrue((ckpts_root / "global_step_110").is_dir(), "Step 110 must NOT be pruned when late ABORT halts step 120")
            (tmp_path / "ABORT_step_100.json").unlink()

            # Ordinary RLinf run (hold=False, async_notify=False) ignores F4R ABORT markers completely!
            _write_json(
                tmp_path / "ABORT_step_100.json",
                {"step": 100, "export_id": eid_100, "experiment_name": exp_name, "reason": "ignored_when_protocol_off"},
            )
            runner_plain, env_plain, _, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpts_root / "global_step_100",
                hold_after_save=False,
                async_eval_notify_on_save=False,
                env_fail_on_step=101,
            )
            runner_plain.init_workers()
            with self.assertRaisesRegex(TimeoutError, "SAPIEN_SUBPROC_TIMEOUT"):
                runner_plain.run()
            self.assertEqual(env_plain.interact_steps, [100])
            (tmp_path / "ABORT_step_100.json").unlink()

            # Step 200 under hold_after_save=False + async_notify=True writes AWAITING_FINAL_AUDIT_step_200.json,
            # AND resuming step 200 after a missing marker reconciles AWAITING_FINAL_AUDIT_step_200.json!
            ckpt_150, eid_150 = _make_complete_ckpt(tmp_path, exp_name, 150)
            ckpt_190 = _make_recovery_ckpt(tmp_path, exp_name, 190, parent_formal_step=150, parent_formal_export_id=eid_150)
            runner_200, _, _, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpt_190,
                hold_after_save=False,
                async_eval_notify_on_save=True,
            )
            runner_200.init_workers()
            runner_200.run()
            self.assertEqual(runner_200.global_step, 200)
            self.assertTrue((tmp_path / "AWAITING_FINAL_AUDIT_step_200.json").is_file())
            final_meta = json.loads((tmp_path / "AWAITING_FINAL_AUDIT_step_200.json").read_text())
            self.assertEqual(final_meta["global_step"], 200)
            self.assertIs(final_meta["async_non_blocking"], True)

            # Delete final marker and resume completed step 200 (0 loop iterations left) -> MUST recreate marker!
            (tmp_path / "AWAITING_FINAL_AUDIT_step_200.json").unlink()
            runner_200_rec, env_200_rec, _, _ = self._build_runner(
                tmp_path,
                max_epochs=200,
                save_interval=50,
                recovery_save_interval=10,
                resume_dir=ckpts_root / "global_step_200",
                hold_after_save=False,
                async_eval_notify_on_save=True,
            )
            runner_200_rec.init_workers()
            runner_200_rec.run()
            self.assertEqual(env_200_rec.interact_steps, [])
            self.assertTrue((tmp_path / "AWAITING_FINAL_AUDIT_step_200.json").is_file())
            self.assertEqual(
                json.loads((tmp_path / "AWAITING_FINAL_AUDIT_step_200.json").read_text())["export_id"],
                final_meta["export_id"],
            )

    def test_sft_raw_frame_cache_build_parity_and_fail_closed(self):
        import cv2
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq
        from gr00t.data.embodiment_tags import EmbodimentTag

        from rlinf.models.embodiment.gr00t.gr00t_n1d7.sft_dataloader import (
            LeRobotGr00tAuxSftDataset,
            build_gr00t_sft_raw_frame_cache,
        )

        class _PassthroughProcessor:
            def train(self):
                return self

            def __call__(self, items):
                step_data = items[0]["content"]
                return {
                    "image": step_data.images["image"][0],
                    "wrist_image": step_data.images["wrist_image"][0],
                }

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "d0"
            cache_dir = Path(td) / "cache"
            (root / "meta").mkdir(parents=True)
            (root / "data" / "chunk-000").mkdir(parents=True)
            (root / "videos" / "chunk-000" / "observation.images.image").mkdir(parents=True)
            (root / "videos" / "chunk-000" / "observation.images.wrist_image").mkdir(parents=True)

            ep_lines = []
            for ep_idx in (0, 1):
                n = 20
                tbl = pa.table(
                    {
                        "observation.state": [[float(ep_idx + t)] * 7 for t in range(n)],
                        "action": [[float(t)] * 7 for t in range(n)],
                    }
                )
                pq.write_table(tbl, root / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")
                for cam_dir, offset in (("observation.images.image", 0), ("observation.images.wrist_image", 50)):
                    vpath = root / "videos" / "chunk-000" / cam_dir / f"episode_{ep_idx:06d}.mp4"
                    vw = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (32, 24))
                    for t in range(n):
                        frame = np.full((24, 32, 3), (ep_idx * 40 + t * 5 + offset) % 256, dtype=np.uint8)
                        vw.write(frame)
                    vw.release()
                ep_lines.append(json.dumps({"episode_index": ep_idx, "length": n}))
            (root / "meta" / "episodes.jsonl").write_text("\n".join(ep_lines) + "\n")

            manifest = build_gr00t_sft_raw_frame_cache(root, cache_dir, parity_checks=20)
            self.assertEqual(manifest["num_episodes"], 2)
            self.assertEqual(manifest["max_abs_diff"], 0)

            ds_mp4 = LeRobotGr00tAuxSftDataset(
                root, processor=_PassthroughProcessor(), embodiment_tag=EmbodimentTag("libero_sim"), action_horizon=4
            )
            ds_raw = LeRobotGr00tAuxSftDataset(
                root, processor=_PassthroughProcessor(), embodiment_tag=EmbodimentTag("libero_sim"), action_horizon=4,
                raw_frame_cache_dir=cache_dir,
            )
            self.assertEqual(len(ds_mp4), len(ds_raw))
            for idx in (0, 5, 17, len(ds_raw) - 1):
                a, b = ds_mp4[idx], ds_raw[idx]
                self.assertTrue(b["image"].flags.writeable)
                self.assertTrue(b["wrist_image"].flags.writeable)
                self.assertEqual(int(np.max(np.abs(a["image"].astype(np.int16) - b["image"].astype(np.int16)))), 0)
                self.assertEqual(int(np.max(np.abs(a["wrist_image"].astype(np.int16) - b["wrist_image"].astype(np.int16)))), 0)

            # Refuse rebuilding into an existing/active cache directory!
            with self.assertRaises(FileExistsError):
                build_gr00t_sft_raw_frame_cache(root, cache_dir, parity_checks=4)

            # Fail closed on a single-pixel payload flip (preserving shape, length & source MP4)!
            npy0 = cache_dir / "ep_000000_image.npy"
            orig_npy_bytes = npy0.read_bytes()
            arr_tamper = np.load(str(npy0))
            arr_tamper[0, 0, 0, 0] = (int(arr_tamper[0, 0, 0, 0]) + 17) % 256
            np.save(str(npy0), arr_tamper)
            with self.assertRaisesRegex(RuntimeError, "payload SHA256 mismatch"):
                LeRobotGr00tAuxSftDataset(
                    root, processor=_PassthroughProcessor(), embodiment_tag=EmbodimentTag("libero_sim"), action_horizon=4,
                    raw_frame_cache_dir=cache_dir,
                )
            npy0.write_bytes(orig_npy_bytes)

            # Fail closed on mutated source MP4 SHA256
            v0 = root / "videos" / "chunk-000" / "observation.images.image" / "episode_000000.mp4"
            orig_bytes = v0.read_bytes()
            v0.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
            with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
                LeRobotGr00tAuxSftDataset(
                    root, processor=_PassthroughProcessor(), embodiment_tag=EmbodimentTag("libero_sim"), action_horizon=4,
                    raw_frame_cache_dir=cache_dir,
                )
            v0.write_bytes(orig_bytes)

            # Fail closed on truncated .npy cache file
            npy0.write_bytes(orig_npy_bytes[:-10])
            with self.assertRaises(Exception):
                LeRobotGr00tAuxSftDataset(
                    root, processor=_PassthroughProcessor(), embodiment_tag=EmbodimentTag("libero_sim"), action_horizon=4,
                    raw_frame_cache_dir=cache_dir,
                )

    def test_compact_blank_intermediate_obs_zero_allocation(self):
        import numpy as np

        from rlinf.envs.sim.maniskill.r2s2r_oven_env import _concat_obs_np

        parts = [
            {"_blank": True, "states": np.zeros((4, 7), dtype=np.float32), "task_descriptions": ["p"] * 4},
            {"_blank": True, "states": np.ones((4, 7), dtype=np.float32), "task_descriptions": ["p"] * 4},
        ]
        out = _concat_obs_np(parts)
        self.assertEqual(tuple(out["main_images"].shape), (8, 480, 640, 3))
        self.assertEqual(tuple(out["wrist_images"].shape), (8, 480, 640, 3))
        self.assertEqual(out["main_images"].dtype, torch.uint8)
        self.assertEqual(out["main_images"].untyped_storage().nbytes(), 1)
        self.assertEqual(int(out["main_images"].sum().item()), 0)
        self.assertEqual(tuple(out["states"].shape), (8, 7))

    def test_oven_prompt_cache_keeps_hf_pixels_and_invalidates_text_and_grid(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import (
            Qwen2TokenizerFast,
            Qwen2VLImageProcessorFast,
            Qwen3VLProcessor,
            Qwen3VLVideoProcessor,
        )

        from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
            _OvenPromptCache,
        )

        tokenizer = Qwen2TokenizerFast(
            tokenizer_object=Tokenizer(
                WordLevel({"<unk>": 0, "oven": 1, "door": 2}, unk_token="<unk>")
            ),
            additional_special_tokens=["<|image_pad|>", "<|video_pad|>"],
        )
        processor = Qwen3VLProcessor(
            image_processor=Qwen2VLImageProcessorFast(patch_size=16),
            tokenizer=tokenizer,
            video_processor=Qwen3VLVideoProcessor(),
        )
        cached = _OvenPromptCache(processor)
        for height, word in [
            (256, "oven"),
            (256, "oven"),
            (288, "oven"),
            (288, "door"),
        ]:
            images = torch.randint(256, (4, 3, height, 352), dtype=torch.uint8)
            args = {
                "text": [word + "<|image_pad|><|image_pad|>"] * 2,
                "images": list(images),
                "return_tensors": "pt",
                "padding": True,
            }
            expected = processor(**args)
            actual = cached(**args)
            self.assertEqual(expected.keys(), actual.keys())
            for field in expected:
                self.assertTrue(torch.equal(actual[field], expected[field]), field)

    def test_oven_qwen_feature_only_hook(self):
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        from rlinf.models.embodiment.gr00t.gr00t_n1d7 import _register_feature_only

        cfg = Qwen3VLConfig(
            text_config={
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rope_scaling": {"rope_type": "default", "mrope_section": [2, 1, 1]},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 16,
                "deepstack_visual_indexes": [],
            },
        )
        vlm = Qwen3VLForConditionalGeneration(cfg).eval()
        ids = torch.arange(5)[None]
        before = vlm(ids, output_hidden_states=True)
        _register_feature_only(vlm)
        hooks = len(vlm._forward_pre_hooks)
        _register_feature_only(vlm)
        self.assertEqual(len(vlm._forward_pre_hooks), hooks)
        after = vlm(ids, output_hidden_states=True, logits_to_keep=0, use_cache=True)
        self.assertEqual(after.logits.shape, (1, 1, 32))
        self.assertIsNone(after.past_key_values)
        self.assertTrue(torch.equal(before.hidden_states[-1], after.hidden_states[-1]))

    def _tiny_oven_policy(self):
        from rlinf.models.embodiment.gr00t.gr00t_n1d7 import gr00t_action_model as gam

        class TinyBackbone(torch.nn.Module):
            calls = 0

            def prepare_input(self, inputs):
                return {"pixel_values": inputs["pixel_values"]}

            def forward(self, inputs):
                self.calls += 1
                features = inputs["pixel_values"]
                return gam.BatchFeature(
                    data={
                        "backbone_features": features,
                        "backbone_attention_mask": torch.ones(
                            features.shape[:2], dtype=torch.bool
                        ),
                        "image_mask": (torch.arange(202) < 176).expand(
                            features.shape[:2]
                        ),
                    }
                )

        config = gam.Gr00tN1d7Config(
            max_state_dim=7,
            max_action_dim=7,
            action_horizon=16,
            max_num_embodiments=1,
            hidden_size=16,
            input_embedding_dim=16,
            backbone_embedding_dim=16,
            diffusion_model_cfg={
                "num_layers": 2,
                "num_attention_heads": 2,
                "attention_head_dim": 8,
                "output_dim": 16,
                "dropout": 0.0,
                "final_dropout": False,
                "interleave_self_attention": True,
            },
        )
        policy = gam.GR00T_N1_7_ForRLActionPrediction
        model = policy.__new__(policy)
        torch.nn.Module.__init__(model)
        model.config = config
        model.action_head = gam.FlowMatchingActionHeadForRLActionPrediction(
            config,
            {
                "add_value_head": True,
                "stochastic_denoise_step": "last",
                "cache_frozen_backbone_features": True,
                "rollout_micro_batch_size": 2,
            },
            16,
        )
        model.backbone = TinyBackbone()
        model.verify_and_latch_backbone_freeze_status()
        model.obs_converter_type = "r2s2r_oven"
        model.compute_dtype = torch.float32
        model.padding_value = 202
        model.valid_action_dim = model.action_dim = 7
        model.output_action_chunks = 16
        model.embodiment_tag = "libero_sim"
        model.obs_convert_fn = lambda obs: {
            "state": obs["states"].numpy(),
            "image": obs["image"],
        }
        model.action_convert_fn = lambda action, chunk_size: action
        model._modality_transform = SimpleNamespace(
            process_observation=lambda obs, tag: {
                "state": torch.from_numpy(obs["state"]),
                "pixel_values": torch.from_numpy(obs["image"]),
                "embodiment_id": torch.zeros(len(obs["state"]), dtype=torch.long),
            },
            decode_action=lambda action, **kwargs: action,
        )
        model.train(False)
        obs = {"states": torch.randn(4, 1, 7), "image": torch.randn(4, 202, 16).numpy()}
        return model, obs

    def test_oven_feature_replay_and_terminal_values(self):
        model, obs = self._tiny_oven_policy()
        before = torch.get_rng_state()
        _, rollout = model.predict_action_batch(obs)
        after = torch.get_rng_state()
        inputs = rollout["forward_inputs"]
        self.assertNotIn("pixel_values", inputs)
        self.assertTrue(
            torch.equal(
                inputs["_cached_backbone_backbone_features"],
                torch.from_numpy(obs["image"]),
            )
        )
        # Match rollout and actor microbatch sizes for identical GEMM kernels.
        for start in (0, 2, 0, 2):
            rows = slice(start, start + 2)
            replay = model.default_forward({k: v[rows] for k, v in inputs.items()})
            torch.testing.assert_close(
                replay["logprobs"], rollout["prev_logprobs"][rows], atol=0, rtol=0
            )
            torch.testing.assert_close(
                replay["values"], rollout["prev_values"][rows, 0], atol=0, rtol=0
            )
            replay["logprobs"].sum().backward()
            self.assertIsNotNone(model.action_head.vlln.weight.grad)
        with self.assertRaisesRegex(ValueError, "missing.*backbone_features"):
            model.default_forward(
                {k: v for k, v in inputs.items() if not k.startswith("_cached_")}
            )
        self.assertEqual(model.backbone.calls, 2)

        torch.set_rng_state(before)
        values = model.predict_value_batch(obs)
        self.assertTrue(torch.equal(values, rollout["prev_values"]))
        self.assertTrue(torch.equal(torch.get_rng_state(), after))

        torch.set_rng_state(before)
        model.skip_terminal_values(4)
        self.assertTrue(torch.equal(torch.get_rng_state(), after))

        batch = {
            "state": inputs["state"],
            "action": torch.randn(4, 16, 7),
            "action_mask": torch.ones(4, 16, 7),
            "embodiment_id": inputs["embodiment_id"],
        }
        calls = model.backbone.calls
        loss = model.sft_forward({**batch, "pixel_values": torch.from_numpy(obs["image"])})
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(model.backbone.calls, calls + 1)

        # A frozen child FSDP unit still exposes FP32 outside its forward.
        model.register_parameter(
            "master", torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        )
        model.action_head.bfloat16()
        model.compute_dtype = torch.bfloat16
        self.assertEqual(model.dtype, torch.float32)
        live_inputs, action_inputs = model.prepare_input(
            {**batch, "pixel_values": torch.from_numpy(obs["image"])}
        )
        self.assertEqual(live_inputs["pixel_values"].dtype, torch.bfloat16)
        self.assertEqual(action_inputs.state.dtype, torch.bfloat16)
        self.assertEqual(action_inputs.embodiment_id.dtype, torch.long)
        self.assertEqual(
            model._prepare_action_inputs_only(batch).state.dtype, torch.bfloat16
        )

    def test_oven_ray_terminal_skip_preserves_rng_and_gae(self):
        from rlinf.algorithms.registry import calculate_adv_and_returns
        from rlinf.data.schema.embodied_trajectory import (
            ChunkJoiner,
            RolloutGeometry,
            RolloutOutput,
        )
        from rlinf.data.schema.embodied_types import (
            EnvPart,
            EnvTransition,
            PolicyOutput,
            PolicyPart,
            TrajectoryKey,
            TrajectorySource,
        )
        from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

        model, obs = self._tiny_oven_policy()
        worker = object.__new__(MultiStepRolloutWorker)
        worker.hf_model = model
        worker.model_cfg = OmegaConf.create(
            {"model_type": "gr00t_n1d7", "obs_converter_type": "r2s2r_oven"}
        )
        worker.enable_rlt = worker.enable_dagger = False
        worker.expert_model = None
        worker.n_train_chunk_steps = 3
        cfg = OmegaConf.create(
            {
                "algorithm": {"gamma": 0.99},
                "env": {
                    "train": {
                        "auto_reset": True,
                        "rollout_epoch": 1,
                        "max_episode_steps": 1200,
                    }
                },
                "rollout": {},
            }
        )
        worker.algorithm_cfg = cfg.algorithm
        before = torch.get_rng_state()

        def run(collect_raw):
            torch.set_rng_state(before)
            worker.collect_transitions = collect_raw
            calls = model.backbone.calls
            joiner = ChunkJoiner(4)
            output = RolloutOutput(cfg, RolloutGeometry(1, 3, 1, 1))
            parts = []
            channel = SimpleNamespace(put=lambda part, **kw: parts.append(part))
            for i in range(3):
                sources = [TrajectorySource(TrajectoryKey(0, 0, 0, 0, i), 4)]
                terms = torch.zeros(4, 16, dtype=torch.bool)
                terms[0, -1] = True
                truncs = torch.zeros_like(terms)
                truncs[3, -1] = i == 1
                parts.append(
                    PolicyPart(
                        sources=sources,
                        obs={},
                        output=PolicyOutput(
                            forward_inputs={}, prev_values=torch.full((4, 1), i / 4)
                        ),
                    )
                )
                part = EnvPart(
                    sources=sources,
                    next_obs=obs,
                    requires_inference=True,
                    transition=EnvTransition(
                        rewards=terms.float(),
                        dones=terms | truncs,
                        terminations=terms,
                        truncations=truncs,
                    ),
                    initial_transition=EnvTransition(dones=torch.zeros_like(terms))
                    if i == 0
                    else None,
                )
                # Only one of the middle chunk's two shards needs a bootstrap.
                for shard in part.split([2, 2]) if i == 1 else [part]:
                    worker._publish_env_part(shard, None, None, channel)
            [(_, trajectory)] = [
                item
                for part in parts
                for chunk in joiner.push(part)
                for item in output.emit(chunk)
            ]
            targets = calculate_adv_and_returns(
                task_type="embodied",
                adv_type="gae",
                reward_type="chunk_level",
                gamma=0.99,
                gae_lambda=0.95,
                rewards=trajectory.rewards,
                dones=trajectory.dones,
                values=trajectory.prev_values,
            )
            self.assertEqual(model.backbone.calls - calls, 6 if collect_raw else 3)
            return torch.get_rng_state(), targets["advantages"], targets["returns"]

        reference = run(collect_raw=True)
        optimized = run(collect_raw=False)
        for expected, actual in zip(reference, optimized):
            self.assertTrue(torch.equal(expected, actual))

    def test_abort_during_recovery_save_ancestor_tracking_and_ordinary_scope(self):
        """Regression tests for Astra Round-2 Findings 1 & 2 and ordinary-run scope isolation."""
        import json
        import logging
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        import torch.distributed.checkpoint as dcp
        from omegaconf import OmegaConf

        from rlinf.runners.embodied_runner import EmbodiedRunner
        from rlinf.utils.checkpoint import (
            find_matching_abort_marker,
            inspect_checkpoint_dir,
        )

        def _write_dcp(actor_dir: Path) -> None:
            dcp_dir = actor_dir / "dcp_checkpoint"
            dcp_dir.mkdir(parents=True, exist_ok=True)
            dcp.save({"w": torch.zeros(4)}, checkpoint_id=str(dcp_dir))

        def _write_formal(
            ckpts_root: Path,
            step: int,
            export_id: str,
            *,
            parent_step: int = 0,
            parent_eid: str | None = None,
        ) -> Path:
            ckpt = ckpts_root / f"global_step_{step}"
            actor = ckpt / "actor"
            deploy = actor / "deploy_gr00t"
            deploy.mkdir(parents=True, exist_ok=True)
            _write_dcp(actor)
            (deploy / "config.json").write_text('{"ok": true}\n')
            (deploy / "model.safetensors.index.json").write_text('{"weight_map": {}}\n')
            meta = {"step": step, "export_id": export_id}
            if parent_step > 0:
                meta["parent_formal_step"] = parent_step
                meta["parent_formal_export_id"] = parent_eid
            (deploy / ".export_complete").write_text(json.dumps(meta))
            return ckpt

        def _write_recovery(ckpts_root: Path, step: int, parent_step: int, parent_eid: str) -> Path:
            ckpt = ckpts_root / f"global_step_{step}"
            actor = ckpt / "actor"
            actor.mkdir(parents=True, exist_ok=True)
            _write_dcp(actor)
            (actor / ".recovery_complete").write_text(
                json.dumps(
                    {
                        "step": step,
                        "recovery_only": True,
                        "parent_formal_step": parent_step,
                        "parent_formal_export_id": parent_eid,
                        "guard_state": {
                            "block_updates": 0,
                            "block_completions": 0.0,
                            "block_successes": 0.0,
                        },
                    }
                )
            )
            return ckpt

        class _DoneHandle:
            def wait(self):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1a) ABORT arriving INSIDE blocking step-120 recovery DCP save MUST block
            #     publication of .recovery_complete AND retain prior global_step_110!
            run1 = root / "run_mid_save"
            ckpts1 = run1 / "exp1" / "checkpoints"
            _write_formal(ckpts1, 100, "exp_100_A")
            rec110 = _write_recovery(ckpts1, 110, 100, "exp_100_A")

            r1 = EmbodiedRunner.__new__(EmbodiedRunner)
            r1.cfg = OmegaConf.create(
                {
                    "runner": {
                        "max_epochs": 200,
                        "save_interval": 50,
                        "val_check_interval": -1,
                        "recovery_save_interval": 10,
                        "hold_after_save_for_approval": False,
                        "async_eval_notify_on_save": True,
                        "logger": {"log_path": str(run1), "experiment_name": "exp1"},
                    }
                }
            )
            r1.max_steps = 200
            r1.global_step = 120
            r1.logger = logging.getLogger("test_r2_f1a")

            class _InjectAbortActor:
                def save_checkpoint(self, actor_dir_str, step_num, **_kw):
                    _write_dcp(Path(actor_dir_str))
                    (run1 / "ABORT_step_100.json").write_text(
                        json.dumps({"step": 100, "export_id": "exp_100_A", "experiment_name": "exp1"})
                    )
                    return _DoneHandle()

            r1.actor = _InjectAbortActor()
            self.assertFalse(r1._maybe_checkpoint())
            self.assertFalse((ckpts1 / "global_step_120" / "actor" / ".recovery_complete").exists())
            self.assertTrue((rec110 / "actor" / ".recovery_complete").is_file())

            # 1c) ABORT arriving right AFTER .recovery_complete publication and BEFORE pruning
            #     MUST return False and RETAIN prior global_step_110!
            run1c = root / "run_post_pub_abort"
            ckpts1c = run1c / "exp1c" / "checkpoints"
            _write_formal(ckpts1c, 100, "exp_100_A")
            rec110_c = _write_recovery(ckpts1c, 110, 100, "exp_100_A")
            r1c = EmbodiedRunner.__new__(EmbodiedRunner)
            r1c.cfg = OmegaConf.create(
                {
                    "runner": {
                        "max_epochs": 200,
                        "save_interval": 50,
                        "val_check_interval": -1,
                        "recovery_save_interval": 10,
                        "hold_after_save_for_approval": False,
                        "async_eval_notify_on_save": True,
                        "logger": {"log_path": str(run1c), "experiment_name": "exp1c"},
                    }
                }
            )
            r1c.max_steps = 200
            r1c.global_step = 120
            r1c.logger = logging.getLogger("test_r3_f1c")
            r1c.actor = SimpleNamespace(
                save_checkpoint=lambda d, s, **_kw: (_write_dcp(Path(d)), _DoneHandle())[1]
            )
            _real_replace = os.replace

            def _replace_then_abort(src, dst):
                _real_replace(src, dst)
                if str(dst).endswith(".recovery_complete"):
                    (run1c / "ABORT_step_100.json").write_text(
                        json.dumps({"step": 100, "export_id": "exp_100_A", "experiment_name": "exp1c"})
                    )

            with patch.object(os, "replace", side_effect=_replace_then_abort):
                self.assertFalse(r1c._maybe_checkpoint())
            self.assertTrue((rec110_c / "actor" / ".recovery_complete").is_file())

            # 1d) Scheduled formal WRITER path: with 100:A in loaded lineage and dest 100
            #     replaced by 100:B, saving step 150 MUST fail closed BEFORE exposing sentinel
            #     (never writing parent_formal_export_id=null); and clean step 150 stamps
            #     exact parent_formal_export_id + shard_sha256s, so restarting after 100->B
            #     rejects what the writer actually produced!
            run1d = root / "run_writer_lineage"
            ckpts1d = run1d / "exp1d" / "checkpoints"
            c100_a = _write_formal(ckpts1d, 100, "exp_100_A")
            r1d = EmbodiedRunner.__new__(EmbodiedRunner)
            r1d.cfg = OmegaConf.create(
                {
                    "runner": {
                        "max_epochs": 200,
                        "save_interval": 50,
                        "val_check_interval": -1,
                        "recovery_save_interval": 10,
                        "hold_after_save_for_approval": False,
                        "async_eval_notify_on_save": True,
                        "logger": {"log_path": str(run1d), "experiment_name": "exp1d"},
                    }
                }
            )
            r1d.max_steps = 200
            r1d.global_step = 150
            r1d._active_formal_lineage = {100: (str(c100_a.resolve()), "exp_100_A")}
            r1d.logger = logging.getLogger("test_r3_f1d")

            def _stub_formal_save(actor_dir_str, step_num, publish_export_sentinel=True, **_kw):
                ad = Path(actor_dir_str)
                dep = ad / "deploy_gr00t"
                dep.mkdir(parents=True, exist_ok=True)
                _write_dcp(ad)
                (dep / "config.json").write_text('{"ok": true}\n')
                (dep / "model-00001-of-00001.safetensors").write_bytes(b"STEP150_WEIGHTS")
                (dep / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}})
                )
                marker_name = ".export_complete" if publish_export_sentinel else ".export_staged"
                (dep / marker_name).write_text(
                    json.dumps({"step": int(step_num), "export_id": "exp_150_real"})
                )
                return _DoneHandle()

            r1d.actor = SimpleNamespace(save_checkpoint=_stub_formal_save)
            # Injected failure during digest computation MUST NEVER expose .export_complete!
            with patch.object(
                EmbodiedRunner,
                "_compute_deploy_artifact_digests",
                side_effect=RuntimeError("simulated digest crash"),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated digest crash"):
                    r1d._save_checkpoint()
            self.assertFalse(
                (ckpts1d / "global_step_150" / "actor" / "deploy_gr00t" / ".export_complete").exists()
            )
            self.assertFalse(
                inspect_checkpoint_dir(
                    ckpts1d / "global_step_150",
                    save_interval=50,
                    max_steps=200,
                    out_dir=run1d,
                    checkpoints_root=ckpts1d,
                ).valid
            )
            # Empty weight_map MUST fail closed in _compute_deploy_artifact_digests!

            def _stub_empty_wm_save(actor_dir_str, step_num, publish_export_sentinel=True, **_kw):
                ad = Path(actor_dir_str)
                dep = ad / "deploy_gr00t"
                dep.mkdir(parents=True, exist_ok=True)
                _write_dcp(ad)
                (dep / "config.json").write_text('{"ok": true}\n')
                (dep / "model.safetensors.index.json").write_text('{"weight_map": {}}\n')
                marker_name = ".export_complete" if publish_export_sentinel else ".export_staged"
                (dep / marker_name).write_text(json.dumps({"step": int(step_num), "export_id": "exp_empty"}))
                return _DoneHandle()

            r1d.actor = SimpleNamespace(save_checkpoint=_stub_empty_wm_save)
            with self.assertRaisesRegex(RuntimeError, "empty weight_map"):
                r1d._save_checkpoint()
            self.assertFalse(
                (ckpts1d / "global_step_150" / "actor" / "deploy_gr00t" / ".export_complete").exists()
            )
            # Metadata-only non-.safetensors shard ref ({"w": "config.json"}) MUST fail closed!

            def _stub_cfg_shard_save(actor_dir_str, step_num, publish_export_sentinel=True, **_kw):
                ad = Path(actor_dir_str)
                dep = ad / "deploy_gr00t"
                dep.mkdir(parents=True, exist_ok=True)
                _write_dcp(ad)
                (dep / "config.json").write_text('{"ok": true}\n')
                (dep / "model.safetensors.index.json").write_text('{"weight_map": {"w": "config.json"}}\n')
                marker_name = ".export_complete" if publish_export_sentinel else ".export_staged"
                (dep / marker_name).write_text(json.dumps({"step": int(step_num), "export_id": "exp_cfg"}))
                return _DoneHandle()

            r1d.actor = SimpleNamespace(save_checkpoint=_stub_cfg_shard_save)
            with self.assertRaisesRegex(RuntimeError, "non-.safetensors"):
                r1d._save_checkpoint()
            self.assertFalse(
                (ckpts1d / "global_step_150" / "actor" / "deploy_gr00t" / ".export_complete").exists()
            )
            # ABORT arriving DURING hashing (while hashing succeeds!) MUST block publication!
            r1d.actor = SimpleNamespace(save_checkpoint=_stub_formal_save)
            _real_compute_digests = EmbodiedRunner._compute_deploy_artifact_digests

            def _hash_then_abort(dep_dir):
                res = _real_compute_digests(dep_dir)
                (run1d / "ABORT_step_100.json").write_text(
                    json.dumps({"step": 100, "export_id": "exp_100_A", "experiment_name": "exp1d"})
                )
                return res

            with patch.object(
                EmbodiedRunner,
                "_compute_deploy_artifact_digests",
                side_effect=_hash_then_abort,
            ):
                with self.assertRaisesRegex(RuntimeError, "aborted formal step|Active abort marker"):
                    r1d._save_checkpoint()
            self.assertFalse(
                (ckpts1d / "global_step_150" / "actor" / "deploy_gr00t" / ".export_complete").exists()
            )
            (run1d / "ABORT_step_100.json").unlink()

            # Clean writer run with 100:A intact -> publishes step 150 bound to 100:A + shard SHA256
            r1d.actor = SimpleNamespace(save_checkpoint=_stub_formal_save)
            r1d._save_checkpoint()
            self.assertFalse(
                (ckpts1d / "global_step_150" / "actor" / "deploy_gr00t" / ".export_staged").exists()
            )
            sent150 = json.loads(
                (ckpts1d / "global_step_150" / "actor" / "deploy_gr00t" / ".export_complete").read_text()
            )
            self.assertEqual(sent150["parent_formal_step"], 100)
            self.assertEqual(sent150["parent_formal_export_id"], "exp_100_A")
            self.assertIn("model-00001-of-00001.safetensors", sent150["shard_sha256s"])
            # Now replace 100 with B -> writer MUST fail closed before exposing a new 150 sentinel,
            # AND fresh inspection of the previously written 150 MUST reject it!
            _write_formal(ckpts1d, 100, "exp_100_B")
            insp_written_150 = inspect_checkpoint_dir(
                ckpts1d / "global_step_150",
                save_interval=50,
                max_steps=200,
                out_dir=run1d,
                checkpoints_root=ckpts1d,
            )
            self.assertFalse(insp_written_150.valid)
            # Clear step 150 and attempt fresh _save_checkpoint with mismatched lineage 100:A vs dest 100:B
            import shutil
            shutil.rmtree(ckpts1d / "global_step_150")
            with self.assertRaisesRegex(RuntimeError, "changed or became invalid|mismatched"):
                r1d._save_checkpoint()
            self.assertFalse(
                (ckpts1d / "global_step_150" / "actor" / "deploy_gr00t" / ".export_complete").exists()
            )

            # 1e) Standards check: ordinary non-GR00T DCP-only run (hold=False, async_notify=False)
            #     MUST succeed across TWO consecutive scheduled saves (step 50 and step 100)!
            run1e = root / "run_ordinary_dcp_only"
            r1e = EmbodiedRunner.__new__(EmbodiedRunner)
            r1e.cfg = OmegaConf.create(
                {
                    "actor": {"model": {"model_type": "openvla"}},
                    "runner": {
                        "max_epochs": 200,
                        "save_interval": 50,
                        "val_check_interval": -1,
                        "hold_after_save_for_approval": False,
                        "async_eval_notify_on_save": False,
                        "logger": {"log_path": str(run1e), "experiment_name": "ord_dcp"},
                    },
                }
            )
            r1e.max_steps = 200
            r1e.logger = logging.getLogger("test_r4_ord_dcp")
            dcp_saved_steps = []

            def _dcp_only_save(actor_dir_str, step_num):
                dcp_saved_steps.append(int(step_num))
                _write_dcp(Path(actor_dir_str))
                return _DoneHandle()

            r1e.actor = SimpleNamespace(save_checkpoint=_dcp_only_save)
            r1e.global_step = 50
            r1e._save_checkpoint()
            r1e.global_step = 100
            r1e._save_checkpoint()
            self.assertEqual(dcp_saved_steps, [50, 100])

            # 1b) Under hold_after_save=True, superseded ABORT for 100:A MUST NOT block
            #     recovery save at step 110 after approved replacement 100:B!
            run1b = root / "run_hold_superseded"
            ckpts1b = run1b / "exp1b" / "checkpoints"
            _write_formal(ckpts1b, 100, "exp_100_B")
            (run1b / "ABORT_step_100.json").write_text(
                json.dumps({"step": 100, "export_id": "exp_100_A", "experiment_name": "exp1b"})
            )
            (run1b / "APPROVED_step_100.json").write_text(
                json.dumps(
                    {
                        "step": 100,
                        "export_id": "exp_100_B",
                        "gate_continue_pass": True,
                        "astra_verdict": "GO",
                    }
                )
            )
            r1b = EmbodiedRunner.__new__(EmbodiedRunner)
            r1b.cfg = OmegaConf.create(
                {
                    "runner": {
                        "max_epochs": 200,
                        "save_interval": 50,
                        "val_check_interval": -1,
                        "recovery_save_interval": 10,
                        "hold_after_save_for_approval": True,
                        "async_eval_notify_on_save": False,
                        "logger": {"log_path": str(run1b), "experiment_name": "exp1b"},
                    }
                }
            )
            r1b.max_steps = 200
            r1b.global_step = 110
            r1b.logger = logging.getLogger("test_r2_f1b")
            r1b.actor = SimpleNamespace(
                save_checkpoint=lambda d, s, **_kw: (_write_dcp(Path(d)), _DoneHandle())[1]
            )
            self.assertTrue(r1b._maybe_checkpoint())
            self.assertTrue((ckpts1b / "global_step_110" / "actor" / ".recovery_complete").is_file())

            # 2a) Cross-tree step-70 recovery with mirrored destination step-50 STILL catches
            #     late source ABORT_step_50.json!
            src_out = root / "src_run"
            dest_out = root / "dest_run"
            src_ckpts = src_out / "src_exp" / "checkpoints"
            dest_ckpts = dest_out / "dest_exp" / "checkpoints"
            _write_formal(src_ckpts, 50, "exp_50_A")
            src_rec70 = _write_recovery(src_ckpts, 70, 50, "exp_50_A")
            _write_formal(dest_ckpts, 50, "exp_50_A")

            r2a = EmbodiedRunner.__new__(EmbodiedRunner)
            r2a.cfg = OmegaConf.create(
                {
                    "runner": {
                        "max_epochs": 200,
                        "save_interval": 50,
                        "val_check_interval": -1,
                        "recovery_save_interval": 10,
                        "hold_after_save_for_approval": False,
                        "async_eval_notify_on_save": True,
                        "logger": {"log_path": str(dest_out), "experiment_name": "dest_exp"},
                    }
                }
            )
            r2a.max_steps = 200
            r2a.global_step = 70
            r2a._resumed_from_dir = str(src_rec70)
            r2a._active_formal_lineage = {}
            r2a.logger = logging.getLogger("test_r2_f2a")
            self.assertTrue(r2a._reconcile_resume_hold_and_pause())
            # Now late source ABORT arrives in src_out!
            (src_out / "ABORT_step_50.json").write_text(
                json.dumps({"step": 50, "export_id": "exp_50_A", "experiment_name": "src_exp"})
            )
            matched_src = r2a._find_active_abort_marker(75)
            self.assertIsNotNone(matched_src)
            self.assertEqual(matched_src.resolve(), (src_out / "ABORT_step_50.json").resolve())

            # 2b) Shared log_root across src_exp and dest_exp checks BOTH experiment names.
            shared_out = root / "shared_log_root"
            shared_src_ckpts = shared_out / "src_exp" / "checkpoints"
            shared_src_ckpts.mkdir(parents=True, exist_ok=True)
            (shared_out / "ABORT_step_50.json").write_text(
                json.dumps({"step": 50, "export_id": "exp_50_A", "experiment_name": "src_exp"})
            )
            self.assertIsNotNone(
                find_matching_abort_marker(
                    50,
                    out_dir=shared_out,
                    checkpoints_root=shared_src_ckpts,
                    expected_export_id="exp_50_A",
                    expected_experiment_name="dest_exp",
                )
            )

            # 2c) Scheduled step 150 bound to parent 100:A is REJECTED after 100 replaced by B,
            #     and in-process _find_active_abort_marker still finds ABORT against 100:A!
            run2c = root / "run_stale_150"
            ckpts2c = run2c / "exp2c" / "checkpoints"
            _write_formal(ckpts2c, 100, "exp_100_B")
            ckpt150 = _write_formal(
                ckpts2c, 150, "exp_150_from_A", parent_step=100, parent_eid="exp_100_A"
            )
            insp150 = inspect_checkpoint_dir(
                ckpt150,
                save_interval=50,
                max_steps=200,
                out_dir=run2c,
                checkpoints_root=ckpts2c,
            )
            self.assertFalse(insp150.valid)
            self.assertIn("stale parent_formal_export_id", insp150.reason)
            (run2c / "ABORT_step_100.json").write_text(
                json.dumps({"step": 100, "export_id": "exp_100_A", "experiment_name": "exp2c"})
            )
            r2c = EmbodiedRunner.__new__(EmbodiedRunner)
            r2c.cfg = OmegaConf.create(
                {
                    "runner": {
                        "max_epochs": 200,
                        "save_interval": 50,
                        "hold_after_save_for_approval": False,
                        "async_eval_notify_on_save": True,
                        "logger": {"log_path": str(run2c), "experiment_name": "exp2c"},
                    }
                }
            )
            r2c.max_steps = 200
            r2c.global_step = 155
            r2c.logger = logging.getLogger("test_r2_f2c")
            self.assertIsNotNone(r2c._find_active_abort_marker(155))

            # 2d) Ordinary RLinf run (both hold=False and async_notify=False) ignores ABORT markers.
            run2d = root / "run_ordinary"
            ckpts2d = run2d / "exp2d" / "checkpoints"
            _write_formal(ckpts2d, 50, "exp_50_ord")
            rec60 = _write_recovery(ckpts2d, 60, 50, "exp_50_ord")
            (run2d / "ABORT_step_50.json").write_text(
                json.dumps({"step": 50, "export_id": "exp_50_ord", "experiment_name": "exp2d"})
            )
            r2d = EmbodiedRunner.__new__(EmbodiedRunner)
            r2d.cfg = OmegaConf.create(
                {
                    "runner": {
                        "max_epochs": 200,
                        "save_interval": 50,
                        "recovery_save_interval": 10,
                        "hold_after_save_for_approval": False,
                        "async_eval_notify_on_save": False,
                        "logger": {"log_path": str(run2d), "experiment_name": "exp2d"},
                    }
                }
            )
            r2d.max_steps = 200
            r2d.global_step = 60
            r2d._resumed_from_dir = str(rec60)
            r2d.logger = logging.getLogger("test_r2_f2d")
            self.assertTrue(r2d._reconcile_resume_hold_and_pause())


def _oven_rgb_peer(conn, cfg, count, seed, total, record, offset, buffer, lock_path):
    """Exercise the oven pipe protocol without SAPIEN or a GPU."""
    import numpy as np

    from rlinf.envs.sim.maniskill.r2s2r_oven_env import (
        _info_to_np,
        _obs_to_np,
        _rgb_slots,
    )

    def frame(value):
        return {
            "main_images": torch.full((count, 480, 640, 3), value, dtype=torch.uint8),
            "wrist_images": torch.full(
                (count, 480, 640, 3), value + 1, dtype=torch.uint8
            ),
            "states": torch.full((count, 7), float(value)),
            "task_descriptions": ["oven"] * count,
        }

    assert lock_path is None
    current, final = _rgb_slots(buffer)
    elapsed = np.zeros(count, dtype=np.int64)
    conn.send(("ready", None))
    while True:
        cmd, payload = conn.recv()
        info = {"success": torch.zeros(count, dtype=torch.bool), "episode": {}}
        if cmd == "close":
            break
        if cmd == "reset":
            obs = _obs_to_np(frame(payload[0]), rgb_slot=current)
            conn.send(("ok", (obs, _info_to_np(info), elapsed)))
        elif cmd == "chunk_step_final":
            obs = _obs_to_np(frame(offset + 10), rgb_slot=current)
            if offset == 0:
                info.update(
                    final_observation=frame(30),
                    final_info=info.copy(),
                    _final_observation=torch.ones(count, dtype=torch.bool),
                )
            compact = _info_to_np(info, final_rgb=final)
            assert "main_images" not in obs and "wrist_images" not in obs
            assert "main_images" not in compact.get("final_observation", {})
            done = np.full((count, 1), offset == 0)
            stats = (0, 0, 0, count, elapsed)
            result = ([obs], done.astype(np.float32), done, ~done, [compact], stats)
            conn.send(("ok", result))
        elif cmd == "crash":
            if offset == 0:
                os._exit(7)
            time.sleep(60)
    conn.close()


class TestOvenSharedRGB(unittest.TestCase):
    def test_shared_rgb_reset_partial_terminal_reuse_and_crash(self):
        from rlinf.envs.sim.maniskill import r2s2r_oven_env as oven

        cfg = {"subproc_workers": 2, "subproc_shared_rgb": True}
        with patch.object(oven, "_oven_subproc_worker", _oven_rgb_peer):
            env = oven.R2S2ROvenEnv(cfg, 3, 0, 1, None)
        workers = list(env._worker_procs)
        try:
            initial, _ = env.reset(seed=2)
            observations, _, _, _, infos = env.chunk_step(
                torch.zeros(3, 1, 7), final_only=True
            )
            env.reset(seed=80)
            with self.assertRaises((EOFError, ConnectionResetError)):
                env._exchange_with_workers("crash", [("crash", None)] * 2, timeout_s=5)
            self.assertFalse(env._worker_rgb)
            self.assertFalse(any(worker.is_alive() for worker in workers))
            self.assertEqual(initial["main_images"][:, 0, 0, 0].tolist(), [2, 2, 4])
            self.assertEqual(
                observations[-1]["main_images"][:, 0, 0, 0].tolist(), [10, 10, 12]
            )
            terminal = infos[-1]["final_observation"]
            self.assertEqual(
                terminal["wrist_images"][:, 0, 0, 0].tolist(), [31, 31, 13]
            )
            self.assertEqual(
                infos[-1]["_final_observation"].tolist(), [True, True, False]
            )
        finally:
            env.close()


def _oven_render_peer(conn, *args):
    """Run the real worker with a CPU simulator that pauses inside render_images."""
    import sys

    import numpy as np

    from rlinf.envs.sim.maniskill.r2s2r_oven_env import _oven_subproc_worker

    class Simulator:
        agent = None
        base = SimpleNamespace(device="cpu")
        ticks = 0

        def reset(self, **kwargs):
            self.ticks = 0

        def step(self, cmd):
            self.ticks += 1
            return SimpleNamespace(reason=["running"], done=[False])

        def render_images(self):
            conn.send("render")
            assert conn.recv() == "resume"
            frame = np.zeros((1, 2, 2, 3), dtype=np.uint8)
            return {"image": frame, "wrist_image": frame}

    sim = Simulator()

    def state(agent):
        conn.send(("state", sim.ticks))
        return np.zeros((1, 7))

    modules = {
        "r2s2r.learn.agent_teacher.bootstrap": SimpleNamespace(
            make_env=lambda *a, **kw: sim
        ),
        "r2s2r.learn.f4r.failure_dr": SimpleNamespace(
            capture_nominal_camera_state=lambda e: None
        ),
        "r2s2r.control.controller": SimpleNamespace(Command=SimpleNamespace),
        "r2s2r.record.observation": SimpleNamespace(eef_states=state),
    }
    with patch.dict(sys.modules, modules):
        _oven_subproc_worker(conn, *args)


class TestOvenCapture(unittest.TestCase):
    def test_stages_share_render_lock_but_step_independently(self):
        from rlinf.envs.sim.maniskill import r2s2r_oven_env as oven

        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "recipe.json").write_text("{}")
            cfg = {
                "r2s2r_root": root,
                "recipe_path": "recipe.json",
                "subproc_workers": 2,
                "serialize_subproc_render": True,
            }
            stages = []
            with patch.object(oven, "_oven_subproc_worker", _oven_render_peer):
                for stage in range(2):
                    env = oven.R2S2ROvenEnv(cfg, 2, stage, 2, None)
                    self.addCleanup(env.close)
                    stages.append(env)
            path = Path(stages[0]._render_lock_file.name)
            self.assertEqual(path, Path(stages[1]._render_lock_file.name))
            first, second = (env._worker_conns[0] for env in stages)
            for conn in (first, second):
                conn.send(("chunk_step_final", torch.zeros(1, 16, 7).numpy()))
                self.assertTrue(conn.poll(5))
                self.assertEqual(conn.recv(), ("state", 16))
                if conn is first:
                    self.assertTrue(first.poll(5))
                    self.assertEqual(first.recv(), "render")
            self.assertFalse(second.poll(0.1))
            first.send("resume")
            self.assertTrue(second.poll(5))
            self.assertEqual(second.recv(), "render")
            second.send("resume")
            for conn in (first, second):
                self.assertTrue(conn.poll(5))
                self.assertEqual(conn.recv()[0], "ok")
            stages[0].close()
            self.assertTrue(path.exists())
            stages[1].close()
            self.assertFalse(path.exists())

    def test_final_only_preserves_terminal_tick_and_skips_intermediate_observations(
        self,
    ):
        from rlinf.envs.sim.maniskill.r2s2r_oven_env import R2S2ROvenEnv

        class Lane(R2S2ROvenEnv):
            def _create_single_env(self):
                return SimpleNamespace(close=lambda: None)

            def _step_lane_once(self, lane_idx, action7):
                self._lane_elapsed[lane_idx] += 1
                done = bool(self._lane_elapsed[lane_idx] == 5)
                return float(done), done, False, done

            def _pack_obs(self, *, render_images=True):
                self.renders.append(render_images)
                return {"states": self._lane_elapsed.clone()}

        def step(final_only):
            with tempfile.TemporaryDirectory() as root:
                (Path(root) / "recipe.json").write_text("{}")
                env = Lane(
                    {
                        "headless_physics_only": True,
                        "auto_reset": False,
                        "r2s2r_root": root,
                        "recipe_path": "recipe.json",
                    },
                    1,
                    0,
                    1,
                    None,
                )
            env.renders = []
            try:
                result = env.chunk_step(torch.zeros(1, 16, 7), final_only=final_only)
                return result, env.renders
            finally:
                env.close()

        full, renders = step(False)
        last, compact = step(True)
        self.assertEqual(renders, [False] * 15 + [True])
        self.assertEqual(compact, [True])
        self.assertEqual(len(last[0]), 1)
        torch.testing.assert_close(last[0], full[0][-1:])
        torch.testing.assert_close(last[1:4], full[1:4])
        torch.testing.assert_close(last[4], full[4][-1:])
        self.assertEqual(last[4][0]["executed_mask"].sum().item(), 5)

    def test_mesh_capture_order_and_lane_local_augmentation(self):
        import fcntl

        try:
            from r2s2r.twin.render.mesh import MeshRenderer
        except ImportError as exc:
            self.skipTest(f"Requires r2s2r mesh renderer: {exc}")

        import numpy as np

        from rlinf.envs.sim.maniskill.r2s2r_oven_env import R2S2ROvenEnv

        events = []

        def check_render_lock():
            if env.batched_render:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

        class Cameras:
            num_envs = 1

            def __init__(self, value):
                self.value = value

            def capture_review_cameras(self):
                check_render_lock()
                events.append(("capture", self.value))

            def readback_review_cameras_gpu(self):
                check_render_lock()
                events.append(("read", self.value))
                return {
                    name: torch.full((1, 3, 4, 3), self.value + i, dtype=torch.uint8)
                    for i, name in enumerate(("third", "wrist"))
                }

            def render_review_cameras(self):
                self.capture_review_cameras()
                return {
                    k: v.numpy() for k, v in self.readback_review_cameras_gpu().items()
                }

        def lane(value):
            base = Cameras(value)
            renderer = MeshRenderer()
            renderer.bind(SimpleNamespace(unwrapped=base))
            cameras = {"image": "third", "wrist_image": "wrist"}
            pose = SimpleNamespace(p=torch.zeros(1, 3), q=torch.tensor([[1, 0, 0, 0]]))
            return SimpleNamespace(
                base=base,
                renderer=renderer,
                render_enabled=True,
                render_images=lambda: renderer.render(cameras, [0]),
                workcell=SimpleNamespace(
                    appearance="mesh", observation=SimpleNamespace(cameras=cameras)
                ),
                agent=SimpleNamespace(
                    tcp=SimpleNamespace(pose=pose),
                    robot=SimpleNamespace(
                        pose=pose, get_qpos=lambda: torch.zeros(1, 9)
                    ),
                ),
            )

        env = R2S2ROvenEnv.__new__(R2S2ROvenEnv)
        env.headless_physics_only = False
        env.envs = [lane(32), lane(48)]
        env.active_visual_augs = [
            {"mode": "nominal"},
            {
                "mode": "jitter",
                "wrist_gamma": 1.0,
                "third_gamma": 1.0,
                "wrist_gain": 2,
                "third_gain": 0.5,
            },
        ]
        env.batched_render = False
        serial = env._observe_lanes([1, 0])
        events.clear()
        env.batched_render = True
        with tempfile.NamedTemporaryFile() as probe:
            env._render_lock_path = probe.name
            batched = env._observe_lanes([1, 0])
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertEqual(
            events, [("capture", 48), ("capture", 32), ("read", 48), ("read", 32)]
        )
        for expected, actual in zip(serial, batched):
            for left, right in zip(expected, actual):
                np.testing.assert_array_equal(left, right)


class TestOvenTraining(unittest.TestCase):
    def test_auxiliary_gradients_and_window_budget(self):
        from contextlib import nullcontext

        from rlinf.utils.utils import masked_mean
        from rlinf.workers.actor.embodied_fsdp_actor_worker import (
            EmbodiedFSDPActor,
            _materialize_metrics,
            _sft_steps_per_optimizer_step,
        )

        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.0))

            def forward(self, data=None, forward_inputs=None, prev_logprobs=None, **kw):
                if data is not None:
                    return (self.weight - data["action"]).square().mean()
                return {
                    "logprobs": self.weight * forward_inputs["x"],
                    "prev_logprobs": prev_logprobs,
                    "values": torch.zeros_like(prev_logprobs),
                }

        for micro in (1, 2, 4):
            actor = object.__new__(EmbodiedFSDPActor)
            actor.cfg = OmegaConf.create(
                {
                    "actor": {
                        "global_batch_size": 8,
                        "micro_batch_size": 2,
                        "sft_micro_batch_size": micro,
                        "model": {"model_type": "gr00t_n1d7", "action_dim": 1},
                    },
                    "runner": {"task_type": "embodied"},
                    "env": {"train": {"max_episode_steps": 1200}},
                    "algorithm": {
                        "loss_type": "actor_critic",
                        "adv_type": "gae",
                        "logprob_type": "chunk_level",
                        "reward_type": "chunk_level",
                        "clip_ratio_low": 0.1,
                        "clip_ratio_high": 0.2,
                        "huber_delta": 10.0,
                        "value_clip": 0.2,
                        "entropy_bonus": 0.0,
                    },
                }
            )
            actor.model = Policy()
            actor.device = torch.device("cpu")
            actor.amp_context = nullcontext()
            actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
            actor.before_micro_batch = lambda *args, **kwargs: nullcontext()
            actor.gradient_accumulation = 4
            actor.optimizer_steps = actor.critic_warmup_steps = 0
            actor.loss_agg_func = masked_mean
            actor.enable_sft_co_train = True
            actor.sft_loss_weight = 0.1
            actor._sft_wait = 0.0
            actor._sft_steps = _sft_steps_per_optimizer_step(actor.cfg.actor, 1)
            windows = torch.arange(1, 9, dtype=torch.float)
            actor.data_loader = torch.utils.data.DataLoader(
                [{"action": x} for x in windows], batch_size=micro
            )
            actor.sft_iterator = iter(actor.data_loader)
            x = torch.arange(1, 9, dtype=torch.float).reshape(8, 1, 1)
            metrics = {}
            for idx, rows in enumerate(x.chunk(4)):
                actor.train_micro_batch(
                    {
                        "forward_inputs": {"x": rows},
                        "prev_logprobs": torch.zeros_like(rows),
                        "returns": torch.zeros(2),
                        "advantages": torch.ones(2),
                        "prev_values": torch.zeros(2),
                    },
                    metrics,
                    is_last=idx == 3,
                )
            _materialize_metrics(metrics)
            self.assertEqual(actor._update_sft_consumed_windows, len(windows))
            self.assertAlmostEqual(
                sum(metrics["sft_loss"]) / len(metrics["sft_loss"]),
                windows.square().mean().item(),
                places=5,
            )
            # At ratio 1 with unit advantage the PPO derivative is -mean(x).
            expected = -x.mean() - 0.2 * windows.mean()
            torch.testing.assert_close(
                actor.model.weight.grad, expected, rtol=0, atol=1e-6
            )
        actor.cfg.actor.global_batch_size = 4608
        actor.cfg.actor.sft_micro_batch_size = 32
        for ranks in (1, 4, 8):
            self.assertEqual(_sft_steps_per_optimizer_step(actor.cfg.actor, ranks), 144 // ranks)
        actor.cfg.actor.sft_micro_batch_size = 7
        with self.assertRaisesRegex(ValueError, "divisible"):
            _sft_steps_per_optimizer_step(actor.cfg.actor, 2)

    def test_selective_sync_matches_full_bf16_load(self):
        import asyncio
        import copy

        from rlinf.hybrid_engines.weight_syncer.bucket_syncer import BucketWeightSyncer
        from rlinf.utils.utils import collect_param_names_need_sync

        actor = torch.nn.Module()
        actor.backbone = torch.nn.Linear(3, 4).requires_grad_(False)
        actor.action_head = torch.nn.Linear(4, 2)
        actor.value_head = torch.nn.Linear(4, 1)
        actor.register_buffer("counter", torch.tensor(5))
        actor.register_buffer("scratch", torch.zeros(1), persistent=False)
        rollout = copy.deepcopy(actor).bfloat16()
        with torch.no_grad():
            actor.action_head.weight.add_(0.0253)
            actor.value_head.bias.add_(0.197)
            actor.counter.add_(1)
        reference = copy.deepcopy(rollout)
        reference.load_state_dict(actor.state_dict())
        names = collect_param_names_need_sync(actor)
        state = actor.state_dict()
        self.assertEqual(
            set(names),
            {
                "action_head.weight",
                "action_head.bias",
                "value_head.weight",
                "value_head.bias",
                "counter",
            },
        )
        sync = BucketWeightSyncer(
            bucket_size=8, bucket_dtype="bf16", bucket_device="cpu"
        )
        queue = asyncio.Queue()

        async def transfer():
            await sync.init_sender(state, names, queue.put)
            await sync.sync(state, queue.put, version=3)
            return await sync.apply(rollout, queue.get)

        self.assertEqual(asyncio.run(transfer()), 3)
        for key, tensor in reference.state_dict().items():
            self.assertTrue(torch.equal(tensor, rollout.state_dict()[key]))

    def test_two_stage_oven_routing_and_persistent_resets(self):
        import asyncio

        from rlinf.utils.env_helpers import SmoothInterveneController
        from rlinf.workers.env.env_worker import EnvWorker

        barrier = threading.Barrier(2, timeout=3)

        class Pool:
            def __init__(self, stage):
                self.state = stage * 100
                self.boundaries = 0

            def obs(self):
                return {"states": torch.tensor([[self.state]])}

            def chunk_step(self, actions):
                barrier.wait()  # Fails if the two pools are stepped serially.
                assert actions.item() == self.state
                self.state += 1
                end = self.state == 1
                info = {"executed_mask": torch.ones(1, 1, dtype=torch.bool)}
                if end:
                    info.update(
                        final_observation=self.obs(), final_info={"episode": {}}
                    )
                    self.state = 10
                done = torch.tensor([[end]])
                return [self.obs()], done.float(), done, torch.zeros_like(done), [info]

            def update_reset_state_ids(self):
                self.boundaries += 1

        env = object.__new__(EnvWorker)
        env.cfg = OmegaConf.create(
            {
                "rollout": {"group_name": "rollout"},
                "env": {
                    "train": {
                        "env_type": "r2s2r_oven",
                        "subproc_workers": 2,
                        "auto_reset": True,
                        "video_cfg": {"save_video": False},
                    }
                },
            }
        )
        env.model_cfg = OmegaConf.create(
            {"model_type": "gr00t_n1d7", "num_action_chunks": 1, "action_dim": 1}
        )
        env.rollout_epoch = env.stage_num = env.n_train_chunk_steps = 2
        env.train_num_envs_per_stage = env.train_batch_size = 1
        env.env_list = [Pool(stage) for stage in range(2)]
        env.last_obs_list = [pool.obs() for pool in env.env_list]
        env.last_intervened_info_list = [(None, None)] * 2
        env._prefetched_train_bootstrap = None
        env._trajectory_step = env._rank = 0
        env._timer_metrics = {}
        env._accelerator_type = None
        env.env_decoupled_mode = env.use_external_reward_model = (
            env.enable_online_lerobot
        ) = False
        env.smooth_intervene = SmoothInterveneController(2, 1, 1, 1)
        requests = []
        actions = {}

        def send(*, data, tag, route_key, **kwargs):
            if not data.is_last:
                assert route_key not in actions
                actions[route_key] = data.obs["states"]
            requests.append((tag, route_key, data))

        env.send_to = send
        env.recv_from = lambda route_key, **kwargs: actions.pop(route_key)
        asyncio.run(
            EnvWorker._run_interact_once.__wrapped__(
                env, None, None, None, cooperative_yield=False
            )
        )
        self.assertFalse(actions)
        self.assertEqual([k for _, k, _ in requests], [0, 1] * 6)
        self.assertEqual(
            [d.obs["states"].item() for _, _, d in requests],
            [0, 100, 10, 101, 11, 102, 11, 102, 12, 103, 13, 104],
        )
        for i, (tag, stage, data) in enumerate(requests):
            epoch, chunk = divmod(i // 2, 3)
            self.assertEqual(tag, "policy_final" if chunk == 2 else "policy")
            if chunk:
                part = data.env_parts[0]
                key = part.sources[0].key
                self.assertEqual(
                    (key.epoch_id, key.stage_id, key.chunk_id),
                    (epoch, stage, chunk - 1),
                )
                self.assertEqual(part.initial_transition is not None, chunk == 1)
        self.assertEqual(requests[2][2].env_parts[0].next_obs["states"].item(), 1)
        self.assertEqual([pool.boundaries for pool in env.env_list], [2, 2])


if __name__ == "__main__":
    unittest.main()
