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

import rlinf.runners.embodied_runner as embodied_runner_mod
from rlinf.runners.embodied_runner import EmbodiedRunner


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

    def __init__(self):
        self.global_step = 0
        self.interact_steps = []

    def init_worker(self):
        return _StubHandle()

    def set_global_step(self, step):
        self.global_step = step
        return _StubHandle()

    def interact(self, **kwargs):
        self.interact_steps.append(self.global_step)
        return _StubHandle(
            result=[
                {
                    "num_trajectories": torch.tensor([1.0]),
                    "success_once": torch.tensor([1.0]),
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

    def __init__(self):
        self.global_step = 0
        self.loaded_checkpoints = []
        self.saved_checkpoints = []

    def init_worker(self):
        return _StubHandle()

    def load_checkpoint(self, path):
        self.loaded_checkpoints.append(path)
        return _StubHandle()

    def save_checkpoint(self, path, step):
        self.saved_checkpoints.append((path, step))
        deploy_dir = Path(path) / "deploy_gr00t"
        deploy_dir.mkdir(parents=True, exist_ok=True)
        (deploy_dir / ".export_complete").write_text(
            json.dumps({"export_id": f"stub-export-{uuid.uuid4().hex}", "n_tensors": 1})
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
    out_dir: Path, exp_name: str, step: int, export_id: str | None = None
) -> tuple[Path, str]:
    eid = export_id or f"export-{step}-{uuid.uuid4().hex}"
    ckpt_dir = out_dir / exp_name / "checkpoints" / f"global_step_{step}"
    deploy_dir = ckpt_dir / "actor" / "deploy_gr00t"
    deploy_dir.mkdir(parents=True, exist_ok=True)
    (deploy_dir / ".export_complete").write_text(
        json.dumps({"export_id": eid, "n_tensors": 1}) + "\n"
    )
    return ckpt_dir, eid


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
        resume_dir: Path | None = None,
        use_training_pipeline: bool = False,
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
                    "val_check_interval": -1,
                    "resume_dir": str(resume_dir) if resume_dir is not None else None,
                    "per_worker_log": False,
                    "fail_on_nonfinite_metrics": True,
                    "max_update_approx_kl": 0.025,
                    "max_update_clip_fraction": 0.20,
                    "zero_progress_block_steps": 50,
                    "hold_after_save_for_approval": True,
                    "approval_poll_interval_s": 0.02,
                    "logger": {
                        "log_path": str(tmp_path),
                        "experiment_name": exp_name,
                    },
                },
            }
        )
        env = _StubEnv()
        rollout = _StubRollout()
        actor = _StubActor()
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
            # Run update 100 (step index 99 -> global_step 100) so a NEW step-100 export is written.
            ckpt_99, _ = _make_complete_ckpt(tmp_path, "test_exp", 99)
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


if __name__ == "__main__":
    unittest.main()
