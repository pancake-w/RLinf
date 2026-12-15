# Copyright 2026 The RLinf Authors / r2s2r F4R Baseline.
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
"""Calibrated ManiSkill Oven RLinf environment for F4R Stage II PPO.

Implements docs/design/f4r-oven-baseline-reproduction-20261209.md §5 M3:
  - Wraps ``num_envs`` calibrated r2s2r ``SimTwinEnv`` lanes using the identical
    ``FailureDRSampler`` + ``sample_and_apply_valid_start`` + live PhysX + visual DR
    distribution as live R0 validation and MimicGen Stage I generation.
  - Consumes ``physical_v2`` [B, K, 7] actions matching ``serve_groot.py`` / ``GrootSource``
    tick-for-tick (base-frame dp in metres, tool-frame drotvec in radians, jaw = a[6] > 0.5).
  - Emits sparse terminal reward 1.0 ONLY on the exact first tick of Table I stable
    terminal success (``res.reason[0] == "success"`` & ``task_success`` & ``door_rad < 0.10``),
    NEVER latched M5 milestones, and masks post-terminal slots inside a chunk.
  - Preserves active in-progress episodes seamlessly across 288-tick PPO update boundaries
    (``auto_reset=True``), tracking ``cross_boundary_successes`` explicitly.
  - Renders dual 480x640 RGB views only at reset & chunk boundaries by default (16x faster),
    with ``render_every_substep=True`` available for bit-exact equivalence verification.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import os
import select
import socket
import sys
import tempfile
import threading
import time
import traceback
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional, Union

import gymnasium as gym
import numpy as np
import torch

from rlinf.utils.logging import get_logger

__all__ = ["R2S2ROvenEnv"]

logger = get_logger()

DEFAULT_OVEN_PROMPT = (
    "Place the sausage in the bowl, put the bowl inside the oven, and close the oven door."
)


def _ensure_r2s2r_on_path(r2s2r_root: str | None) -> Path:
    if r2s2r_root:
        root = Path(r2s2r_root).expanduser().resolve()
    else:
        root = Path("/home/weibingwen/Documents/r2s2r/.worktrees/f4r-oven-baseline")
        if not root.is_dir():
            root = Path("/home/weibingwen/Documents/r2s2r")
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return root


def _to_hwc_u8(arr: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    a = np.asarray(arr)
    if a.ndim == 4:
        a = a[0]
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


@contextmanager
def _pushd(target: Path):
    prev = Path.cwd()
    os.chdir(target)
    try:
        yield
    finally:
        os.chdir(prev)


def _to_plain_cfg(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return dict(cfg)
    try:
        from omegaconf import OmegaConf

        return dict(OmegaConf.to_container(cfg, resolve=True))
    except Exception:
        return {k: cfg[k] for k in cfg.keys()}


_RGB_KEYS = ("main_images", "wrist_images")
_RGB_SHAPE = (480, 640, 3)

# Stages in one EnvWorker keep the file alive until the last pool closes.
_RENDER_LOCKS = weakref.WeakValueDictionary()


def _shared_render_lock(device):
    key = (os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES"), str(device))
    lock = _RENDER_LOCKS.get(key)
    if lock is None:
        lock = tempfile.NamedTemporaryFile(dir="/tmp", prefix=f"rlinf-oven-{key[0]}-")
        _RENDER_LOCKS[key] = lock
    return lock


def _rgb_slots(buffer: Any) -> np.ndarray:
    """View anonymous shared storage as [current/final, camera, lane, H, W, C]."""
    return np.frombuffer(buffer, dtype=np.uint8).reshape(2, 2, -1, *_RGB_SHAPE)


def _obs_to_np(
    obs: dict[str, Any],
    *,
    drop_blank_images: bool = False,
    rgb_slot: np.ndarray | None = None,
) -> dict[str, Any]:
    if drop_blank_images:
        return {
            "_blank": True,
            "states": obs["states"].numpy(),
            "task_descriptions": list(obs["task_descriptions"]),
        }
    out = {
        "states": obs["states"].numpy(),
        "task_descriptions": list(obs["task_descriptions"]),
    }
    for i, key in enumerate(_RGB_KEYS):
        frame = obs[key].numpy()
        if rgb_slot is None:
            out[key] = frame
        else:
            if frame.shape != rgb_slot[i].shape:
                raise ValueError(
                    f"Expected {key} shape {rgb_slot[i].shape}, got {frame.shape}"
                )
            np.copyto(rgb_slot[i], frame, casting="no")
    return out


def _attach_rgb(obs: dict[str, Any], info: dict[str, Any], buffer: Any) -> None:
    # One in-flight command per worker. Only the parent concatenation may
    # borrow these views, since the next command overwrites both slots.
    slots = _rgb_slots(buffer)
    obs.update(zip(_RGB_KEYS, slots[0]))
    if "final_observation" in info:
        info["final_observation"].update(zip(_RGB_KEYS, slots[1]))


def _info_to_np(
    info: dict[str, Any], *, final_rgb: np.ndarray | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "success": info["success"].numpy(),
        "episode": {k: v.numpy() for k, v in info["episode"].items()},
    }
    if "executed_mask" in info:
        out["executed_mask"] = info["executed_mask"].numpy()
    if "final_observation" in info:
        out["final_observation"] = _obs_to_np(
            info["final_observation"], rgb_slot=final_rgb
        )
    if "final_info" in info:
        out["final_info"] = _info_to_np(info["final_info"])
    for flag in ("_final_observation", "_final_info", "_elapsed_steps"):
        if flag in info:
            out[flag] = info[flag].numpy()
    return out


def _oven_subproc_worker(
    conn,
    cfg_dict: dict[str, Any],
    num_envs: int,
    seed_offset: int,
    total_num_processes: int,
    record_metrics: bool,
    lane_idx_offset: int,
    rgb_buffer: Any = None,
    render_lock_path: str | None = None,
) -> None:
    env = None
    try:
        current_rgb, final_rgb = (
            _rgb_slots(rgb_buffer) if rgb_buffer is not None else (None, None)
        )
        cfg_child = dict(cfg_dict)
        cfg_child["subproc_workers"] = 1
        env = R2S2ROvenEnv(
            cfg_child,
            num_envs=num_envs,
            seed_offset=seed_offset,
            total_num_processes=total_num_processes,
            worker_info=None,
            record_metrics=record_metrics,
            _lane_idx_offset=lane_idx_offset,
        )
        env._render_lock_path = render_lock_path
        conn.send(("ready", None))
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                seed, options = payload
                obs, info = env.reset(seed=seed, options=options)
                conn.send(
                    (
                        "ok",
                        (
                            _obs_to_np(obs, rgb_slot=current_rgb),
                            _info_to_np(info),
                            env._lane_elapsed.numpy().copy(),
                        ),
                    )
                )
            elif cmd in ("chunk_step", "chunk_step_final"):
                obs_list, rew, terms, truncs, infos_list = env.chunk_step(
                    payload, final_only=cmd == "chunk_step_final"
                )
                compact_obs = [
                    _obs_to_np(
                        o,
                        drop_blank_images=not env.render_every_substep
                        and idx < len(obs_list) - 1,
                        rgb_slot=current_rgb if idx == len(obs_list) - 1 else None,
                    )
                    for idx, o in enumerate(obs_list)
                ]
                compact_infos = [
                    _info_to_np(inf, final_rgb=final_rgb) for inf in infos_list
                ]
                stats = (
                    env.total_completed_episodes,
                    env.total_success_episodes,
                    env.cross_boundary_successes,
                    env.total_physics_steps,
                    env._lane_elapsed.numpy().copy(),
                )
                conn.send(
                    (
                        "ok",
                        (
                            compact_obs,
                            rew.numpy(),
                            terms.numpy(),
                            truncs.numpy(),
                            compact_infos,
                            stats,
                        ),
                    )
                )
            elif cmd == "update_reset_state_ids":
                env.update_reset_state_ids()
                conn.send(("ok", None))
            elif cmd == "close":
                conn.send(("ok", None))
                break
            else:
                raise ValueError(f"Unknown subproc command: {cmd!r}")
    except BaseException:
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


def _concat_obs_np(obs_parts: list[dict[str, Any]]) -> dict[str, Any]:
    states = torch.from_numpy(np.concatenate([p["states"] for p in obs_parts]))
    out = {
        "states": states,
        "task_descriptions": [d for p in obs_parts for d in p["task_descriptions"]],
    }
    if all(p.get("_blank", False) for p in obs_parts):
        blank = torch.zeros((1, 1, 1, 1), dtype=torch.uint8).expand(
            len(states), *_RGB_SHAPE
        )
        out.update(main_images=blank, wrist_images=blank)
    else:
        # Always return private storage, including single-part and non-reset
        # lanes reused by final_observation. Consumers may retain these tensors.
        for key in _RGB_KEYS:
            frames = [
                np.broadcast_to(np.uint8(0), (len(p["states"]), *_RGB_SHAPE))
                if p.get("_blank", False)
                else p[key]
                for p in obs_parts
            ]
            out[key] = torch.from_numpy(np.concatenate(frames))
    return out


def _concat_info_np(
    info_parts: list[dict[str, Any]],
    *,
    obs_parts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "success": torch.from_numpy(np.concatenate([p["success"] for p in info_parts], axis=0)),
        "episode": {
            k: torch.from_numpy(np.concatenate([p["episode"][k] for p in info_parts], axis=0))
            for k in info_parts[0]["episode"].keys()
        },
    }
    if all("executed_mask" in p for p in info_parts):
        out["executed_mask"] = torch.from_numpy(
            np.concatenate([p["executed_mask"] for p in info_parts], axis=0)
        )
    if any("final_observation" in p for p in info_parts):
        assert obs_parts is not None
        fobs_parts = [
            p["final_observation"] if "final_observation" in p else obs_parts[idx]
            for idx, p in enumerate(info_parts)
        ]
        finfo_parts = [
            p["final_info"] if "final_info" in p else p
            for p in info_parts
        ]
        out["final_observation"] = _concat_obs_np(fobs_parts)
        out["final_info"] = _concat_info_np(finfo_parts)
        for flag in ("_final_observation", "_final_info", "_elapsed_steps"):
            flag_parts = [
                p[flag]
                if flag in p
                else np.zeros((p["success"].shape[0],), dtype=bool)
                for p in info_parts
            ]
            out[flag] = torch.from_numpy(np.concatenate(flag_parts, axis=0))
    return out


class R2S2ROvenEnv(gym.Env):
    """Vectorized calibrated ManiSkill Oven wrapper for RLinf Stage II PPO."""

    _render_lock_path: str | None = None

    def __init__(
        self,
        cfg,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info,
        record_metrics: bool = True,
        _lane_idx_offset: int = 0,
    ):
        self.cfg = cfg
        self._num_envs = int(num_envs)
        self._lane_idx_offset = int(_lane_idx_offset)
        self.seed = int(cfg.get("seed", 0)) + int(seed_offset)
        self.total_num_processes = int(total_num_processes)
        self.worker_info = worker_info
        self.record_metrics = bool(record_metrics)
        self.auto_reset = bool(cfg.get("auto_reset", True))
        self.ignore_terminations = bool(cfg.get("ignore_terminations", False))
        self.max_episode_steps = int(cfg.get("max_episode_steps", 1200))
        self.render_every_substep = bool(cfg.get("render_every_substep", False))
        self.headless_physics_only = bool(cfg.get("headless_physics_only", False))
        self.gpu_review_postprocess = bool(cfg.get("gpu_review_postprocess", False))
        self.batched_render = bool(cfg.get("batched_render", False))
        self.samples_per_pixel = int(cfg.get("samples_per_pixel", 16))
        self.task_prompt = str(cfg.get("task_prompt", DEFAULT_OVEN_PROMPT))
        self.video_cfg = cfg.get("video_cfg", {"save_video": False})
        self._is_start = True

        self._device = torch.device("cpu")
        self._lane_elapsed = torch.zeros(self._num_envs, dtype=torch.int64)
        self.total_completed_episodes = 0
        self.total_success_episodes = 0
        self.cross_boundary_successes = 0
        self.total_physics_steps = 0

        self.subproc_workers = max(1, min(int(cfg.get("subproc_workers", 1)), self._num_envs))
        self._subproc_timeout_s = float(cfg.get("subproc_timeout_s", 180.0))
        self._subproc_init_timeout_s = float(cfg.get("subproc_init_timeout_s", 300.0))
        self._worker_procs: list[Any] = []
        self._worker_conns: list[Any] = []
        self._worker_slices: list[tuple[int, int]] = []
        self._worker_rgb: list[Any] = []
        self.envs: list[Any] = []
        self.nominal_cams: list[dict[str, Any] | None] = []
        self.active_visual_augs: list[dict[str, Any]] = []

        if self.subproc_workers > 1:
            cfg_plain = _to_plain_cfg(cfg)
            render_lock_path = None
            if cfg.get("serialize_subproc_render", False):
                self._render_lock_file = _shared_render_lock(cfg.get("device"))
                render_lock_path = self._render_lock_file.name
            ctx = mp.get_context("spawn")
            base_n = self._num_envs // self.subproc_workers
            rem = self._num_envs % self.subproc_workers
            cursor = 0
            try:
                for w_idx in range(self.subproc_workers):
                    cnt = base_n + (1 if w_idx < rem else 0)
                    start = cursor
                    cursor += cnt
                    # RawArray is backed by an unlinked mmap. No named segment
                    # survives a crash, even if a worker exits without finally.
                    rgb_buffer = None
                    if cfg.get("subproc_shared_rgb", False):
                        rgb_buffer = ctx.RawArray(
                            "B", 4 * cnt * int(np.prod(_RGB_SHAPE))
                        )
                        self._worker_rgb.append(rgb_buffer)
                    parent_conn, child_conn = ctx.Pipe(duplex=True)
                    proc = ctx.Process(
                        target=_oven_subproc_worker,
                        args=(
                            child_conn,
                            cfg_plain,
                            cnt,
                            int(seed_offset),
                            int(total_num_processes),
                            bool(record_metrics),
                            int(self._lane_idx_offset + start),
                            rgb_buffer,
                            render_lock_path,
                        ),
                        daemon=True,
                    )
                    try:
                        proc.start()
                    except BaseException:
                        parent_conn.close()
                        child_conn.close()
                        raise
                    child_conn.close()
                    self._worker_procs.append(proc)
                    self._worker_conns.append(parent_conn)
                    self._worker_slices.append((start, start + cnt))
                replies = self._exchange_with_workers(
                    "ready", None, timeout_s=self._subproc_init_timeout_s
                )
                for w_idx, (status, payload) in enumerate(replies):
                    if status != "ready":
                        raise RuntimeError(
                            f"R2S2ROvenEnv subproc worker {w_idx} failed to initialize:\n{payload}"
                        )
            except BaseException:
                if self._worker_conns or self._worker_procs:
                    self.close()
                self._worker_rgb = []
                raise
            return

        self.r2s2r_root = _ensure_r2s2r_on_path(cfg.get("r2s2r_root", None))
        recipe_rel = cfg.get("recipe_path", "configs/learn/oven_full_oneshot32_cal.json")
        recipe_path = Path(recipe_rel)
        if not recipe_path.is_absolute():
            recipe_path = self.r2s2r_root / recipe_path
        self.recipe = json.loads(recipe_path.read_text())

        manifest_path = cfg.get("failure_manifest_path", None)
        self.sampler = None
        if manifest_path:
            from r2s2r.learn.f4r.failure_dr import FailureDRSampler

            self.sampler = FailureDRSampler.from_file(Path(manifest_path))

        for _ in range(self._num_envs):
            env_i = self._create_single_env()
            self.envs.append(env_i)
            if not self.headless_physics_only:
                from r2s2r.learn.f4r.failure_dr import capture_nominal_camera_state

                self.nominal_cams.append(capture_nominal_camera_state(env_i))
            else:
                self.nominal_cams.append(None)
            self.active_visual_augs.append({"mode": "nominal"})

        self._lane_draw_counter = [0] * self._num_envs
        self._lane_returns = torch.zeros(self._num_envs, dtype=torch.float32)
        self._lane_success_once = torch.zeros(self._num_envs, dtype=torch.bool)
        self._lane_crossed_boundary = [False] * self._num_envs
        self._lane_cross_boundary_success = torch.zeros(self._num_envs, dtype=torch.bool)

    def _create_single_env(self):
        with _pushd(self.r2s2r_root):
            if self.headless_physics_only:
                analysis_dir = str(self.r2s2r_root / "scripts" / "analysis")
                if analysis_dir not in sys.path:
                    sys.path.insert(0, analysis_dir)
                import restore_oven_owner_marks as rom

                env = rom.make_headless()
                env.reset(seed=self.seed)
                return env

            from r2s2r.learn.agent_teacher.bootstrap import make_env

            env = make_env(
                self.recipe,
                render=True,
                num_envs=1,
                samples_per_pixel=self.samples_per_pixel,
                horizon_steps=self.max_episode_steps,
            )
            if hasattr(env, "base"):
                env.base.gpu_review_postprocess = self.gpu_review_postprocess
            env.reset(seed=self.seed, discard_observation=True)
            return env

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def elapsed_steps(self) -> torch.Tensor:
        return self._lane_elapsed

    @property
    def is_start(self) -> bool:
        return self._is_start

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._is_start = bool(value)

    @staticmethod
    def _wake_parent_conns(conns: list[Any]) -> None:
        """Unblock a caller stuck inside ``send()``/``recv()`` without closing its FD."""
        for conn in conns:
            try:
                fd = conn.fileno()
            except Exception:
                continue
            if fd is None or fd < 0:
                continue
            try:
                dup_sock = socket.fromfd(fd, socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    dup_sock.shutdown(socket.SHUT_RDWR)
                finally:
                    dup_sock.close()
            except Exception:
                pass

    def _clear_worker_pool(self) -> None:
        self._worker_conns.clear()
        self._worker_procs.clear()
        self._worker_slices.clear()
        self._worker_rgb = []
        self._render_lock_file = None

    def _force_kill_workers(
        self, *, close_conns: bool = True, grace_s: float = 2.0
    ) -> list[int]:
        """Skip graceful handshake; TERM all workers -> shared grace -> KILL survivors."""
        procs = list(self._worker_procs)
        conns = list(self._worker_conns)

        for proc in procs:
            try:
                if proc.is_alive():
                    proc.terminate()
            except Exception:
                pass

        grace_deadline = time.monotonic() + max(0.0, float(grace_s))
        while time.monotonic() < grace_deadline:
            if not any(proc.is_alive() for proc in procs):
                break
            time.sleep(0.05)

        for proc in procs:
            try:
                if proc.is_alive():
                    proc.kill()
            except Exception:
                pass

        join_deadline = time.monotonic() + 2.0
        for proc in procs:
            try:
                rem = max(0.05, join_deadline - time.monotonic())
                proc.join(timeout=min(1.0, rem))
            except Exception:
                pass

        survivors = [
            int(proc.pid)
            for proc in procs
            if proc.is_alive() and proc.pid is not None
        ]
        self._wake_parent_conns(conns)

        if close_conns:
            for conn in conns:
                try:
                    conn.close()
                except Exception:
                    pass
            self._clear_worker_pool()
        return survivors

    def _exchange_with_workers(
        self,
        op: str,
        cmds: list[tuple[str, Any]] | None,
        *,
        timeout_s: float,
    ) -> list[tuple[str, Any]]:
        """Run a complete dispatch + readiness-order receive exchange under one monotonic watchdog.

        An independent ``threading.Timer`` bounds the entire operation (including
        blocked ``send()`` or mid-frame stalled ``recv()`` calls where ``poll()``
        already returned True). On expiration, logs ``SAPIEN_SUBPROC_TIMEOUT``
        BEFORE teardown, escalates TERM -> shared 2s grace -> KILL, wakes blocked
        parent pipes, and raises ``TimeoutError``.
        """
        conns = list(self._worker_conns)
        if not conns:
            raise RuntimeError(
                f"R2S2ROvenEnv subproc workers are not active during op={op}"
            )
        n_workers = len(conns)
        if cmds is not None and len(cmds) != n_workers:
            raise ValueError(
                f"Expected {n_workers} worker commands for op={op}, got {len(cmds)}"
            )

        effective_timeout = max(0.05, float(timeout_s))
        t0 = time.monotonic()
        deadline = t0 + effective_timeout
        worker_pids = [proc.pid for proc in self._worker_procs]

        state_lock = threading.Lock()
        completed_event = threading.Event()
        timed_out_event = threading.Event()
        teardown_done = threading.Event()
        pending_workers: set[int] = set(range(n_workers))
        timeout_info: dict[str, Any] = {}

        def _on_timeout() -> None:
            with state_lock:
                if completed_event.is_set():
                    return
                timed_out_event.set()
                pending_idx = sorted(pending_workers)
            elapsed = time.monotonic() - t0
            pending_desc = [
                f"w{idx}(pid={worker_pids[idx] if idx < len(worker_pids) else None})"
                for idx in pending_idx
            ]
            all_desc = [f"w{idx}(pid={pid})" for idx, pid in enumerate(worker_pids)]
            pre_msg = (
                f"SAPIEN_SUBPROC_TIMEOUT op={op} elapsed_s={elapsed:.2f} "
                f"timeout_s={effective_timeout:.2f} "
                f"pending=[{', '.join(pending_desc)}] "
                f"all_workers=[{', '.join(all_desc)}]"
            )
            logger.error(pre_msg)
            survivors = self._force_kill_workers(close_conns=False, grace_s=2.0)
            if survivors:
                surv_msg = (
                    f"SAPIEN_SUBPROC_SURVIVORS op={op} surviving_pids={survivors} "
                    "(relaunch must remain blocked while surviving PIDs own the GPU)"
                )
                logger.error(surv_msg)
                timeout_info["msg"] = f"{pre_msg}; surviving_pids={survivors}"
            else:
                timeout_info["msg"] = pre_msg
            teardown_done.set()

        watchdog = threading.Timer(effective_timeout, _on_timeout)
        watchdog.daemon = True
        watchdog.start()

        conn_to_idx = {conn: idx for idx, conn in enumerate(conns)}
        results: list[tuple[str, Any] | None] = [None] * n_workers
        caught_exc: BaseException | None = None
        try:
            if cmds is not None:
                for conn, cmd in zip(conns, cmds):
                    if timed_out_event.is_set():
                        break
                    conn.send(cmd)

            remaining_conns = list(conns)
            while remaining_conns and not timed_out_event.is_set():
                rem_s = deadline - time.monotonic()
                if rem_s <= 0.0:
                    time.sleep(0.02)
                    continue
                ready = mp_conn.wait(
                    remaining_conns, timeout=min(0.25, max(0.01, rem_s))
                )
                for r_conn in ready:
                    if timed_out_event.is_set():
                        break
                    w_idx = conn_to_idx[r_conn]
                    reply = r_conn.recv()
                    if reply[0] == "err":
                        raise RuntimeError(
                            f"R2S2ROvenEnv worker {w_idx} failed during {op}:\n{reply[1]}"
                        )
                    results[w_idx] = reply
                    remaining_conns.remove(r_conn)
                    with state_lock:
                        pending_workers.discard(w_idx)
        except BaseException as exc:
            caught_exc = exc
        finally:
            with state_lock:
                if not timed_out_event.is_set():
                    completed_event.set()
            watchdog.cancel()

        if timed_out_event.is_set():
            teardown_done.wait(timeout=15.0)
            for conn in conns:
                try:
                    conn.close()
                except Exception:
                    pass
            self._clear_worker_pool()
            raise TimeoutError(
                timeout_info.get(
                    "msg",
                    f"SAPIEN_SUBPROC_TIMEOUT op={op} timeout_s={effective_timeout:.2f}",
                )
            ) from None

        if caught_exc is not None:
            survivors = self._force_kill_workers()
            if survivors:
                logger.error(
                    f"SAPIEN_SUBPROC_SURVIVORS op={op} surviving_pids={survivors}"
                )
            raise caught_exc

        assert all(item is not None for item in results)
        return results  # type: ignore[return-value]

    def update_reset_state_ids(self) -> None:
        """Called by RLinf env_worker.finish_rollout() at each PPO update boundary.

        Marks all currently active (in-progress) lanes as having crossed an update
        boundary without resetting them, so ~400-tick Oven episodes complete across
        288-tick update boundaries cleanly.
        """
        if self._worker_conns:
            cmds = [("update_reset_state_ids", None)] * len(self._worker_conns)
            replies = self._exchange_with_workers(
                "update_reset_state_ids", cmds, timeout_s=self._subproc_timeout_s
            )
            for w_idx, (status, payload) in enumerate(replies):
                if status != "ok":
                    raise RuntimeError(
                        f"R2S2ROvenEnv subproc worker {w_idx} error in update_reset_state_ids:\n{payload}"
                    )
            return
        for i in range(self._num_envs):
            if int(self._lane_elapsed[i].item()) > 0:
                self._lane_crossed_boundary[i] = True

    def _reset_lane(self, lane_idx: int, *, explicit_seed: int | None = None) -> None:
        env_i = self.envs[lane_idx]
        draw_k = self._lane_draw_counter[lane_idx]
        self._lane_draw_counter[lane_idx] = draw_k + 1
        lane_global = self._lane_idx_offset + lane_idx
        # Deterministic uint32 seed valid for NumPy RandomState in ManiSkill reset().
        draw_global = int((self.seed * 100003 + lane_global * 997 + draw_k) & 0x7FFFFFFF)

        if self.sampler is not None:
            from r2s2r.learn.f4r.failure_dr import (
                apply_visual_camera_dr,
                sample_and_apply_valid_start,
            )

            slot, scene_seed = self.sampler.select_slot_and_seed(
                draw_k, seed_base=int(self.seed + lane_global * 10007)
            )
            if explicit_seed is not None:
                scene_seed = int(explicit_seed)
            sample, _, _ = sample_and_apply_valid_start(
                env_i, slot, scene_seed, settle_ticks=4, discard_observation=True
            )
            self.active_visual_augs[lane_idx] = sample.visual_aug
            if self.nominal_cams[lane_idx] is not None:
                apply_visual_camera_dr(env_i, self.nominal_cams[lane_idx], sample.visual_aug)
        else:
            env_i.reset(
                seed=int(explicit_seed if explicit_seed is not None else draw_global),
                discard_observation=True,
            )
            self.active_visual_augs[lane_idx] = {"mode": "nominal"}

        self._lane_elapsed[lane_idx] = 0
        self._lane_returns[lane_idx] = 0.0
        self._lane_success_once[lane_idx] = False
        self._lane_crossed_boundary[lane_idx] = False
        self._lane_cross_boundary_success[lane_idx] = False

    @contextmanager
    def _render_guard(self):
        if self._render_lock_path is None:
            yield
            return
        import fcntl

        # flock requires a separate open file description in each child.
        with open(self._render_lock_path, "rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _observe_lane(self, lane_idx: int, *, render_images: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from r2s2r.record.observation import eef_states

        env_i = self.envs[lane_idx]
        # eef_states returns 8-dim [x, y, z, roll, pitch, yaw, gripper_norm, gripper_width_m];
        # GR00T consumes the first 7 slices matching r2s2r.data.convention.groot_observation.
        state7 = np.asarray(eef_states(env_i.agent)[0], dtype=np.float32).reshape(-1)[:7].copy()
        if not render_images or self.headless_physics_only:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            return blank, blank, state7

        with self._render_guard():
            imgs = env_i.render_images()
        aug = self.active_visual_augs[lane_idx]
        if aug.get("mode", "nominal") != "nominal":
            from r2s2r.learn.f4r.failure_dr import apply_photometric_dr

            imgs = apply_photometric_dr(imgs, aug)
        third = _to_hwc_u8(imgs["image"])
        wrist = _to_hwc_u8(imgs["wrist_image"])
        return third, wrist, state7

    def _can_batch_capture_lanes(self, lane_indices: list[int]) -> bool:
        if (
            not self.batched_render
            or self.headless_physics_only
            or len(lane_indices) <= 1
        ):
            return False
        from r2s2r.twin.render.mesh import MeshRenderer

        for lane_i in lane_indices:
            env_i = self.envs[lane_i]
            if (
                not isinstance(env_i.renderer, MeshRenderer)
                or not getattr(env_i, "render_enabled", False)
                or getattr(getattr(env_i, "workcell", None), "appearance", None)
                != "mesh"
                or not hasattr(getattr(env_i, "base", None), "capture_review_cameras")
                or not hasattr(
                    getattr(env_i, "base", None), "readback_review_cameras_gpu"
                )
            ):
                return False
        return True

    def _render_lanes(self, lane_indices: list[int]):
        # Phase 1: submit every lane's RT camera captures asynchronously before
        # any blocking GPU readback so SAPIEN overlaps ray tracing across lanes.
        for lane_i in lane_indices:
            self.envs[lane_i].base.capture_review_cameras()

        # Phase 2: queue GPU float64 post-processing (base ACES->uint8 + backdrop/plate
        # + subclass wrist luma->uint8) for every lane before host readback.
        gpu_frames_per_lane = [
            self.envs[lane_i].base.readback_review_cameras_gpu()
            for lane_i in lane_indices
        ]

        # One host synchronization for the compact uint8 batch. Preserve each
        # lane's camera mapping and photometric parameters after readback.
        views = []
        for lane_i, frames in zip(lane_indices, gpu_frames_per_lane):
            cameras = self.envs[lane_i].workcell.observation.cameras
            views.append((frames[cameras["image"]], frames[cameras["wrist_image"]]))
        if all(torch.is_tensor(frame) for pair in views for frame in pair):
            packed = (
                torch.stack([frame for pair in views for frame in pair]).cpu().numpy()
            )
            views = list(zip(packed[::2], packed[1::2]))
        return views

    def _observe_lanes(
        self, lane_indices: list[int], *, render_images: bool = True
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not lane_indices:
            return []
        if not render_images or not self._can_batch_capture_lanes(lane_indices):
            return [
                self._observe_lane(lane_i, render_images=render_images)
                for lane_i in lane_indices
            ]

        from r2s2r.record.observation import eef_states

        with self._render_guard():
            views = self._render_lanes(lane_indices)
        results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        apply_photo = None
        for lane_i, (third_view, wrist_view) in zip(lane_indices, views):
            env_i = self.envs[lane_i]
            imgs = {"image": third_view, "wrist_image": wrist_view}
            aug = self.active_visual_augs[lane_i]
            if aug.get("mode", "nominal") != "nominal":
                if apply_photo is None:
                    from r2s2r.learn.f4r.failure_dr import (
                        apply_photometric_dr as apply_photo,
                    )

                imgs = apply_photo(imgs, aug)
            third = _to_hwc_u8(imgs["image"])
            wrist = _to_hwc_u8(imgs["wrist_image"])
            state7 = np.asarray(eef_states(env_i.agent)[0], dtype=np.float32).reshape(-1)[:7].copy()
            results.append((third, wrist, state7))
        return results

    def _pack_obs(self, *, render_images: bool = True) -> dict[str, Any]:
        if not render_images:
            from r2s2r.record.observation import eef_states

            states = [
                np.asarray(eef_states(self.envs[i].agent)[0], dtype=np.float32).reshape(-1)[:7].copy()
                for i in range(self._num_envs)
            ]
            # Zero-allocation broadcast views for non-rendered intermediate ticks
            # (never used for obs_list[-1], which always passes render_images=True).
            blank = torch.zeros((1, 1, 1, 1), dtype=torch.uint8).expand(
                self._num_envs, 480, 640, 3
            )
            return {
                "main_images": blank,
                "wrist_images": blank,
                "states": torch.from_numpy(np.stack(states, axis=0)),
                "task_descriptions": [self.task_prompt] * self._num_envs,
            }

        lane_obs = self._observe_lanes(list(range(self._num_envs)), render_images=True)
        mains = [m for m, _, _ in lane_obs]
        wrists = [w for _, w, _ in lane_obs]
        states = [s for _, _, s in lane_obs]
        return {
            "main_images": torch.from_numpy(np.stack(mains, axis=0)),
            "wrist_images": torch.from_numpy(np.stack(wrists, axis=0)),
            "states": torch.from_numpy(np.stack(states, axis=0)),
            "task_descriptions": [self.task_prompt] * self._num_envs,
        }

    def reset(
        self,
        *,
        seed: Optional[Union[int, list[int]]] = None,
        options: Optional[dict] = None,
    ):
        if self._worker_conns:
            idx_list = None
            if isinstance(options, dict) and "env_idx" in options:
                idx_raw = options["env_idx"]
                idx_list = [int(i) for i in (idx_raw.tolist() if isinstance(idx_raw, torch.Tensor) else list(idx_raw))]
            cmds: list[tuple[str, Any]] = []
            for w_idx, (start, end) in enumerate(self._worker_slices):
                if idx_list is not None:
                    local_lanes: list[int] = []
                    local_seeds: list[int | None] = []
                    for k, gi in enumerate(idx_list):
                        if start <= gi < end:
                            local_lanes.append(gi - start)
                            if isinstance(seed, list):
                                s_k = seed[k] if k < len(seed) else None
                                local_seeds.append(int(s_k) if s_k is not None else None)
                    if isinstance(seed, list):
                        w_seed: Any = local_seeds
                    elif isinstance(seed, int):
                        w_seed = int(seed) + start
                    else:
                        w_seed = None
                    w_opts = {"env_idx": local_lanes}
                else:
                    if isinstance(seed, list):
                        w_seed = [int(s) if s is not None else None for s in seed[start:end]]
                    elif isinstance(seed, int):
                        w_seed = int(seed) + start
                    else:
                        w_seed = None
                    w_opts = None
                cmds.append(("reset", (w_seed, w_opts)))

            replies = self._exchange_with_workers(
                "reset", cmds, timeout_s=self._subproc_timeout_s
            )
            obs_parts, info_parts, elapsed_parts = [], [], []
            for w_idx, (status, payload) in enumerate(replies):
                if status != "ok":
                    raise RuntimeError(
                        f"R2S2ROvenEnv subproc worker {w_idx} error in reset:\n{payload}"
                    )
                o_np, i_np, el_np = payload
                if self._worker_rgb:
                    _attach_rgb(o_np, i_np, self._worker_rgb[w_idx])
                obs_parts.append(o_np)
                info_parts.append(i_np)
                elapsed_parts.append(el_np)
            self._lane_elapsed = torch.from_numpy(np.concatenate(elapsed_parts, axis=0))
            return _concat_obs_np(obs_parts), _concat_info_np(info_parts)

        env_idx = None
        if isinstance(options, dict) and "env_idx" in options:
            idx_raw = options["env_idx"]
            env_idx = idx_raw.tolist() if isinstance(idx_raw, torch.Tensor) else list(idx_raw)

        lanes = list(range(self._num_envs)) if env_idx is None else [int(i) for i in env_idx]
        for k, lane_i in enumerate(lanes):
            lane_seed = None
            if isinstance(seed, list) and k < len(seed) and seed[k] is not None:
                lane_seed = int(seed[k])
            elif isinstance(seed, int):
                lane_seed = int(seed) + lane_i
            self._reset_lane(lane_i, explicit_seed=lane_seed)

        obs = self._pack_obs(render_images=True)
        infos = {
            "success": self._lane_success_once.clone(),
            "episode": {
                "success_once": self._lane_success_once.clone(),
                "return": self._lane_returns.clone(),
                "episode_len": self._lane_elapsed.clone(),
                "cross_boundary_success": self._lane_cross_boundary_success.clone(),
            },
        }
        return obs, infos

    def _step_lane_once(self, lane_idx: int, action7: np.ndarray) -> tuple[float, bool, bool, bool]:
        from r2s2r.control.controller import Command

        env_i = self.envs[lane_idx]
        a = np.asarray(action7, dtype=np.float32).reshape(7)
        dev = env_i.base.device
        cmd = Command(
            delta_p=torch.tensor(a[:3], dtype=torch.float32, device=dev).unsqueeze(0),
            delta_rotvec=torch.tensor(a[3:6], dtype=torch.float32, device=dev).unsqueeze(0),
            gripper_open=torch.tensor([bool(a[6] > 0.5)], dtype=torch.bool, device=dev),
        )
        res = env_i.step(cmd)
        self._lane_elapsed[lane_idx] += 1
        self.total_physics_steps += 1

        # Strictly Table I stable terminal success (NEVER latched M5!).
        # StepResult.success is the instantaneous task predicate at this pose.
        stable_success = (
            res.reason[0] == "success"
            and bool(res.success[0])
            and float(env_i.base.oven.get_qpos()[0, 0].item()) < 0.10
        )
        # Absorbing failures (e.g. object_off_table) and the finite-horizon 1,200-tick
        # deadline are terminal task failures (return 0.0, NO value bootstrap). Live
        # episodes split at the 288-tick rollout collection boundary remain dones=False
        # so RLinf bootstraps V(s_288) cleanly.
        absorbing_failure = (not stable_success) and bool(res.done[0]) and (res.reason[0] != "success")
        horizon_failure = (not stable_success) and (int(self._lane_elapsed[lane_idx].item()) >= self.max_episode_steps)
        terminated = stable_success or absorbing_failure or horizon_failure
        truncated = False
        reward = 1.0 if stable_success else 0.0
        if stable_success:
            self._lane_success_once[lane_idx] = True
        self._lane_returns[lane_idx] += reward
        return reward, terminated, truncated, stable_success

    def chunk_step(
        self,
        chunk_actions: Union[torch.Tensor, np.ndarray],
        *,
        final_only: bool = False,
    ):
        """Execute [num_envs, K, 7] actions and mask all post-terminal slots.

        With final_only, emit just the last observation and info. Rewards,
        termination and execution masks always cover all K ticks.
        """
        if isinstance(chunk_actions, torch.Tensor):
            actions_np = chunk_actions.detach().cpu().float().numpy()
        else:
            actions_np = np.asarray(chunk_actions, dtype=np.float32)
        if actions_np.ndim != 3 or actions_np.shape[0] != self._num_envs or actions_np.shape[2] != 7:
            raise ValueError(
                f"Expected chunk_actions shape [{self._num_envs}, K, 7], got {actions_np.shape}"
            )
        if self._worker_conns:
            command = "chunk_step_final" if final_only else "chunk_step"
            cmds = [
                (command, np.ascontiguousarray(actions_np[start:end]))
                for start, end in self._worker_slices
            ]
            replies = self._exchange_with_workers(
                "chunk_step", cmds, timeout_s=self._subproc_timeout_s
            )
            w_results = []
            for w_idx, (status, payload) in enumerate(replies):
                if status != "ok":
                    raise RuntimeError(
                        f"R2S2ROvenEnv subproc worker {w_idx} error in chunk_step:\n{payload}"
                    )
                if self._worker_rgb:
                    _attach_rgb(payload[0][-1], payload[4][-1], self._worker_rgb[w_idx])
                w_results.append(payload)

            chunk_size = len(w_results[0][0])
            obs_list = [
                _concat_obs_np([res[0][k] for res in w_results])
                for k in range(chunk_size)
            ]
            chunk_rewards = torch.from_numpy(np.concatenate([res[1] for res in w_results], axis=0))
            chunk_terminations = torch.from_numpy(np.concatenate([res[2] for res in w_results], axis=0))
            chunk_truncations = torch.from_numpy(np.concatenate([res[3] for res in w_results], axis=0))
            infos_list = [
                _concat_info_np(
                    [res[4][k] for res in w_results],
                    obs_parts=[res[0][k] for res in w_results] if k == chunk_size - 1 else None,
                )
                for k in range(chunk_size)
            ]
            self.total_completed_episodes = sum(int(res[5][0]) for res in w_results)
            self.total_success_episodes = sum(int(res[5][1]) for res in w_results)
            self.cross_boundary_successes = sum(int(res[5][2]) for res in w_results)
            self.total_physics_steps = sum(int(res[5][3]) for res in w_results)
            self._lane_elapsed = torch.from_numpy(
                np.concatenate([res[5][4] for res in w_results], axis=0)
            )
            return obs_list, chunk_rewards, chunk_terminations, chunk_truncations, infos_list

        chunk_size = int(actions_np.shape[1])

        chunk_rewards = torch.zeros((self._num_envs, chunk_size), dtype=torch.float32)
        raw_terms = torch.zeros((self._num_envs, chunk_size), dtype=torch.bool)
        raw_truncs = torch.zeros((self._num_envs, chunk_size), dtype=torch.bool)
        raw_success = torch.zeros((self._num_envs, chunk_size), dtype=torch.bool)
        executed_mask = torch.zeros((self._num_envs, chunk_size), dtype=torch.bool)
        lane_done = [False] * self._num_envs
        obs_list: list[dict[str, Any]] = []
        infos_list: list[dict[str, Any]] = []

        for k in range(chunk_size):
            for i in range(self._num_envs):
                if lane_done[i]:
                    # Mask post-terminal chunk slots: no physics step, zero reward, executed_mask=False.
                    continue
                executed_mask[i, k] = True
                rew, term, trunc, is_success = self._step_lane_once(i, actions_np[i, k])
                chunk_rewards[i, k] = rew
                raw_success[i, k] = is_success
                if term and (not self.ignore_terminations or not is_success):
                    raw_terms[i, k] = True
                    lane_done[i] = True
                elif trunc:
                    raw_truncs[i, k] = True
                    lane_done[i] = True

            is_last_substep = k == (chunk_size - 1)
            if final_only and not is_last_substep and not self.render_every_substep:
                continue
            need_render = self.render_every_substep or is_last_substep
            obs_k = self._pack_obs(render_images=need_render)
            if final_only and not is_last_substep:
                continue
            info_k = {
                "success": self._lane_success_once.clone(),
                "episode": {
                    "success_once": self._lane_success_once.clone(),
                    "return": self._lane_returns.clone(),
                    "episode_len": self._lane_elapsed.clone(),
                    "cross_boundary_success": self._lane_cross_boundary_success.clone(),
                },
            }
            obs_list.append(obs_k)
            infos_list.append(info_k)

        past_terms = raw_terms.any(dim=1)
        past_truncs = raw_truncs.any(dim=1)
        past_success = raw_success.any(dim=1)
        past_dones = torch.logical_or(past_terms, past_truncs)

        for i in range(self._num_envs):
            if bool(past_dones[i].item()):
                self.total_completed_episodes += 1
                if bool(past_success[i].item()):
                    self.total_success_episodes += 1
                    if self._lane_crossed_boundary[i]:
                        self.cross_boundary_successes += 1
                        self._lane_cross_boundary_success[i] = True
        infos_list[-1]["executed_mask"] = executed_mask
        infos_list[-1]["episode"]["cross_boundary_success"] = self._lane_cross_boundary_success.clone()

        if bool(past_dones.any().item()) and self.auto_reset:
            final_obs = obs_list[-1]
            final_info = {
                "success": self._lane_success_once.clone(),
                "executed_mask": executed_mask.clone(),
                "episode": {
                    "success_once": self._lane_success_once.clone(),
                    "return": self._lane_returns.clone(),
                    "episode_len": self._lane_elapsed.clone(),
                    "cross_boundary_success": self._lane_cross_boundary_success.clone(),
                },
            }
            done_indices = [i for i in range(self._num_envs) if bool(past_dones[i].item())]
            post_reset_obs = {
                k: (v.clone() if isinstance(v, torch.Tensor) else list(v))
                for k, v in obs_list[-1].items()
            }
            for lane_i in done_indices:
                self._reset_lane(lane_i)
            reset_obs = self._observe_lanes(done_indices, render_images=True)
            for lane_i, (m, w, s) in zip(done_indices, reset_obs):
                post_reset_obs["main_images"][lane_i] = torch.from_numpy(m)
                post_reset_obs["wrist_images"][lane_i] = torch.from_numpy(w)
                post_reset_obs["states"][lane_i] = torch.from_numpy(s)
            obs_list[-1] = post_reset_obs
            infos_list[-1]["final_observation"] = final_obs
            infos_list[-1]["final_info"] = final_info
            infos_list[-1]["_final_observation"] = past_dones.clone()
            infos_list[-1]["_final_info"] = past_dones.clone()
            infos_list[-1]["_elapsed_steps"] = past_dones.clone()

        chunk_terminations = torch.zeros_like(raw_terms)
        chunk_terminations[:, -1] = past_terms
        chunk_truncations = torch.zeros_like(raw_truncs)
        chunk_truncations[:, -1] = past_truncs
        return (
            obs_list,
            chunk_rewards,
            chunk_terminations,
            chunk_truncations,
            infos_list,
        )

    def close(self) -> None:
        if self._worker_conns or self._worker_procs:
            conns = list(self._worker_conns)
            procs = list(self._worker_procs)
            # Non-blocking, deadline-bounded graceful close handshake: never block in
            # conn.send() even if a peer stops reading AND another process holds an
            # extra duplicate of the peer FD open.
            send_deadline = time.monotonic() + 1.5
            send_timed_out = False
            for conn in conns:
                rem = send_deadline - time.monotonic()
                if rem <= 0.0:
                    send_timed_out = True
                    break
                fd = -1
                try:
                    fd = conn.fileno()
                except Exception:
                    fd = -1
                if fd >= 0:
                    try:
                        _, writable, _ = select.select([], [fd], [], rem)
                    except Exception:
                        writable = []
                    if not writable:
                        send_timed_out = True
                        break
                    prev_blocking = os.get_blocking(fd)
                    try:
                        os.set_blocking(fd, False)
                        conn.send(("close", None))
                    except BlockingIOError:
                        send_timed_out = True
                        break
                    except Exception:
                        pass
                    finally:
                        try:
                            os.set_blocking(fd, prev_blocking)
                        except Exception:
                            pass
                else:
                    try:
                        conn.send(("close", None))
                    except Exception:
                        pass

            if not send_timed_out:
                join_deadline = time.monotonic() + 3.5
                while time.monotonic() < join_deadline:
                    if not any(proc.is_alive() for proc in procs):
                        break
                    time.sleep(0.05)

            if send_timed_out or any(proc.is_alive() for proc in procs):
                survivors = self._force_kill_workers(close_conns=True, grace_s=2.0)
                if survivors:
                    surv_msg = (
                        f"SAPIEN_SUBPROC_SURVIVORS op=close surviving_pids={survivors} "
                        "(relaunch must remain blocked while surviving PIDs own the GPU)"
                    )
                    logger.error(surv_msg)
            else:
                for conn in conns:
                    try:
                        conn.close()
                    except Exception:
                        pass
                for proc in procs:
                    try:
                        proc.join(timeout=0.5)
                    except Exception:
                        pass
                self._clear_worker_pool()
            return
        for env_i in self.envs:
            try:
                env_i.close()
            except Exception:
                pass
        self.envs.clear()
