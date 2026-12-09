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

from contextlib import contextmanager
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Union

import gymnasium as gym
import numpy as np
import torch

__all__ = ["R2S2ROvenEnv"]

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


class R2S2ROvenEnv(gym.Env):
    """Vectorized calibrated ManiSkill Oven wrapper for RLinf Stage II PPO."""

    def __init__(
        self,
        cfg,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info,
        record_metrics: bool = True,
    ):
        self.cfg = cfg
        self._num_envs = int(num_envs)
        self.seed = int(cfg.get("seed", 0)) + int(seed_offset)
        self.total_num_processes = int(total_num_processes)
        self.worker_info = worker_info
        self.record_metrics = bool(record_metrics)
        self.auto_reset = bool(cfg.get("auto_reset", True))
        self.ignore_terminations = bool(cfg.get("ignore_terminations", False))
        self.max_episode_steps = int(cfg.get("max_episode_steps", 1200))
        self.render_every_substep = bool(cfg.get("render_every_substep", False))
        self.headless_physics_only = bool(cfg.get("headless_physics_only", False))
        self.samples_per_pixel = int(cfg.get("samples_per_pixel", 16))
        self.task_prompt = str(cfg.get("task_prompt", DEFAULT_OVEN_PROMPT))
        self.video_cfg = cfg.get("video_cfg", {"save_video": False})
        self._is_start = True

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

        self.envs: list[Any] = []
        self.nominal_cams: list[dict[str, Any] | None] = []
        self.active_visual_augs: list[dict[str, Any]] = []
        for _ in range(self._num_envs):
            env_i = self._create_single_env()
            self.envs.append(env_i)
            if not self.headless_physics_only:
                from r2s2r.learn.f4r.failure_dr import capture_nominal_camera_state

                self.nominal_cams.append(capture_nominal_camera_state(env_i))
            else:
                self.nominal_cams.append(None)
            self.active_visual_augs.append({"mode": "nominal"})

        self._device = torch.device("cpu")
        self._lane_draw_counter = [0] * self._num_envs
        self._lane_elapsed = torch.zeros(self._num_envs, dtype=torch.int64)
        self._lane_returns = torch.zeros(self._num_envs, dtype=torch.float32)
        self._lane_success_once = torch.zeros(self._num_envs, dtype=torch.bool)
        self._lane_crossed_boundary = [False] * self._num_envs
        self._lane_cross_boundary_success = torch.zeros(self._num_envs, dtype=torch.bool)
        self.total_completed_episodes = 0
        self.total_success_episodes = 0
        self.cross_boundary_successes = 0
        self.total_physics_steps = 0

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
            env.reset(seed=self.seed)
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

    def update_reset_state_ids(self) -> None:
        """Called by RLinf env_worker.finish_rollout() at each PPO update boundary.

        Marks all currently active (in-progress) lanes as having crossed an update
        boundary without resetting them, so ~400-tick Oven episodes complete across
        288-tick update boundaries cleanly.
        """
        for i in range(self._num_envs):
            if int(self._lane_elapsed[i].item()) > 0:
                self._lane_crossed_boundary[i] = True

    def _reset_lane(self, lane_idx: int, *, explicit_seed: int | None = None) -> None:
        env_i = self.envs[lane_idx]
        draw_k = self._lane_draw_counter[lane_idx]
        self._lane_draw_counter[lane_idx] = draw_k + 1
        # Deterministic uint32 seed valid for NumPy RandomState in ManiSkill reset().
        draw_global = int((self.seed * 100003 + lane_idx * 997 + draw_k) & 0x7FFFFFFF)

        if self.sampler is not None:
            from r2s2r.learn.f4r.failure_dr import (
                apply_visual_camera_dr,
                sample_and_apply_valid_start,
            )

            slot, scene_seed = self.sampler.select_slot_and_seed(
                draw_k, seed_base=int(self.seed + lane_idx * 10007)
            )
            if explicit_seed is not None:
                scene_seed = int(explicit_seed)
            sample, _, _ = sample_and_apply_valid_start(
                env_i, slot, scene_seed, settle_ticks=4
            )
            self.active_visual_augs[lane_idx] = sample.visual_aug
            if self.nominal_cams[lane_idx] is not None:
                apply_visual_camera_dr(env_i, self.nominal_cams[lane_idx], sample.visual_aug)
        else:
            env_i.reset(seed=int(explicit_seed if explicit_seed is not None else draw_global))
            self.active_visual_augs[lane_idx] = {"mode": "nominal"}

        self._lane_elapsed[lane_idx] = 0
        self._lane_returns[lane_idx] = 0.0
        self._lane_success_once[lane_idx] = False
        self._lane_crossed_boundary[lane_idx] = False
        self._lane_cross_boundary_success[lane_idx] = False

    def _observe_lane(self, lane_idx: int, *, render_images: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from r2s2r.record.observation import eef_states

        env_i = self.envs[lane_idx]
        # eef_states returns 8-dim [x, y, z, roll, pitch, yaw, gripper_norm, gripper_width_m];
        # GR00T consumes the first 7 slices matching r2s2r.data.convention.groot_observation.
        state7 = np.asarray(eef_states(env_i.agent)[0], dtype=np.float32).reshape(-1)[:7].copy()
        if not render_images or self.headless_physics_only:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            return blank, blank, state7

        imgs = env_i.render_images()
        aug = self.active_visual_augs[lane_idx]
        if aug.get("mode", "nominal") != "nominal":
            from r2s2r.learn.f4r.failure_dr import apply_photometric_dr

            imgs = apply_photometric_dr(imgs, aug)
        third = _to_hwc_u8(imgs["image"])
        wrist = _to_hwc_u8(imgs["wrist_image"])
        return third, wrist, state7

    def _pack_obs(self, *, render_images: bool = True) -> dict[str, Any]:
        mains, wrists, states = [], [], []
        for i in range(self._num_envs):
            m, w, s = self._observe_lane(i, render_images=render_images)
            mains.append(m)
            wrists.append(w)
            states.append(s)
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
        env_idx = None
        if isinstance(options, dict) and "env_idx" in options:
            idx_raw = options["env_idx"]
            env_idx = idx_raw.tolist() if isinstance(idx_raw, torch.Tensor) else list(idx_raw)

        lanes = list(range(self._num_envs)) if env_idx is None else [int(i) for i in env_idx]
        for k, lane_i in enumerate(lanes):
            lane_seed = None
            if isinstance(seed, list) and k < len(seed):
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
        door_rad = float(env_i.base.oven.get_qpos()[0, 0].cpu().item())
        task_ok = bool(np.asarray(env_i.base.task_success(), dtype=bool).reshape(-1)[0])
        stable_success = (res.reason[0] == "success") and task_ok and (door_rad < 0.10)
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

    def chunk_step(self, chunk_actions: Union[torch.Tensor, np.ndarray]):
        """Execute a [num_envs, K, 7] physical_v2 action chunk with post-terminal masking."""
        if isinstance(chunk_actions, torch.Tensor):
            actions_np = chunk_actions.detach().cpu().float().numpy()
        else:
            actions_np = np.asarray(chunk_actions, dtype=np.float32)
        if actions_np.ndim != 3 or actions_np.shape[0] != self._num_envs or actions_np.shape[2] != 7:
            raise ValueError(
                f"Expected chunk_actions shape [{self._num_envs}, K, 7], got {actions_np.shape}"
            )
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
            need_render = self.render_every_substep or is_last_substep
            obs_k = self._pack_obs(render_images=need_render)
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
            final_obs = {
                k: (v.clone() if isinstance(v, torch.Tensor) else list(v))
                for k, v in obs_list[-1].items()
            }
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
                m, w, s = self._observe_lane(lane_i, render_images=True)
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
        for env_i in self.envs:
            try:
                env_i.close()
            except Exception:
                pass
        self.envs.clear()
