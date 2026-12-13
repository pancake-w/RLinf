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
"""Rank-sharded LeRobot v2.1 Aux-SFT DataLoader for GR00T N1.7 F4R Stage II (Eq. 9).

Loads base demonstrations (e.g. D0: 50 full Oven episodes = 22,404 H16 windows),
transforms each (dual-view RGB, 7-dim EEF+jaw state, 16x7 physical_v2 action chunk,
fixed training prompt) through the policy's own frozen ``Gr00tN1d7Processor`` (and
frozen CT-20k ``statistics.json``), and collates batches directly for
``GR00T_N1_7_ForRLActionPrediction(forward_type=ForwardType.SFT)``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from collections import OrderedDict
from itertools import islice
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import VLAStepData
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

DEFAULT_OVEN_PROMPT = (
    "Place the sausage in the bowl, put the bowl inside the oven, and close the oven door."
)


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class LeRobotGr00tAuxSftDataset(Dataset):
    """Map-style dataset over valid H-step windows of a LeRobot v2.1 demonstration pool."""

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        processor: Any,
        embodiment_tag: EmbodimentTag,
        action_horizon: int = 16,
        task_prompt: str = DEFAULT_OVEN_PROMPT,
        raw_frame_cache_dir: str | Path | None = None,
        max_open_caps: int = 8,
    ):
        self.root = Path(dataset_dir).expanduser().resolve()
        # Use an isolated training-mode processor so CT-20k state_dropout_prob and image
        # augmentations apply during Aux-SFT without mutating rollout's eval processor.
        self.processor = processor
        if hasattr(self.processor, "train"):
            self.processor.train()
        self.embodiment_tag = embodiment_tag
        self.action_horizon = int(action_horizon)
        self.task_prompt = str(task_prompt)
        self._cap_cache: OrderedDict[str, cv2.VideoCapture] = OrderedDict()
        self._max_open_caps = max(1, int(max_open_caps))
        self._mmap_cache: dict[str, np.ndarray] = {}
        self.raw_frame_cache_dir: Path | None = (
            Path(raw_frame_cache_dir).expanduser().resolve()
            if raw_frame_cache_dir
            else None
        )

        ep_file = self.root / "meta" / "episodes.jsonl"
        if not ep_file.is_file():
            raise FileNotFoundError(f"Missing episodes.jsonl at {ep_file}")

        self.episodes: list[dict[str, Any]] = []
        self.index: list[tuple[int, int]] = []
        for line in ep_file.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ep_idx = int(row["episode_index"])
            chunk = f"chunk-{ep_idx // 1000:03d}"
            pq_path = self.root / "data" / chunk / f"episode_{ep_idx:06d}.parquet"
            v_third = self.root / "videos" / chunk / "observation.images.image" / f"episode_{ep_idx:06d}.mp4"
            v_wrist = self.root / "videos" / chunk / "observation.images.wrist_image" / f"episode_{ep_idx:06d}.mp4"
            tbl = pq.read_table(pq_path, columns=["observation.state", "action"])
            states = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
            actions = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
            n = len(actions)
            n_windows = max(0, n - self.action_horizon + 1)
            local_ep_id = len(self.episodes)
            self.episodes.append(
                {
                    "episode_index": ep_idx,
                    "states": states,
                    "actions": actions,
                    "third_video": v_third,
                    "wrist_video": v_wrist,
                    "third_npy": None,
                    "wrist_npy": None,
                }
            )
            for t in range(n_windows):
                self.index.append((local_ep_id, t))

        if not self.index:
            raise ValueError(f"No valid H={self.action_horizon} windows found in {self.root}")

        if self.raw_frame_cache_dir is not None:
            self._validate_and_attach_raw_frame_cache(self.raw_frame_cache_dir, ep_file)

    def _validate_and_attach_raw_frame_cache(self, cache_dir: Path, ep_file: Path) -> None:
        manifest_path = cache_dir / "cache_manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError(
                f"Aux-SFT raw_frame_cache_dir missing cache_manifest.json: {manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text())
        if int(manifest.get("max_abs_diff", -1)) != 0:
            raise RuntimeError(
                f"Refusing Aux-SFT raw_frame_cache with non-zero parity diff: {manifest.get('max_abs_diff')!r}"
            )
        expected_ep_sha = _sha256_file(ep_file)
        if manifest.get("episodes_jsonl_sha256") != expected_ep_sha:
            raise RuntimeError(
                f"Aux-SFT raw_frame_cache episodes.jsonl SHA mismatch: "
                f"cache={manifest.get('episodes_jsonl_sha256')} vs dataset={expected_ep_sha}"
            )
        by_ep = {int(row["episode_index"]): row for row in manifest.get("episodes", [])}
        for ep in self.episodes:
            ep_idx = int(ep["episode_index"])
            entry = by_ep.get(ep_idx)
            if entry is None:
                raise RuntimeError(f"Aux-SFT raw_frame_cache missing episode {ep_idx}")
            n_actions = len(ep["actions"])
            for cam_key, mp4_key, npy_key, sha_key, size_key, npy_sha_key, shape_key in (
                (
                    "third",
                    "third_video",
                    "third_npy",
                    "third_mp4_sha256",
                    "third_mp4_size",
                    "third_npy_sha256",
                    "shape_third",
                ),
                (
                    "wrist",
                    "wrist_video",
                    "wrist_npy",
                    "wrist_mp4_sha256",
                    "wrist_mp4_size",
                    "wrist_npy_sha256",
                    "shape_wrist",
                ),
            ):
                mp4_path: Path = ep[mp4_key]
                if not mp4_path.is_file():
                    raise RuntimeError(f"Missing source MP4 {mp4_path}")
                if mp4_path.stat().st_size != int(entry[size_key]):
                    raise RuntimeError(
                        f"Source MP4 size mismatch for ep={ep_idx} {cam_key}: "
                        f"{mp4_path.stat().st_size} != {entry[size_key]}"
                    )
                if _sha256_file(mp4_path) != str(entry[sha_key]):
                    raise RuntimeError(f"Source MP4 SHA256 mismatch for ep={ep_idx} {cam_key}")
                npy_path = cache_dir / str(entry[npy_key])
                if not npy_path.is_file():
                    raise RuntimeError(f"Missing cached raw frame array: {npy_path}")
                expected_npy_sha = entry.get(npy_sha_key)
                if not isinstance(expected_npy_sha, str) or len(expected_npy_sha) != 64:
                    raise RuntimeError(
                        f"Aux-SFT raw_frame_cache manifest missing valid {npy_sha_key} for ep={ep_idx}"
                    )
                actual_npy_sha = _sha256_file(npy_path)
                if actual_npy_sha != expected_npy_sha:
                    raise RuntimeError(
                        f"Cached raw frame payload SHA256 mismatch for {npy_path}: "
                        f"actual={actual_npy_sha} != expected={expected_npy_sha}"
                    )
                mm = np.load(str(npy_path), mmap_mode="r")
                expected_shape = list(entry.get(shape_key, []))
                if mm.dtype != np.uint8 or mm.ndim != 4 or mm.shape[-1] != 3:
                    raise RuntimeError(
                        f"Invalid raw frame array shape/dtype for {npy_path}: {mm.shape} {mm.dtype}"
                    )
                if list(mm.shape) != expected_shape:
                    raise RuntimeError(
                        f"Cached raw frame exact shape mismatch for {npy_path}: "
                        f"actual={list(mm.shape)} != expected={expected_shape}"
                    )
                if mm.shape[0] < n_actions:
                    raise RuntimeError(
                        f"Truncated raw frame array {npy_path}: {mm.shape[0]} < {n_actions}"
                    )
                del mm
                ep[npy_key] = npy_path

    def __len__(self) -> int:
        return len(self.index)

    def _read_raw_frame(self, npy_path: Path, frame_idx: int) -> np.ndarray:
        key = str(npy_path)
        mm = self._mmap_cache.get(key)
        if mm is None:
            mm = np.load(key, mmap_mode="r")
            self._mmap_cache[key] = mm
        return np.array(mm[int(frame_idx)], copy=True, order="C")

    def _read_rgb_frame(self, video_path: Path, frame_idx: int) -> np.ndarray:
        key = str(video_path)
        cap = self._cap_cache.get(key)
        if cap is None or not cap.isOpened():
            if len(self._cap_cache) >= self._max_open_caps:
                _, old = self._cap_cache.popitem(last=False)
                old.release()
            cap = cv2.VideoCapture(key)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video {video_path}")
            self._cap_cache[key] = cap
        else:
            self._cap_cache.move_to_end(key)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to decode frame {frame_idx} from {video_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_slot, t = self.index[idx]
        ep = self.episodes[ep_slot]
        if ep["third_npy"] is not None and ep["wrist_npy"] is not None:
            img_third = self._read_raw_frame(ep["third_npy"], t)
            img_wrist = self._read_raw_frame(ep["wrist_npy"], t)
        else:
            img_third = self._read_rgb_frame(ep["third_video"], t)
            img_wrist = self._read_rgb_frame(ep["wrist_video"], t)

        st = ep["states"][t]  # [7]
        act = ep["actions"][t : t + self.action_horizon]  # [H, 7]
        keys = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
        state_dict = {k: st[i : i + 1][None, :] for i, k in enumerate(keys)}
        action_dict = {k: act[:, i : i + 1] for i, k in enumerate(keys)}

        step_data = VLAStepData(
            images={"image": [img_third], "wrist_image": [img_wrist]},
            states=state_dict,
            actions=action_dict,
            text=self.task_prompt,
            embodiment=self.embodiment_tag,
        )
        return self.processor([{"type": "episode_step", "content": step_data}])


class _WindowSampler(DistributedSampler):
    """Resume the consumed window order independently of worker prefetch."""

    _skip = 0

    def seek(self, windows: int, batch_size: int) -> None:
        usable = self.num_samples // batch_size * batch_size
        if not usable or windows % batch_size:
            raise ValueError(
                f"Cannot resume {windows} windows with {batch_size=}, {usable=}"
            )
        epoch, offset = divmod(windows, usable)
        self.set_epoch(epoch)
        self._skip = offset

    def set_epoch(self, epoch: int) -> None:
        super().set_epoch(epoch)
        self._skip = 0

    def __iter__(self):
        return islice(super().__iter__(), self._skip, None)

    def __len__(self):
        return self.num_samples - self._skip


def _init_sft_worker(_worker_id: int) -> None:
    # OpenCV's nested thread pool can oversubscribe every augmentation worker.
    cv2.setNumThreads(1)


def create_gr00t_aux_sft_dataloader(
    *,
    dataset_dir: str | Path,
    processor: Any,
    embodiment_tag: EmbodimentTag,
    batch_size: int,
    model_path: str | Path | None = None,
    backbone_model_path: str | Path | None = None,
    action_horizon: int = 16,
    task_prompt: str = DEFAULT_OVEN_PROMPT,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 42,
    num_workers: int = 2,
    raw_frame_cache_dir: str | Path | None = None,
    max_open_caps: int = 8,
) -> tuple[DataLoader, _WindowSampler]:
    """Shuffle fresh D0 windows per rank with an isolated training processor."""
    sft_processor = None
    if model_path is not None:
        from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
        from transformers import Qwen3VLProcessor

        from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
            GR00T_N1_7_ForRLActionPrediction,
            _find_processor_dir,
            _OvenPromptCache,
            redirect_qwen3_backbone_to_local,
        )

        pdir = _find_processor_dir(Path(model_path))
        if pdir is not None:
            cfg = Gr00tN1d7Config.from_pretrained(
                str(model_path), local_files_only=True
            )
            with redirect_qwen3_backbone_to_local(
                str(cfg.model_name),
                str(backbone_model_path) if backbone_model_path else None,
            ):
                sft_processor, _ = (
                    GR00T_N1_7_ForRLActionPrediction._load_processor_from_dir(
                        pdir,
                        backbone_model_path=str(backbone_model_path)
                        if backbone_model_path
                        else None,
                    )
                )
            # These two Qwen processors are owned exclusively by the isolated SFT loader.
            if task_prompt == DEFAULT_OVEN_PROMPT:
                for owner in (sft_processor, sft_processor.collator):
                    if isinstance(owner.processor, Qwen3VLProcessor):
                        owner.processor = _OvenPromptCache(owner.processor)
    if sft_processor is None:
        sft_processor = copy.deepcopy(processor)
    sft_processor.train()

    ds = LeRobotGr00tAuxSftDataset(
        dataset_dir,
        processor=sft_processor,
        embodiment_tag=embodiment_tag,
        action_horizon=action_horizon,
        task_prompt=task_prompt,
        raw_frame_cache_dir=raw_frame_cache_dir,
        max_open_caps=max_open_caps,
    )
    sampler = _WindowSampler(
        ds,
        num_replicas=max(1, int(world_size)),
        rank=max(0, int(rank)),
        shuffle=True,
        seed=int(seed),
        drop_last=True,
    )
    n_workers = int(num_workers)
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        sampler=sampler,
        num_workers=n_workers,
        collate_fn=sft_processor.collator,
        worker_init_fn=_init_sft_worker,
        drop_last=True,
        pin_memory=True,
        persistent_workers=(n_workers > 0),
    )
    return loader, sampler


def _decode_mp4_to_npy(mp4_path: Path, out_npy: Path, expected_min_frames: int) -> tuple[int, list[int]]:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {mp4_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) < expected_min_frames:
        raise RuntimeError(
            f"Decoded only {len(frames)} frames from {mp4_path} (< {expected_min_frames})"
        )
    arr = np.stack(frames, axis=0)
    if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[-1] != 3:
        raise RuntimeError(f"Unexpected decoded shape/dtype for {mp4_path}: {arr.shape} {arr.dtype}")
    tmp_path = out_npy.with_suffix(".tmp.npy")
    with open(tmp_path, "wb") as f:
        np.save(f, arr, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_npy)
    return int(arr.shape[0]), list(arr.shape)


def build_gr00t_sft_raw_frame_cache(
    dataset_dir: str | Path,
    out_dir: str | Path,
    *,
    parity_checks: int = 256,
    parity_seed: int = 42,
) -> dict[str, Any]:
    """Pre-decode a LeRobot v2.1 dataset's MP4s into a fresh, atomically published uint8 .npy cache."""
    import shutil

    root = Path(dataset_dir).expanduser().resolve()
    dest = Path(out_dir).expanduser().resolve()
    if dest.exists():
        raise FileExistsError(
            f"Refusing to rebuild existing/active raw-frame cache directory {dest}; "
            "build into a fresh path and switch atomically."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    ep_file = root / "meta" / "episodes.jsonl"
    if not ep_file.is_file():
        raise FileNotFoundError(f"Missing {ep_file}")

    staging = dest.parent / f".{dest.name}.staging.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        rows = [json.loads(line) for line in ep_file.read_text().splitlines() if line.strip()]
        entries: list[dict[str, Any]] = []
        for row in rows:
            ep_idx = int(row["episode_index"])
            chunk = f"chunk-{ep_idx // 1000:03d}"
            pq_path = root / "data" / chunk / f"episode_{ep_idx:06d}.parquet"
            tbl = pq.read_table(pq_path, columns=["action"])
            n_actions = len(tbl["action"])
            v_third = root / "videos" / chunk / "observation.images.image" / f"episode_{ep_idx:06d}.mp4"
            v_wrist = root / "videos" / chunk / "observation.images.wrist_image" / f"episode_{ep_idx:06d}.mp4"
            third_name = f"ep_{ep_idx:06d}_image.npy"
            wrist_name = f"ep_{ep_idx:06d}_wrist_image.npy"
            third_npy_path = staging / third_name
            wrist_npy_path = staging / wrist_name
            n_third, shape_third = _decode_mp4_to_npy(v_third, third_npy_path, n_actions)
            n_wrist, shape_wrist = _decode_mp4_to_npy(v_wrist, wrist_npy_path, n_actions)
            entries.append(
                {
                    "episode_index": ep_idx,
                    "num_actions": n_actions,
                    "num_frames_third": n_third,
                    "num_frames_wrist": n_wrist,
                    "shape_third": shape_third,
                    "shape_wrist": shape_wrist,
                    "third_mp4_size": v_third.stat().st_size,
                    "third_mp4_sha256": _sha256_file(v_third),
                    "wrist_mp4_size": v_wrist.stat().st_size,
                    "wrist_mp4_sha256": _sha256_file(v_wrist),
                    "third_npy": third_name,
                    "wrist_npy": wrist_name,
                    "third_npy_sha256": _sha256_file(third_npy_path),
                    "wrist_npy_sha256": _sha256_file(wrist_npy_path),
                }
            )

        # Verify bit-exact parity against cv2.VideoCapture random CAP_PROP_POS_FRAMES seeking.
        rng = np.random.default_rng(int(parity_seed))
        max_abs_diff = 0
        checked = 0
        for _ in range(max(1, int(parity_checks))):
            entry = entries[int(rng.integers(0, len(entries)))]
            ep_idx = int(entry["episode_index"])
            chunk = f"chunk-{ep_idx // 1000:03d}"
            t = int(rng.integers(0, int(entry["num_actions"])))
            for cam_name, mp4_rel, npy_name in (
                ("third", f"videos/{chunk}/observation.images.image/episode_{ep_idx:06d}.mp4", entry["third_npy"]),
                ("wrist", f"videos/{chunk}/observation.images.wrist_image/episode_{ep_idx:06d}.mp4", entry["wrist_npy"]),
            ):
                cap = cv2.VideoCapture(str(root / mp4_rel))
                cap.set(cv2.CAP_PROP_POS_FRAMES, t)
                ok, bgr = cap.read()
                cap.release()
                if not ok or bgr is None:
                    raise RuntimeError(f"Parity check failed to decode ep={ep_idx} {cam_name} t={t}")
                ref_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                cached_rgb = np.load(str(staging / npy_name), mmap_mode="r")[t]
                diff = int(np.max(np.abs(ref_rgb.astype(np.int16) - cached_rgb.astype(np.int16))))
                if diff > max_abs_diff:
                    max_abs_diff = diff
                checked += 1

        if max_abs_diff != 0:
            raise RuntimeError(
                f"Raw-frame cache parity FAILED: max_abs_diff={max_abs_diff} across {checked} random seeks"
            )

        manifest = {
            "dataset_dir": str(root),
            "episodes_jsonl_sha256": _sha256_file(ep_file),
            "num_episodes": len(entries),
            "parity_checked_frames": checked,
            "parity_seed": int(parity_seed),
            "max_abs_diff": max_abs_diff,
            "episodes": entries,
        }
        tmp_m = staging / "cache_manifest.json.tmp"
        with open(tmp_m, "w") as f:
            f.write(json.dumps(manifest, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_m, staging / "cache_manifest.json")
        # Atomic single-step directory publication: persistent workers never observe a partial rebuild.
        os.rename(staging, dest)
        return manifest
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build bit-exact raw-frame mmap cache for GR00T Aux-SFT")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--parity-checks", type=int, default=256)
    args = parser.parse_args()
    res = build_gr00t_sft_raw_frame_cache(
        args.dataset_dir, args.out_dir, parity_checks=args.parity_checks
    )
    print(
        f"BUILT_RAW_FRAME_CACHE episodes={res['num_episodes']} "
        f"parity_checked={res['parity_checked_frames']} max_abs_diff={res['max_abs_diff']}",
        flush=True,
    )
