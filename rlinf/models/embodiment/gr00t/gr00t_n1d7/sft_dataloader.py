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
from collections import OrderedDict
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import VLAStepData
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

DEFAULT_OVEN_PROMPT = (
    "Place the sausage in the bowl, put the bowl inside the oven, and close the oven door."
)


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
        self._max_open_caps = 8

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
                }
            )
            for t in range(n_windows):
                self.index.append((local_ep_id, t))

        if not self.index:
            raise ValueError(f"No valid H={self.action_horizon} windows found in {self.root}")

    def __len__(self) -> int:
        return len(self.index)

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
) -> tuple[DataLoader, DistributedSampler]:
    """Create a rank-sharded Aux-SFT DataLoader with an isolated training-mode processor."""
    sft_processor = None
    if model_path is not None:
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
            GR00T_N1_7_ForRLActionPrediction,
            _find_processor_dir,
            redirect_qwen3_backbone_to_local,
        )
        from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config

        pdir = _find_processor_dir(Path(model_path))
        if pdir is not None:
            cfg = Gr00tN1d7Config.from_pretrained(str(model_path), local_files_only=True)
            with redirect_qwen3_backbone_to_local(str(cfg.model_name), str(backbone_model_path) if backbone_model_path else None):
                sft_processor, _ = GR00T_N1_7_ForRLActionPrediction._load_processor_from_dir(
                    pdir,
                    backbone_model_path=str(backbone_model_path) if backbone_model_path else None,
                )
    if sft_processor is None:
        sft_processor = copy.deepcopy(processor)
    sft_processor.train()

    ds = LeRobotGr00tAuxSftDataset(
        dataset_dir,
        processor=sft_processor,
        embodiment_tag=embodiment_tag,
        action_horizon=action_horizon,
        task_prompt=task_prompt,
    )
    sampler = DistributedSampler(
        ds,
        num_replicas=max(1, int(world_size)),
        rank=max(0, int(rank)),
        shuffle=True,
        seed=int(seed),
        drop_last=True,
    )
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        sampler=sampler,
        num_workers=int(num_workers),
        collate_fn=sft_processor.collator,
        drop_last=True,
        pin_memory=True,
    )
    return loader, sampler
