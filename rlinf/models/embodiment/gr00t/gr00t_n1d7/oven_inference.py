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

"""Opt-in static Oven vision input path for GR00T-N1.7."""

from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F


@lru_cache(maxsize=8)
def _area_weights(src: int, dst: int, device: torch.device) -> torch.Tensor:
    # OpenCV's INTER_AREA upsampling uses different coordinates from torch area.
    # Derive the separable kernel once. No camera pixels go through OpenCV.
    import cv2

    basis = cv2.resize(
        np.eye(src, dtype=np.float32), (src, dst), interpolation=cv2.INTER_AREA
    )
    return torch.from_numpy(basis).to(device)


def _resize(images, height, width):
    h, w = images.shape[-2:]
    rows = _area_weights(h, height, images.device)
    cols = _area_weights(w, width, images.device)
    return (rows @ (images @ cols.T)).round_().clamp_(0, 255)


def oven_pixels(rgb: torch.Tensor) -> torch.Tensor:
    """Convert paired 480x640 HWC uint8 frames to merged Qwen3-VL patches."""
    if rgb.dtype != torch.uint8 or rgb.shape[1:] != (2, 480, 640, 3):
        raise ValueError(f"Expected uint8 [B,2,480,640,3], got {rgb.dtype} {rgb.shape}")
    images = rgb.flatten(0, 1).permute(0, 3, 1, 2).float().contiguous()
    images = _resize(images, 256, 341)
    # GR00T's fractional center crop floors both dimensions before centering.
    images = _resize(images[:, :, 6:249, 9:332], 256, 340)
    images = F.interpolate(
        images, size=(256, 352), mode="bicubic", align_corners=False, antialias=True
    )
    images.round_().clamp_(0, 255).sub_(127.5).div_(127.5)
    patches = images.view(-1, 3, 8, 2, 16, 11, 2, 16)
    # Two identical temporal frames for each still image. Spatial merge is 2x2.
    return (
        patches
        .permute(0, 2, 5, 3, 6, 1, 4, 7)
        .unsqueeze(-3)
        .expand(-1, -1, -1, -1, -1, -1, 2, -1, -1)
        .reshape(-1, 3 * 2 * 16 * 16)
    )


class OvenVision:
    """Cache HF's static prompt, action mask and image grid for one Oven recipe."""

    def __init__(self, transform, tag):
        import cv2

        self.transform, self.tag = transform, tag
        ops = transform.eval_image_transform.transforms
        hf = transform.processor.image_processor
        if (
            not transform.use_albumentations
            or [type(op).__name__ for op in ops]
            != ["SmallestMaxSize", "FractionalCenterCrop", "SmallestMaxSize"]
            or ops[1].crop_fraction != 0.95
            or any(
                op.max_size not in ([256], 256) or op.interpolation != cv2.INTER_AREA
                for op in (ops[0], ops[2])
            )
            or (hf.patch_size, hf.temporal_patch_size, hf.merge_size) != (16, 2, 2)
            or hf.image_mean != [0.5] * 3
            or hf.image_std != [0.5] * 3
            or not (hf.do_resize and hf.do_normalize and hf.do_rescale)
            or hf.rescale_factor != 1 / 255
            or int(hf.resample) != 3
        ):
            raise ValueError(
                "GPU vision requires the GR00T-N1.7 Oven evaluation recipe"
            )
        self.config = transform.modality_configs[tag.value]
        self._prompt = None

    def __call__(self, obs, device, apply_transforms):
        prompt = tuple(obs[self.config["language"].modality_keys[0]])
        if self._prompt != prompt:
            reference = apply_transforms(obs)
            grid = reference["image_grid_thw"]
            if grid.shape != (2 * len(prompt), 3) or not torch.equal(
                grid, grid.new_tensor([1, 16, 22]).expand_as(grid)
            ):
                raise ValueError(f"Expected two 16x22 Oven grids per lane, got {grid}")
            self._static = {
                k: v for k, v in reference.items() if k not in ("pixel_values", "state")
            }
            self._prompt = prompt

        state = self.config["state"]
        raw = {k: obs[f"state.{k}"] for k in state.modality_keys}
        if self.transform.exclude_state or getattr(state, "exclude_state", False):
            normalized = {k: np.zeros_like(v) for k, v in raw.items()}
        else:
            normalized = self.transform.state_action_processor.apply_state(
                state=raw, embodiment_tag=self.tag.value
            )
        values = torch.cat([torch.from_numpy(normalized[k]) for k in raw], dim=-1)
        values = F.pad(values, (0, self.transform.max_state_dim - values.shape[-1]))
        views = [
            torch.from_numpy(obs[f"video.{k}"]).squeeze(1)
            for k in self.config["video"].modality_keys
        ]
        pixels = oven_pixels(torch.stack(views, dim=1).to(device))
        return {**self._static, "state": values, "pixel_values": pixels}


def compile_static(fn, mode: str, device: torch.device):
    """Capture the full inference graph. CPU pilots exercise AOT without CUDA lowering."""
    if mode not in {"cudagraphs", "reduce-overhead", "max-autotune", "default"}:
        raise ValueError(f"Unsupported Oven compile mode {mode!r}")
    if device.type == "cpu":
        return torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=False)
    if mode == "cudagraphs":
        return torch.compile(fn, backend="cudagraphs", fullgraph=True, dynamic=False)
    return torch.compile(fn, mode=mode, fullgraph=True, dynamic=False)


class OvenPrefill:
    """Static image-only Qwen3-VL prefill, without logits, KV writes or ragged splits."""

    def __init__(self, backbone, inputs, mode: str):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            apply_rotary_pos_emb_vision,
        )

        self._rotate = apply_rotary_pos_emb_vision
        self.core = backbone.model.model
        vision, text = self.core.visual, self.core.language_model
        grid, ids = inputs.image_grid_thw, inputs.input_ids
        if (
            ids.shape[1] != 202
            or grid.shape != (2 * len(ids), 3)
            or not torch.equal(grid, grid.new_tensor([1, 16, 22]).expand_as(grid))
            or not inputs.attention_mask.all()
            or text.config._attn_implementation not in ("sdpa", "flash_attention_2")
        ):
            raise ValueError(
                "Static prefill requires two Oven views, 202 active tokens and SDPA or FlashAttention"
            )
        self.image_mask = ids == backbone.model.config.image_token_id
        self.indices = self.image_mask.flatten().nonzero().flatten()
        if self.indices.numel() != len(ids) * 176:
            raise ValueError("Expected 176 image tokens per Oven prompt")
        # All geometry and Python-dependent position construction stays outside Dynamo.
        self.pos = vision.fast_pos_embed_interpolate(grid)
        rotary = vision.rot_pos_emb(grid).flatten(1)
        emb = torch.cat((rotary, rotary), dim=-1)
        self.vision_rotary = (emb.cos(), emb.sin())
        self.positions, _ = self.core.get_rope_index(
            ids, grid, attention_mask=inputs.attention_mask
        )
        self.text_rotary = text.rotary_emb(text.embed_tokens(ids), self.positions)
        self.compiled = compile_static(self._forward, mode, ids.device)

    def _vision_block(self, block, hidden):
        # Identical patch counts allow one batched SDPA instead of one call and
        # one host-side split per camera in the ragged HF implementation.
        attn = block.attn
        q, k, v = (
            attn
            .qkv(block.norm1(hidden))
            .view(len(hidden), 3, attn.num_heads, -1)
            .unbind(1)
        )
        q, k = self._rotate(q, k, *self.vision_rotary)
        q, k, v = (
            t.reshape(-1, 352, attn.num_heads, attn.head_dim).transpose(1, 2)
            for t in (q, k, v)
        )
        output = F.scaled_dot_product_attention(q, k, v, scale=attn.scaling)
        hidden = hidden + attn.proj(output.transpose(1, 2).reshape_as(hidden))
        return hidden + block.mlp(block.norm2(hidden))

    def _forward(self, pixels, ids):
        vision, text = self.core.visual, self.core.language_model
        hidden = vision.patch_embed(pixels) + self.pos
        deep = []
        for i, block in enumerate(vision.blocks):
            hidden = self._vision_block(block, hidden)
            if i in vision.deepstack_visual_indexes:
                deep.append(vision.deepstack_merger_list[len(deep)](hidden))
        embeddings = text.embed_tokens(ids)
        hidden = (
            embeddings
            .flatten(0, 1)
            .index_copy(0, self.indices, vision.merger(hidden))
            .view_as(embeddings)
        )
        for i, layer in enumerate(text.layers):
            hidden = layer(
                hidden,
                position_embeddings=self.text_rotary,
                position_ids=self.positions[0],
                use_cache=False,
            )
            if i < len(deep):
                flat = hidden.flatten(0, 1)
                visual = flat.index_select(0, self.indices) + deep[i]
                hidden = flat.index_copy(0, self.indices, visual).view_as(hidden)
        # GR00T reads the captured last decoder layer, before the output norm.
        return hidden

    def __call__(self, inputs):
        # A later CUDA graph replay may reuse output storage before PPO consumes it.
        return self.compiled(inputs.pixel_values, inputs.input_ids).clone()
