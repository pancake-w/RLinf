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

"""Numerical contracts for opt-in static Oven inference."""

from types import SimpleNamespace

import pytest
import torch

from rlinf.models.embodiment.gr00t.gr00t_n1d7.oven_inference import (
    OvenPrefill,
    oven_pixels,
)


def test_oven_tensor_pixels():
    cv2 = pytest.importorskip("cv2")
    hf = pytest.importorskip("transformers")
    if not hasattr(hf, "Qwen2VLImageProcessorFast"):
        pytest.skip("Qwen2-VL fast processor unavailable")
    processor = hf.Qwen2VLImageProcessorFast(
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        size={"shortest_edge": 65536, "longest_edge": 16777216},
    )
    images = torch.randint(
        0,
        256,
        (2, 2, 480, 640, 3),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(17),
    )
    images[0, 0].fill_(255)

    def reference(image):
        resized = cv2.resize(image.numpy(), (341, 256), interpolation=cv2.INTER_AREA)
        crop = resized[6:249, 9:332]
        return cv2.resize(crop, (340, 256), interpolation=cv2.INTER_AREA)

    result = processor(
        images=[reference(im) for im in images.flatten(0, 1)], return_tensors="pt"
    )
    assert result.image_grid_thw.tolist() == [[1, 16, 22]] * 4
    pixels = oven_pixels(images)
    assert pixels.shape == (1408, 1536)
    assert pixels[:352].eq(1).all()
    diff = (result.pixel_values - pixels).abs()
    assert diff.max() < 0.04 and diff.mean() < 0.003
    with pytest.raises(ValueError, match="uint8"):
        oven_pixels(images.float())


@torch.inference_mode()
def test_static_qwen_prefill():
    hf = pytest.importorskip("transformers")
    if not hasattr(hf, "Qwen3VLForConditionalGeneration"):
        pytest.skip("Qwen3-VL unavailable")
    cfg = hf.Qwen3VLConfig(
        image_token_id=2,
        video_token_id=3,
        vision_start_token_id=1,
        vision_config={
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 16,
            "deepstack_visual_indexes": [0],
        },
        text_config={
            "vocab_size": 8,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_hidden_layers": 2,
            "rope_scaling": {"rope_type": "default", "mrope_section": [2, 1, 1]},
        },
    )
    model = hf.Qwen3VLForConditionalGeneration(cfg).eval()
    model.set_attn_implementation("sdpa")
    ids = torch.full((1, 202), 4)
    ids[:, 3] = ids[:, 93] = 1
    ids[:, 4:92] = ids[:, 94:182] = 2
    inp = hf.BatchFeature(
        data={
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "pixel_values": torch.randn(704, 1536),
            "image_grid_thw": torch.tensor([[1, 16, 22]] * 2),
        }
    )
    from rlinf.runners.colocated_embodied_runner import _feature_only

    prefill = OvenPrefill(SimpleNamespace(model=model), inp, "reduce-overhead")
    for _ in range(2):
        inp.pixel_values.normal_()
        expected = model(**inp, output_hidden_states=True).hidden_states[-1]
        with model.register_forward_pre_hook(_feature_only, with_kwargs=True):
            trimmed = model(**inp, output_hidden_states=True)
        assert trimmed.logits.shape[1] == 1 and trimmed.past_key_values is None
        torch.testing.assert_close(trimmed.hidden_states[-1], expected, atol=0, rtol=0)
        torch.testing.assert_close(prefill(inp), expected, atol=1e-6, rtol=1e-5)
    inp.attention_mask[0, -1] = 0
    with pytest.raises(ValueError, match="202 active"):
        OvenPrefill(SimpleNamespace(model=model), inp, "default")
