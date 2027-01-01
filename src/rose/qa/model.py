from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def enable_vision_fa3(visual):
    """Batch independent Qwen vision windows in BF16. Leave the language model untouched."""
    from types import MethodType

    import torch
    from flash_attn_interface import flash_attn_varlen_func
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLVisionAttention,
        apply_rotary_pos_emb_vision,
    )

    def forward(
        self,
        hidden_states,
        cu_seqlens,
        rotary_pos_emb=None,
        position_embeddings=None,
        **kwargs,
    ):
        if self.training or hidden_states.dtype != torch.bfloat16:
            raise ValueError("Qwen vision FA3 requires BF16 evaluation")
        n = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states).view(n, 3, self.num_heads, self.head_dim).unbind(1)
        )
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        limit = int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
        output = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            limit,
            limit,
            softmax_scale=self.scaling,
            causal=False,
        )
        return self.proj(output.reshape(n, -1))

    layers = [m for m in visual.modules() if isinstance(m, Qwen2_5_VLVisionAttention)]
    if not layers or len(layers) != len(visual.blocks):
        raise RuntimeError("Unrecognized Qwen2.5-VL vision encoder")
    for layer in layers:
        layer.forward = MethodType(forward, layer)
    return len(layers)


def read_frames(path, indices, budget):
    if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
        with Image.open(path) as image:
            return [image.convert("RGB")]
    requested = {
        indices[i]
        for i in np.linspace(0, len(indices) - 1, min(budget, len(indices)), dtype=int)
    }
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        for i in range(max(requested) + 1):
            if not cap.grab():
                raise RuntimeError(f"Cannot read {path} at frame {i}")
            if i in requested:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise RuntimeError(f"Cannot decode {path} at frame {i}")
                frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    return frames


def load_qa(model_path, *, vision_fa3=False):
    """Keep one Qwen on the same visible device as the graph models."""
    vision_blocks = 0
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    if vision_fa3:
        vision_blocks = enable_vision_fa3(model.model.visual)
    processor = AutoProcessor.from_pretrained(
        model_path, local_files_only=True, max_pixels=256 * 28 * 28
    )
    processor.tokenizer.padding_side = "left"
    torch.cuda.synchronize()
    return (model, processor, vision_blocks)
