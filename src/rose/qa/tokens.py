from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from . import positions as _positions


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_block(tensor, grid, hidden):
    if len(grid) != 3 or any(not isinstance(g, int) or g <= 0 for g in grid):
        raise ValueError("Invalid temporal or spatial token grid")
    t, h, w = grid
    if (
        h % 2
        or w % 2
        or tensor.shape != (t * (h // 2) * (w // 2), hidden)
        or (tensor.dtype != torch.bfloat16)
    ):
        raise ValueError("Visual tokens do not match the Qwen 2x2 merger grid")


def assemble(model, processor, chat, images, video=None, *, seconds=None):
    """Use the processor's media slots, with one text position per merged feature."""
    template = processor.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )
    ids = processor.tokenizer(template, return_tensors="pt")["input_ids"]
    lengths = torch.ones_like(ids[0])
    config = model.config
    inputs = {}
    values = {}
    for kind, slot, pieces in [
        ("image", config.image_token_id, images),
        ("video", config.video_token_id, [] if video is None else [video]),
    ]:
        positions = (ids[0] == slot).nonzero().flatten()
        if len(positions) != len(pieces):
            raise ValueError(f"Unmatched {kind} slots")
        if pieces:
            for block, g in pieces:
                validate_block(block, g, config.text_config.hidden_size)
            lengths[positions] = torch.tensor([len(b) for b, g in pieces])
            inputs[kind + "_grid_thw"] = torch.tensor(
                [g for b, g in pieces], dtype=torch.long
            )
            values[slot] = torch.cat([b for b, g in pieces])
    token_ids = ids[0].repeat_interleave(lengths)[None]
    inputs.update(input_ids=token_ids, attention_mask=torch.ones_like(token_ids))
    if video is not None:
        if not seconds or seconds <= 0:
            raise ValueError("Missing timestamp scale")
        inputs["second_per_grid_ts"] = torch.tensor([seconds])
        _positions.prepare_positions(model, inputs, "ordinal")
    else:
        pos, _ = model.model.get_rope_index(**inputs)
        text = torch.arange(token_ids.shape[1]).reshape(1, 1, -1)
        inputs["position_ids"] = torch.cat((text, pos), 0)
    return (inputs, values)


@torch.inference_mode()
def predict(model, processor, chat, images, video=None, *, seconds=None):
    inputs, values = assemble(model, processor, chat, images, video, seconds=seconds)
    ids = inputs["input_ids"].to(model.device)
    hidden = model.get_input_embeddings()(ids)
    for slot, block in values.items():
        hidden[ids == slot] = block.to(device=hidden.device, dtype=hidden.dtype)
    logits = (
        model(
            inputs_embeds=hidden,
            attention_mask=inputs["attention_mask"].to(model.device),
            position_ids=inputs["position_ids"].to(model.device),
            logits_to_keep=1,
            use_cache=False,
        )
        .logits[0, -1]
        .float()
    )
    confidence, token = logits.softmax(-1).max(0)
    return (
        processor.tokenizer.decode([int(token)], skip_special_tokens=True),
        float(confidence),
        ids.shape[1],
    )
