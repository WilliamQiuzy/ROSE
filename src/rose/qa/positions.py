from __future__ import annotations

import math


def temporal_positions(n, seconds, tokens_per_second, mode):
    if n < 1 or not 0 < seconds < math.inf or tokens_per_second <= 0:
        raise ValueError("Invalid temporal grid")
    if mode == "seconds":
        return [math.floor(i * seconds * tokens_per_second) for i in range(n)]
    if mode == "cadence":
        return [i * tokens_per_second for i in range(n)]
    if mode == "ordinal":
        return list(range(n))
    raise ValueError("Expected seconds, cadence or ordinal temporal positions")


def repair_video_positions(
    positions, tokens, mask, grid, seconds, *, video_id, merge, tokens_per_second, mode
):
    """Replace the time axis and propagate any change of block maximum to its suffix."""
    if positions.shape != (3, *tokens.shape) or mask.shape != tokens.shape:
        raise ValueError("Incompatible Qwen position layout")
    if len(grid) != len(seconds):
        raise ValueError("One timing value required per video")
    fixed = positions.clone()
    k = 0
    for row, ids in enumerate(tokens):
        active = mask[row].bool()
        hits = ((ids == video_id) & active).nonzero().flatten().tolist()
        offset = 0
        while offset < len(hits):
            if k >= len(grid):
                raise ValueError("Video slots outnumber grids")
            n, h, w = map(int, grid[k])
            if h % merge or w % merge:
                raise ValueError("Unaligned video grid")
            area = h // merge * (w // merge)
            if area < 1:
                raise ValueError("Empty video grid")
            start = hits[offset]
            end = start + n * area
            if hits[offset : offset + n * area] != list(range(start, end)):
                raise ValueError("Noncontiguous video grid")
            time = temporal_positions(n, float(seconds[k]), tokens_per_second, mode)
            block = fixed[:, row, start:end]
            old_max = int(block.max())
            base = int(block[0, 0])
            block[0] = base + positions.new_tensor(time).repeat_interleave(area)
            shift = int(block.max()) - old_max
            if shift:
                fixed[:, row, end:] += shift * active[end:]
            offset += n * area
            k += 1
    if k != len(grid):
        raise ValueError("Unused video grid")
    return fixed


def prepare_positions(model, inputs, mode):
    """Build the same four axes as generate for a single prefill, entirely on CPU."""
    import torch

    config = model.config
    if config.model_type != "qwen2_5_vl" or "video_grid_thw" not in inputs:
        raise ValueError("Temporal positions require Qwen2.5-VL video input")
    ids, mask = (inputs["input_ids"], inputs["attention_mask"])
    grid, seconds = (inputs["video_grid_thw"], inputs["second_per_grid_ts"])
    original, _ = model.model.get_rope_index(
        ids,
        image_grid_thw=inputs.get("image_grid_thw"),
        video_grid_thw=grid,
        second_per_grid_ts=seconds,
        attention_mask=mask,
    )
    pos = repair_video_positions(
        original,
        ids,
        mask,
        grid,
        seconds,
        video_id=config.video_token_id,
        merge=config.vision_config.spatial_merge_size,
        tokens_per_second=config.vision_config.tokens_per_second,
        mode=mode,
    )
    text = (mask.long().cumsum(dim=-1) - 1).masked_fill(mask == 0, 1)
    inputs["position_ids"] = torch.cat([text[None], pos])
