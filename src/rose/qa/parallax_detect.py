from __future__ import annotations

import numpy as np

from . import detector as _detector


def detect(d, images, terms):
    batch = d.p(
        images=images,
        text=[". ".join(terms) + "."] * len(images),
        return_tensors="pt",
        size={"shortest_edge": 512, "longest_edge": 512},
    )
    ids = batch.input_ids[0].tolist()
    ends = [
        j for j, v in enumerate(ids) if v == d.p.tokenizer.convert_tokens_to_ids(".")
    ]
    if len(ends) != len(terms) or ends[-1] >= 255:
        raise ValueError("Prompt spans")
    with d.torch.inference_mode():
        o = d.m(**batch)
    logits = o.logits.sigmoid().numpy()
    boxes = o.pred_boxes.numpy()
    if not np.isfinite(boxes).all() or not np.isfinite(logits).all():
        raise ValueError("Bad detector output")
    stop = {
        d.p.tokenizer.convert_tokens_to_ids(k)
        for k in ["the", "with", "to", "a", "on", "in", "of", "at", "and"]
    }
    for p, b in zip(logits, boxes, strict=True):
        groups = []
        for l, r in zip([0, *ends[:-1]], ends, strict=True):
            tokens = [j for j in range(l + 1, r) if ids[j] not in stop] or [l + 1]
            m = p[:, tokens]
            score = np.sqrt(m.mean(1) * m.max(1))
            groups.append(_detector.candidates(b, score, 8))
        yield groups
