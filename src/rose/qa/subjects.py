from __future__ import annotations

import re

import numpy as np

from . import detector as _detector

SLOTS = (0, 4, 7)


def subject(text):
    name = re.sub(
        "^(?:which|what) (?:way|direction) (?:is|are|did) (?:the )?", "", text.lower()
    )
    name = re.sub(
        " (?:moving|move|driving|rotating|rotate|turn|flying|walking|falling)(?: towards)?(?: at first)?\\?$",
        "",
        name,
    )
    return _detector.phrase(name)


def locate(d, images, name):
    terms = list(dict.fromkeys([name, name.split()[-1], "object"]))
    size = {"shortest_edge": 384, "longest_edge": 384}
    batch = d.p(
        images=images,
        text=[". ".join(terms) + "."] * len(images),
        return_tensors="pt",
        size=size,
    )
    ids = batch.input_ids[0].tolist()
    end = [
        j for j, k in enumerate(ids) if k == d.p.tokenizer.convert_tokens_to_ids(".")
    ]
    if len(end) != len(terms) or end[-1] >= 255:
        raise ValueError("Unexpected spans")
    with d.torch.inference_mode():
        o = d.m(**batch)
    for logits, boxes in zip(
        o.logits.sigmoid().numpy(), o.pred_boxes.numpy(), strict=True
    ):
        if not np.isfinite(logits).all() or not np.isfinite(boxes).all():
            raise ValueError("Bad localizer outputs")
        full = logits[:, 1 : end[0]]
        query = 0.6 * full.mean(1) + 0.4 * full.max(1)
        generic = logits[:, end[-2] + 1 : end[-1]].max(1) if len(end) > 1 else query
        yield {
            "named": _detector.candidates(boxes, query, 5),
            "generic": _detector.candidates(boxes, generic, 3),
            "confidence": float(query.max()),
        }
