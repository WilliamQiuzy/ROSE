from __future__ import annotations

import re
from collections import defaultdict

import numpy as np


def relation(question):
    match = re.search(
        "(?:situated (?:to the )?|fit )(left of|right of|behind|in front of|above|below) the (.+?)[.?]",
        question,
        re.IGNORECASE,
    )
    if match is None:
        raise ValueError(question)
    thing = re.match("Can the (.+?) fit ", question)
    return (thing[1] if thing else "", *match.groups())


def collect(items):
    grouped = defaultdict(set)
    for q in items:
        if q["split"] == "configuration":
            continue
        item, _, name = relation(q["question"])
        grouped[q["media"]].add(name)
        if item:
            grouped[q["media"]].add(item)
    return grouped


def detect(detector, image, names):
    names = sorted(names)
    text = ". ".join(names) + "."
    batch = detector.p(
        images=image,
        text=text,
        return_tensors="pt",
        size={"shortest_edge": 720, "longest_edge": 960},
    )
    ids = batch.input_ids[0].tolist()
    stops = [
        i
        for i, x in enumerate(ids)
        if x == detector.p.tokenizer.convert_tokens_to_ids(".")
    ]
    if len(stops) != len(names) or stops[-1] >= 255:
        raise ValueError("Unaligned name tokens")
    with detector.torch.inference_mode():
        out = detector.m(**batch)
    boxes = out.pred_boxes[0].numpy()
    scores = out.logits[0].sigmoid().numpy()
    found = {}
    for name, a, b in zip(names, [0, *stops[:-1]], stops, strict=True):
        weights = scores[:, a + 1 : b].mean(1)
        i = int(weights.argmax())
        x, y, w, h = boxes[i]
        found[name] = {
            "xyxy": np.clip([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 0, 1)
            .round(5)
            .tolist(),
            "confidence": round(float(weights[i]), 5),
        }
    return found
