from __future__ import annotations

import re

import numpy as np

from . import detector as _detector
from . import frame as _frame
from . import motion as _motion
from . import observations as _observations


def count_type(text):
    t = text.lower()
    if _frame.frame_type(text) != "count" or "how many" not in t:
        return None
    if re.search("\\b(?:anti[- ]?|counter[- ]?)?clockwise\\b", t):
        return "spin"
    if not re.search("\\bto (?:the |their )?(?:left|right)\\b", t):
        return "general"
    if re.search("\\b(?:fac(?:e|ing)|turns?|turning|hand|foot|own)\\b", t):
        return "general"
    return "translation"


def stems(text):
    exclude = {
        "are",
        "the",
        "can",
        "how",
        "many",
        "with",
        "direction",
        "left",
        "right",
        "into",
        "times",
        "step",
        "steps",
        "time",
        "from",
        "her",
        "his",
        "their",
        "take",
        "does",
        "did",
        "moving",
        "move",
        "going",
        "they",
        "there",
        "this",
    }
    common = {"man", "men", "boy", "woman", "women", "person", "people", "girl"}
    words = set()
    for k in re.findall("[a-z]+", text.lower()):
        if k not in exclude and len(k) > 2:
            words.add("person" if k in common else k.rstrip("s"))
    return words


def boxes(words, observations):
    out = {}
    for name, bank in observations.items():
        if not words.intersection(stems(name)):
            continue
        for slot, values in bank.items():
            pool = out.setdefault(int(slot), [])
            for t in values["objects"]:
                if t["p"] < 0.21 or np.prod(t["box"][2:]) > 0.6:
                    continue
                if all(_detector.iou(t["box"], z["box"]) < 0.6 for z in pool):
                    pool.append(t)
    return {i: records for i, records in out.items() if records}


def group(q, record, bank):
    """Estimate population transport against the simultaneous exterior of the group."""
    pool = boxes(stems(q["question"]), record["observations"])
    if len(pool) < 2:
        return None
    samples = {record["indices"][k]: v for k, v in pool.items()}
    pairs = []
    for i, p in enumerate(bank):
        k = min(samples, key=lambda j: abs(i + 0.5 - j))
        if abs(i + 0.5 - k) > 3 or len(p) < 10:
            continue
        z = p[:, :2] if i >= k else p[:, 2:]
        outside = np.ones(len(z), dtype=bool)
        velocities = []
        for item in samples[k]:
            box = item["box"]
            d = np.abs(z - box[:2])
            size = np.maximum(0.025, box[2:])
            outside &= (d > 0.56 * size).any(1)
            center = _observations.sensor(p, (d < 0.42 * size).all(1), 3)
            if center is not None:
                velocities.append(center[0])
        background = _observations.sensor(p, outside, 8)
        if velocities and background is not None:
            pairs.append((np.median(velocities), background[0]))
    if len(pairs) < max(4, 0.27 * len(bank)):
        return None
    fg, bg = np.array(pairs).T
    speed = fg - bg
    delta = np.sum(np.clip(speed, -0.1, 0.1))
    if abs(delta) < max(0.035, 0.32 * abs(speed).sum()):
        return None
    return dict(
        n=len(pairs),
        slots=len(pool),
        scene=_motion.operand(
            "lateral", float(bg.sum() + delta), bg.sum(), 0.025, "population"
        ),
        image=_motion.operand("lateral", fg.sum(), 0, 0.025, "population image"),
    )
