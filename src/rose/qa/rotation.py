from __future__ import annotations

import itertools
import re

import numpy as np

from . import detector as _detector
from . import geometry as _geometry
from . import language as _language
from . import measurements as _measurements
from . import motion as _motion
from . import prompts as _prompts


def plan(q):
    if "ego4d/" in q["media"] or "videos_synthetic/" in q["media"]:
        return None
    text = q["question"].lower()
    if re.search(
        "\\b(how many|camera|first|last|end|beginning|before|after|initially|screen)\\b",
        text,
    ):
        return None
    if not re.search("\\b(?:turn\\w*|rotat\\w*|spin\\w*|clockwise)\\b", text):
        return None
    words = {str(v).strip().lower() for v in q["choices"].values()}
    if {"clockwise", "counter-clockwise"} <= words:
        kind = "spin"
    elif {"left", "right"} <= words and ("perspective" in text or "turn" in text):
        kind = "heading"
    else:
        return None
    name = _detector.phrase(_language.target(text))
    if not name or len(name.split()) > 9:
        return None
    return (kind, name)


def residual(trace, field):
    """Subtract on-surface motion from silhouette motion over identical intervals.

    In right/down/forward camera coordinates, a positive turn about +Y moves
    the near side of a rigid object toward negative X relative to its center.
    The observable is dimensionless and approximate, not a rotation angle.
    """
    start = int(trace[0, 0])
    if int(trace[-1, 0]) - start != len(field) or not np.all(np.diff(trace[:, 0]) > 0):
        raise ValueError("Inconsistent support")
    body = center = coverage = 0.0
    spans = 0
    for a, b in itertools.pairwise(trace):
        dx = field[int(a[0]) - start : int(b[0]) - start, 0, 0]
        valid = np.isfinite(dx)
        if valid.mean() < 0.8:
            continue
        width = 0.5 * (a[3] + b[3])
        if width < 0.035 or abs(np.log(b[3] / a[3])) > 0.7:
            continue
        body += float(np.mean(dx[valid]) * len(dx) / width)
        center += float((b[1] - a[1]) / width)
        coverage += len(dx)
        spans += 1
    if spans < 2 or coverage < 0.65 * len(field):
        return None
    return {
        "center": center,
        "body": body,
        "span_count": spans,
        "coverage": coverage / len(field),
    }


def observe(reader, q, edge, kind):
    a, b, r = edge["operands"]
    bounds = [
        reader.ask(
            f"\nCompare the two integers {a} and {n}. Fill in the blank in {a} _ {n} using only <, = or >."
            + _prompts.END
            + str(a),
            _prompts.OPS,
        )
        for n in (b - r, b + r)
    ]
    op = _prompts.combine(reader, *(z["token"] for z in bounds), precise=True)
    words = (
        ("counter-clockwise", "no rotation", "clockwise")
        if kind == "spin"
        else ("left", "no turn", "right")
    )
    legend = "\n".join(
        (f"{k.strip()} means {v}" for k, v in zip(_prompts.OPS, words, strict=True))
    )
    text = (
        "\nDecode this turn indicator using the exact legend.\n"
        + legend
        + "\nOutput only the meaning of "
        + op["token"]
        + _prompts.END
        + "The indicator"
        + op["token"]
        + " means"
    )
    word = reader.generate(text, 8)
    term = word["token"].strip(' "“”')
    prompt = (
        "\n"
        + q["question"]
        + "\n"
        + _prompts.options(q)
        + "\nFirst describe only the subject's change of heading."
        + _prompts.END
        + term
        + _prompts.NEXT
        + "Use that observation to answer the question. An object can travel straight without turning. Check the video for straight travel versus standing still or an absent object.\n"
        + _prompts.options(q)
        + "\nAnswer with one letter."
        + _prompts.END
    )
    return {
        "inputs": [a, b, r],
        "bounds": bounds,
        "op": op,
        "word": word,
        "result": reader.ask(prompt, _prompts.LETTERS),
    }


def run(reader, q, trace, bank, aspect, presence, kind, name):
    evidence = {
        "name": name,
        "source": None,
        "kind": kind,
        "presence": presence,
        "data": {},
        "edges": {},
        "calls": {},
        "reads": {},
    }
    if (
        trace is None
        or len(trace) < 3
        or trace[-1, 0] - trace[0, 0] < 0.4 * len(bank)
        or (np.median(trace[:, 5]) < 0.2)
    ):
        return evidence
    if presence["token"] == " absent" and presence["confidence"] >= 0.98:
        return evidence
    data = residual(trace, _geometry.tape(bank, trace, aspect))
    if data is None:
        return evidence
    evidence["data"] = data
    cue = reader.ask(
        f"\nWatch the {name}. Does it actually change its heading or spin? Do not count straight travel, camera motion or merely moving its limbs. Answer yes or no."
        + _prompts.END
        + "Answer:",
        (" yes", " no"),
    )
    evidence["rotation"] = cue
    width = 0.32
    if cue["confidence"] >= 0.8:
        width = 0.18 if cue["token"] == " yes" else 0.55
    for arm, radius in (("rotation", 0.32), ("extended", width)):
        spec = _motion.operand(
            "lateral", data["center"], data["body"], radius, "surface"
        )
        edge = _measurements.edge("surface", spec)
        evidence["edges"][arm] = edge
        evidence["calls"][arm] = arm
        evidence["reads"][arm] = observe(reader, q, edge, kind)
    return evidence
