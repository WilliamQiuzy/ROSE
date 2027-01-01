from __future__ import annotations

import math
import re

import numpy as np

from . import detector as _detector
from . import optical_flow as _optical_flow
from . import parallax_bind as _parallax_bind
from . import tracks as _tracks


def role(name):
    if re.search("\\bin the background\\b", name):
        return "rear"
    if re.search("\\bon the ground\\b", name):
        return "ground"
    if re.search("\\breal\\b", name):
        return "context"
    if re.search("\\b(?:holding|with)\\b", name):
        return "owner"
    if "closest to" in name:
        return "front"
    return "subject"


def noun_groups(terms, kind):
    if kind == "owner":
        return [
            i
            for i, t in enumerate(terms)
            if i == 0
            or t in terms[0].split(" with ")[0].split(" holding ")[0].split()
            or t == "person"
        ]
    if terms[0] == "biker":
        return [0, 1]
    return list(range(len(terms)))


def fuse(terms, detections, kind):
    groups = noun_groups(terms, kind)
    boxes = []
    for i in groups:
        for d in detections[i]:
            if d["p"] < 0.125:
                continue
            hit = next(
                (n for n in boxes if _detector.iou(d["box"], n["box"]) > 0.6), None
            )
            if hit is None:
                hit = {"box": d["box"], "p": d["p"], "exact": 0.0, "noun": 0.0}
                boxes.append(hit)
            name = "exact" if i == 0 else "noun"
            hit[name] = max(hit[name], d["p"])
            if d["p"] > hit["p"]:
                hit.update(box=d["box"], p=d["p"])
    props = [
        d
        for i, obs in enumerate(detections)
        if i not in groups
        for d in obs
        if d["p"] >= 0.18
    ]
    return (boxes, props)


def attach(box, props):
    best = 0.0
    for p in props:
        x, y, w, h = p["box"]
        if w * h > 0.6 * box[2] * box[3] or y > box[1] + 0.3 * box[3]:
            continue
        error = np.abs((box[:2] - [x, y]) / box[2:])
        best = max(best, p["p"] * float(np.exp(-2.0 * (error @ error))))
    return best


def layer_score(d, candidates, kind):
    x, y, w, h = d["box"]
    if kind in ("subject", "owner"):
        return 0.0
    others = [
        r["box"]
        for r in candidates
        if r is not d and r["p"] >= 0.2 and (_detector.iou(d["box"], r["box"]) < 0.27)
    ]
    size = math.sqrt(w * h)
    largest = max((math.sqrt(b[2] * b[3]) for b in others), default=size)
    depth = np.clip(math.log(largest / size), -1, 1)
    if kind == "front":
        return float(-0.4 * depth + 0.15 * y)
    if kind == "ground":
        return 0.35 * y + 0.16 * min(h, 0.5)
    if kind == "context":
        return float(0.9 * (0.5 - y) - 0.15 * abs(x - 0.5))
    return float(0.65 * depth + 0.3 * (0.5 - y) - 0.9 * size)


def layers(entry, pictures, cues, kind):
    result = []
    for j, det in enumerate(entry["obs"]):
        cand, props = fuse(entry["meta"]["terms"], det, kind)
        layer = []
        for d in cand:
            b = np.array(d["box"], float)
            gain = 1.05 * d["p"] + 0.4 * d["exact"] - 0.22
            geom = layer_score(d, cand, kind)
            owner = attach(b, props) if kind == "owner" else 0.0
            location = _parallax_bind.localize(cues, j, b[0])
            if kind == "ground":
                if d["exact"] < 0.15 or b[2] > 0.65:
                    continue
                gain = 1.65 * d["exact"] + 0.35 * d["p"] - 0.16
            if kind == "owner":
                peak = max(n["exact"] for n in cand)
                if peak >= 0.19 and d["exact"] < 0.85 * peak:
                    continue
                gain += 1.4 * d["exact"] - 0.2
            gain += geom + 1.1 * owner + 0.12 * location
            try:
                hist, _ = _tracks.patch(pictures[j], b)
            except ValueError:
                continue
            layer.append(
                {
                    "box": b,
                    "hist": hist,
                    "slot": j,
                    "gain": gain,
                    "score": geom,
                    "p": d["p"],
                    "owner": owner,
                }
            )
        result.append((j, layer))
    return result


def continuous(chain, bank, indices):
    """Avoid linking a departure at one border directly to another instance."""
    runs = [[chain[0]]]
    for node in chain[1:]:
        prev = runs[-1][-1]
        a, b = (prev["box"], node["box"])
        f, g = (indices[prev["slot"]], indices[node["slot"]])
        forecasts = []
        for x, y, i, j in ((a, b, f, g), (b, a, g, f)):
            loc = _optical_flow.predict(bank, x, i, j)
            if loc is not None:
                forecasts.append(np.linalg.norm(loc - y[:2]))
        if min(a[2], b[2]) > 0.03 and max(abs(np.log(a[2:] / b[2:]))) < 0.3:
            obs = [
                np.median(p[:, 2:] - p[:, :2], axis=0)
                for p in bank[f:g]
                if len(p) >= 20
            ]
            if len(obs) == g - f:
                forecasts.append(np.linalg.norm(a[:2] + np.sum(obs, axis=0) - b[:2]))
        error = min(forecasts) if forecasts else np.linalg.norm(a[:2] - b[:2])
        if (
            error > max(0.085, 0.7 * min(a[2], b[2]))
            or abs(math.log(a[3] / b[3])) > 1.0
        ):
            runs.append([])
        runs[-1].append(node)
    eligible = [seq for seq in runs if len(seq) > 1]
    if not eligible:
        return []

    def quality(seq):
        return sum(
            z["p"] + z["owner"] + 0.3 * z["score"] + 0.15 * min(z["box"][3], 0.5)
            for z in seq
        )

    return max(eligible, key=quality)


def episode(entry, pictures, cues, kind, bank):
    layers_ = layers(entry, pictures, cues, kind)
    best = _parallax_bind.episode(layers_, bank, entry["indices"])
    if best is None:
        return None
    _, chain = best
    chain = continuous(chain, bank, entry["indices"])
    if not chain:
        return None
    return {
        "track": {str(p["slot"]): p["box"].tolist() for p in chain},
        "depth_score": float(np.median([p["score"] for p in chain])),
        "attachment": max(p["owner"] for p in chain),
        "p": float(np.median([p["p"] for p in chain])),
        "slots": [d["slot"] for d in chain],
    }
