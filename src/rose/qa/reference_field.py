from __future__ import annotations

import itertools

import numpy as np


def horizontal(dx, mask, n=4):
    v = dx[mask]
    if len(v) < n:
        return None
    return float(np.median(v))


def measure(p, box):
    x, y, w, h = box
    u, v = p[:, :2].astype(float).T
    dx = p[:, 2] - u
    inside = (abs(u - x) < max(0.016, 0.43 * w)) & (abs(v - y) < max(0.018, 0.43 * h))
    foot = inside & (v > y + 0.08 * h)
    exterior = (abs(u - x) > max(0.022, 0.56 * w)) | (abs(v - y) > max(0.022, 0.56 * h))
    base = exterior & (abs(v - min(y + 0.4 * h, 0.92)) < 0.14)
    local = exterior & (abs(v - y) < 0.1 + 0.5 * h) & (abs(u - x) < 0.15 + 0.5 * w)
    return {
        "object": horizontal(dx, inside, 3),
        "foot": horizontal(dx, foot, 3),
        "scene": horizontal(dx, exterior, 12),
        "lower": horizontal(dx, exterior & (v > 0.6), 8),
        "base": horizontal(dx, base, 8),
        "near": horizontal(dx, local, 8),
    }


def paired(steps, fg, ref):
    pairs = [(x[fg], x[ref]) for x in steps if x[fg] is not None and x[ref] is not None]
    if not pairs:
        return None
    a, b = np.asarray(pairs).T
    rel = a - b
    center = np.median(rel)
    width = max(0.003, 3.5 * float(np.median(abs(rel - center))))
    return {
        "a": float(a.sum()),
        "b": float(b.sum()),
        "path": float(np.abs(rel).sum()),
        "smooth": float(np.clip(rel, center - width, center + width).sum()),
        "coverage": len(a) / len(steps),
        "support": len(a),
    }


def field(track, bank, indices):
    slots = sorted(map(int, track))
    if len(slots) < 2:
        raise ValueError("Need multiple observations")
    boxes = np.array([track[str(k)] for k in slots])
    if (
        boxes.shape != (len(slots), 4)
        or not np.isfinite(boxes).all()
        or (boxes[:, 2:] <= 0).any()
    ):
        raise ValueError("Invalid box")
    frames = [indices[k] for k in slots]
    steps = []
    pairs = []
    for j, (a, b) in enumerate(itertools.pairwise(frames)):
        if not 0 <= a < b <= len(bank):
            raise ValueError("Non-monotone observation clock")
        current = []
        for i in range(a, b):
            box = boxes[j] + (boxes[j + 1] - boxes[j]) * ((i - a) / (b - a))
            current.append(measure(bank[i], box))
        steps += current
        pairs.append(
            {
                "window": [a, b],
                "dx": float(boxes[j + 1, 0] - boxes[j, 0]),
                "scene": paired(current, "object", "scene"),
                "near": paired(current, "object", "near"),
            }
        )
    exterior = [p["scene"] for p in steps]
    camera = float(sum(exterior)) if all(z is not None for z in exterior) else None
    ratio = np.log(boxes[-1, 2:] / boxes[0, 2:])
    cut = (
        np.maximum(
            abs(boxes[:, 0] - 0.5) + boxes[:, 2] * 0.5,
            abs(boxes[:, 1] - 0.5) + boxes[:, 3] * 0.5,
        )
        > 0.475
    )
    return {
        "window": [frames[0], frames[-1]],
        "count": len(slots),
        "camera": camera,
        "size": np.median(boxes[:, 2:], axis=0).tolist(),
        "cut": float(cut.mean()),
        "delta": (boxes[-1, :2] - boxes[0, :2]).tolist(),
        "scale": float(abs(ratio.mean())),
        "shape": float(abs(ratio[0] - ratio[1])),
        "pairs": pairs,
        **{
            fg + "_" + ref: paired(steps, fg, ref)
            for fg in ("object", "foot")
            for ref in ("base", "lower", "near", "scene")
        },
    }


def residual(bank, cues):
    """A side region is a fallback when the rear instance is inside a large box.
    Use both tails of off-axis relative flow, never the expected travel direction.
    """
    loc = np.array([cues[z]["prob"] for z in ("first", "middle", "last")])
    side = int(loc.mean(0).argmax())
    if (
        side not in (0, 2)
        or np.count_nonzero(loc.argmax(1) == side) < 2
        or loc.mean(0)[side] < 0.38
    ):
        return None
    steps = []
    for p in bank:
        if len(p) < 40:
            steps.append({})
            continue
        u, v = p[:, :2].T
        dx = p[:, 2] - u
        scene = float(np.median(dx))
        mask = (u < 1 / 3 if side == 0 else u > 2 / 3) & (v > 0.1) & (v < 0.9)
        gate = max(0.004, 3.5 * float(np.median(abs(dx - scene))))
        active = mask & (abs(dx - scene) > gate)
        votes = dx[active] - scene
        if len(votes) < 6 or abs(np.sign(votes).mean()) < 0.4 or abs(scene) > 0.012:
            steps.append({})
            continue
        steps.append({"object": float(np.median(dx[active])), "scene": scene})
    z = paired([p or {"object": None, "scene": None} for p in steps], "object", "scene")
    if not z or z["coverage"] < 0.45 or abs(z["smooth"]) < max(0.032, z["path"] * 0.65):
        return None
    return {**z, "side": side, "window": [0, len(bank)]}
