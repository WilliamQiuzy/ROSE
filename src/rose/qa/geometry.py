from __future__ import annotations

import numpy as np


def fit(points, center, aspect, weight=None):
    """Robust planar similarity. One unit along each axis is one frame width.

    Return dx, dy in normalized screen units, log magnification, clockwise
    image angle in radians, residual in widths, effective support and spread.
    """
    if len(points) < 6:
        return None
    if not np.isfinite(aspect) or aspect <= 0:
        raise ValueError("Invalid aspect")
    units = np.array([1.0, 1.0 / aspect])
    x = (points[:, :2] - center) * units
    y = (points[:, 2:] - center) * units
    base = np.ones(len(x)) if weight is None else np.asarray(weight, dtype=float)
    w = base
    for iteration in range(3):
        if w.sum() <= 0 or w.sum() ** 2 < 5 * (w @ w):
            return None
        p = w / w.sum()
        c, d = (p @ x, p @ y)
        a = x - c
        b = y - d
        dist = p @ (a[:, 0] ** 2 + a[:, 1] ** 2)
        if dist < 1e-06:
            return None
        real = p @ (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]) / dist
        imag = p @ (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / dist
        R = np.array([[real, imag], [-imag, real]])
        error = np.linalg.norm(b - a @ R, axis=1)
        if iteration != 2:
            bound = max(0.0018, 2.5 * np.median(error))
            w = base / (1 + (error / bound) ** 2) ** 2
    zoom = np.hypot(real, imag)
    if not 0.55 < zoom < 1.8:
        return None
    dx, dy = (d - c @ R) / units
    return np.array(
        [
            dx,
            dy,
            np.log(zoom),
            np.arctan2(imag, real),
            p @ error,
            1 / (p @ p),
            np.sqrt(dist),
        ]
    )


def foreground(step, box, aspect):
    pos = step[:, :2]
    center = box[:2]
    half = np.maximum(0.02, 0.5 * box[2:])
    norm = np.abs(pos - center) / half
    inside = np.max(norm, axis=1) < 0.85
    outside = np.max(norm, axis=1) > 1.16
    local = pos[outside] - center
    distance = local[:, 0] ** 2 + (local[:, 1] / aspect) ** 2
    sigma = max(0.14, half[0], half[1] / aspect)
    weights = 1 / (1 + distance / sigma**2) ** 2
    return [
        fit(step[inside], center, aspect),
        fit(step[outside], center, aspect),
        fit(step[outside], center, aspect, weights),
    ]


def series(values):
    empty = np.full(7, np.nan)
    return np.array([[r if r is not None else empty for r in step] for step in values])


def predict(box, steps):
    xy = np.array(box[:2], dtype=float)
    half = np.maximum(0.02, np.asarray(box[2:]) * 0.43)
    valid = 0
    for step in steps:
        nearby = (np.abs(step[:, :2] - xy) < half).all(1)
        if nearby.sum() >= 5:
            shift = step[nearby, 2:] - step[nearby, :2]
            xy += np.median(shift, axis=0)
            valid += 1
    return (xy, valid)


def follow(obs, slots, bank):
    """One connected detection path. Penalize unexplained horizontal and scale jumps."""
    poses = []
    for slot, frame in zip(slots, obs, strict=True):
        hits = [z for z in frame["named"] if z["p"] >= 0.12][:4]
        if hits:
            poses.append((slot, hits))
    if len(poses) < 2:
        return None
    history = []
    for j, (slot, options) in enumerate(poses):
        if j:
            prev, candidates = poses[j - 1]
            proposals = [predict(p["box"], bank[prev:slot]) for p in candidates]
        scores = []
        for z in options:
            box = np.array(z["box"])
            own = np.log(z["p"]) + 0.18 * np.log(max(0.005, box[2] * box[3]))
            if not j:
                scores.append((own, None))
                continue
            costs = []
            for (xy, n), cand, (score, _) in zip(
                proposals, candidates, history[-1], strict=True
            ):
                before = np.array(cand["box"])
                width = np.maximum(0.06, 0.5 * (box[2:] + before[2:]))
                offset = np.linalg.norm((box[:2] - xy) / width)
                size = np.mean(np.abs(np.log(box[2:] / before[2:])))
                reliability = 0.3 + 0.7 * n / (slot - prev)
                costs.append(score - min(4.0, 1.7 * offset * reliability + size))
            k = int(np.argmax(costs))
            scores.append((own + costs[k], k))
        history.append(scores)
    k = int(np.argmax([v for v, _ in history[-1]]))
    path = []
    for (slot, options), edges in zip(reversed(poses), reversed(history), strict=True):
        z = options[k]
        path.append([slot, *z["box"], z["p"]])
        k = edges[k][1]
    return np.array(path[::-1], dtype=float)


def tape(bank, trace, aspect):
    a, b = (int(trace[0, 0]), int(trace[-1, 0]))
    if not 0 <= a < b <= len(bank) or np.any(np.diff(trace[:, 0]) <= 0):
        raise ValueError("Invalid track clock")
    ticks = np.arange(a, b + 1)
    boxes = np.column_stack([np.interp(ticks, trace[:, 0], x) for x in trace[:, 1:5].T])
    return series(
        [
            foreground(step, box, aspect)
            for step, box in zip(bank[a:b], boxes[:-1], strict=True)
        ]
    )
