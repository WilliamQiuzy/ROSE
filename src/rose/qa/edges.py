from __future__ import annotations

import numpy as np


def supports(builder, frames):
    """Extra normalized (center x,y,width,height) for association, outside ROSE/1."""
    output = {}
    for k, state in builder._tracks.items():
        rows = {}
        for obs in state.observations:
            h, w = frames[obs.frame_idx].shape[:2]
            y, x, b, r = map(int, obs.bbox)
            if not (0 <= x <= r < w and 0 <= y <= b < h) or str(obs.frame_idx) in rows:
                raise ValueError("Invalid frame support")
            rows[str(obs.frame_idx)] = [
                (x + r + 1) / (2 * w),
                (y + b + 1) / (2 * h),
                (r - x + 1) / w,
                (b - y + 1) / h,
            ]
        output[str(k)] = rows
    return output


def associate(path, scene, support):
    """At least three simultaneous overlaps, a unique winner and a temporal baseline."""
    ranked = []
    if path is None or len(path) < 3:
        return None
    slots = path[:, 0].astype(int)
    n = scene["metadata"]["num_frames"]
    for t in scene["tracks"]:
        k = str(t["object_id"])
        boxes = support[k]
        ix = np.array([i for i, j in enumerate(slots) if str(j) in boxes], int)
        if len(ix) < 3:
            continue
        x = path[ix, 1:5]
        y = np.array([boxes[str(j)] for j in slots[ix]])
        overlap = np.prod(
            np.maximum(
                0,
                np.minimum(x[:, :2] + x[:, 2:] / 2, y[:, :2] + y[:, 2:] / 2)
                - np.maximum(x[:, :2] - x[:, 2:] / 2, y[:, :2] - y[:, 2:] / 2),
            ),
            axis=1,
        )
        iou = overlap / (x[:, 2:].prod(1) + y[:, 2:].prod(1) - overlap)
        good = slots[ix[iou >= 0.4]]
        if len(good) >= 3 and good[-1] - good[0] >= 0.4 * (n - 1):
            ranked.append(
                (float(iou.sum() / len(path)), k, int(good[0]), int(good[-1]))
            )
    ranked.sort(reverse=True)
    if (
        not ranked
        or ranked[0][0] < 0.44
        or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.1)
    ):
        return None
    score, k, lo, hi = ranked[0]
    return {"node": k, "iou": score, "start": lo, "end": hi}


def displacement(values):
    n = max(1, len(values) // 5)
    return np.median(values[-n:], axis=0) - np.median(values[:n], axis=0)


def measure(link, scene, support):
    """Return a subject-minus-reference X displacement in units of subject depth.

    Require two independent, stable reference nodes. Check the orientation of
    every stored edge against simultaneous node centroids before using it.
    """
    k = link["node"]
    nodes = {str(t["object_id"]): t for t in scene["tracks"]}
    track = nodes[k]
    slots = sorted(map(int, support[k]))
    times = {
        z["t"]: i
        for i, z in zip(slots, track["F_k"], strict=True)
        if link["start"] <= i <= link["end"]
    }
    if len(times) < 6:
        return None
    coords = {
        i: {z["t"]: np.asarray(z["c"]) for z in t["F_k"]} for i, t in nodes.items()
    }
    center = np.stack([coords[k][t] for t in times])
    depth = float(np.median(center[:, 2]))
    if depth <= 0 or not np.isfinite(depth):
        return None
    references = []
    for e in scene["edges"]:
        a, b = (str(e["source"]), str(e["target"]))
        if k not in (a, b):
            continue
        ref = b if k == a else a
        sign = -1 if k == a else 1
        items = [x for x in e["samples"] if x[0] in times and x[4] > 0]
        if len(items) < max(5, 0.65 * len(times)):
            continue
        stamps = [x[0] for x in items]
        if times[stamps[-1]] - times[stamps[0]] < 0.6 * (link["end"] - link["start"]):
            continue
        other = np.stack([coords[ref][t] for t in stamps])
        expected = np.stack([coords[k][t] for t in stamps]) - other
        relative = (
            np.array([x[1:4] for x in items])
            * np.array([sign * x[4] for x in items])[:, None]
        )
        if not np.allclose(relative, expected, atol=1e-05, rtol=1e-05):
            raise ValueError("Inconsistent co-visible edge")
        if np.linalg.norm(displacement(other)) > 0.045 * depth:
            continue
        references.append((ref, float(displacement(relative)[0] / depth)))
    if len(references) < 2:
        return None
    shifts = np.array([v for _, v in references])
    dx = float(np.median(shifts))
    scatter = float(np.median(np.abs(shifts - dx)))
    if scatter > 0.025 or abs(dx - displacement(center)[0] / depth) > 0.07:
        return None
    tol = float(np.clip(0.15 * track["extent"][0] / depth, 0.024, 0.06) + scatter)
    return {
        "axis": "lateral",
        "a": dx,
        "b": 0.0,
        "threshold": tol,
        "channel": "co-visible",
        "references": [k for k, _ in references],
    }
