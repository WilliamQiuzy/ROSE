from __future__ import annotations

import re

import numpy as np

from . import subjects as _subjects


def sensor(xy, mask, k=4):
    if np.count_nonzero(mask) < k:
        return None
    pts = xy[mask]
    delta = pts[:, 2:] - pts[:, :2]
    center = np.median(delta, axis=0)
    mad = np.linalg.norm(delta - center, axis=1)
    ok = mad < max(0.004, 2.5 * np.median(mad))
    if ok.sum() < k:
        return None
    return np.median(delta[ok], axis=0).astype(float)


def field(xy, box):
    pos = xy[:, :2]
    dx = np.abs(pos - box[:2])
    shape = np.maximum(0.025, box[2:])
    fg = (dx < 0.39 * shape).all(1)
    bg = (dx > 0.56 * shape).any(1)
    edge = (np.abs(pos - 0.5) > [0.36, 0.4]).any(1)
    return dict(
        body=sensor(xy, fg),
        surround=sensor(xy, bg, 8),
        edge=sensor(xy, bg & edge, 6),
        low=sensor(xy, bg & (pos[:, 1] > 0.57), 5),
        background=sensor(xy, edge, 6),
        upper=sensor(xy, pos[:, 1] < 0.55, 10),
    )


def net(values):
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return None
    median = np.median(x, axis=0)
    bound = np.maximum(0.004, 4.0 * np.median(abs(x - median), axis=0))
    stable = np.clip(x, median - bound, median + bound)
    return dict(
        total=x.sum(0).tolist(),
        robust=stable.sum(0).tolist(),
        path=abs(stable).sum(0).tolist(),
        n=len(x),
    )


def paired(rows, ref):
    common = [
        (r["body"], r[ref])
        for r in rows
        if r["body"] is not None and r[ref] is not None
    ]
    if not common:
        return None
    body, scene = np.asarray(common).transpose(1, 0, 2)
    return dict(
        body=net(body), scene=net(scene), delta=net(body - scene), n=len(common)
    )


def binding(obs, indices):
    """Use the named detections only, falling back to a regional measurement marked as such."""
    hits = []
    for slot, x in zip(_subjects.SLOTS, obs, strict=True):
        if x["named"]:
            b = max(
                x["named"],
                key=lambda z: z["p"] * min(1.0, np.sqrt(np.prod(z["box"][2:])) / 0.21),
            )
            hits.append((indices[slot], b["box"], b["p"]))
    box = [0.5, 0.5, 0.53, 0.61]
    if len(hits) >= 2:
        times, coords, _ = zip(*hits)
        start, end = (times[0], times[-1])
        boxes = np.array(
            [
                np.interp(np.arange(start, end + 1), times, col)
                for col in np.array(coords).T
            ]
        ).T
    else:
        start, end = (0, indices[-1])
        if hits:
            box = hits[0][1]
        boxes = np.tile(box, (end - start + 1, 1)).astype(float)
    return dict(
        n=len(hits),
        support=[float(a["confidence"]) for a in obs],
        start=start,
        end=end,
        boxes=boxes,
    )


def observe(bank, indices, obs):
    z = binding(obs, indices)
    boxes = z.pop("boxes")
    a, b = (z["start"], z["end"])
    rows = [field(x, box) for x, box in zip(bank[a:b], boxes[:-1], strict=True)]
    z["track"] = boxes.tolist()
    z["dx"] = float(boxes[-1, 0] - boxes[0, 0]) if z["n"] >= 2 else None
    z["dy"] = float(boxes[-1, 1] - boxes[0, 1]) if z["n"] >= 2 else None
    z["width"] = float(np.median(boxes[:, 2]))
    size = np.sqrt(boxes[:, 2] * boxes[:, 3])
    z["growth"] = float(np.log(size[-1] / size[0])) if z["n"] >= 2 else None
    z["body"] = net([r["body"] for r in rows if r["body"] is not None])
    for k in ("surround", "edge", "low", "background", "upper"):
        z[k] = paired(rows, k)
    return z


def turns(text):
    """Constrain yaw measurements to explicit turns of the observer."""
    s = text.lower()
    return bool(
        re.search(
            "\\b(?:turns?|turned|turning|pan(?:ned|s|ning)?|rotates?|rotated|rotating)\\b",
            s,
        )
        and re.search(
            "\\b(?:person|wearer|camera|camerman|artist|cook|he|she|they|man|woman|worker)\\b",
            s,
        )
        and (
            not re.search(
                "\\b(?:his|her|their|hand|hands|knob|key|handle|knife|food|spoon|steering|head of|doorknob|faucet|wrist)\\b",
                s,
            )
        )
    )


def camera(bank):
    steps = []
    for p in bank:
        y = p[:, 1]
        top = sensor(p, y < 0.55, 10)
        wide = sensor(p, (abs(p[:, 0] - 0.5) > 0.27) & (y < 0.8), 8)
        if top is None and wide is None:
            steps.append(None)
        else:
            steps.append(float(np.median([v[0] for v in [top, wide] if v is not None])))
    return steps
