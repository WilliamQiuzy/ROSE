from __future__ import annotations

import numpy as np

from . import optical_flow as _optical_flow


def localize(cues, k, x):
    key = "first" if k <= 1 else "last" if k >= 6 else "middle"
    p = cues[key]["prob"]
    m = np.interp(x, [1 / 6, 0.5, 5 / 6], p[:3])
    return float(
        np.clip(0.36 * np.log((m + 0.05) / (np.mean(p[:3]) + 0.05)), -0.3, 0.3)
    )


def link_cost(chain, node, bank, indices):
    """Allow real fast motion. Penalize jumps after occlusion and changed appearance."""
    prev = chain[-1]
    a, b = (prev["box"], node["box"])
    first = chain[0]
    gap = node["slot"] - prev["slot"]
    start, end = (indices[prev["slot"]], indices[node["slot"]])
    if end <= start:
        raise ValueError("Clock drift")
    texture = float(node["hist"] @ prev["hist"])
    identity = float(node["hist"] @ first["hist"])
    log_size = np.abs(np.log(b[2:] / a[2:])).mean()
    delta = np.linalg.norm(a[:2] - b[:2])
    if log_size > 1.2 or delta > 0.55 or (texture < 0.18 and delta > 0.14):
        return None
    if "future" not in prev:
        prev["future"] = {}
    if end not in prev["future"]:
        prev["future"][end] = _optical_flow.predict(bank, a, start, end)
    flow = prev["future"][end]
    error = delta if flow is None else np.linalg.norm(flow - b[:2])
    width = 0.05 + 0.3 * min(a[2], b[2])
    accel = 0.0
    if len(chain) > 1:
        older = chain[-2]
        velocity = (a[:2] - older["box"][:2]) / (start - indices[older["slot"]])
        accel = np.linalg.norm(b[:2] - a[:2] - velocity * (end - start))
    return float(
        0.41 * (1 - texture)
        + 0.24 * (1 - identity)
        + 0.36 * log_size
        + 0.24 * min(2.0, error / width)
        + 0.21 * min(2.0, accel / width)
        + 0.2 * (gap - 1)
    )


def episode(layers, bank, indices):
    """A path may begin or finish at any observed slot. No extension after exit."""
    frontier = []
    complete = []
    for k, layer in layers:
        frontier = [(v, c) for v, c in frontier if k - c[-1]["slot"] <= 3]
        nxt = []
        for d in layer:
            beam = [(d["gain"], [d])]
            for value, chain in frontier:
                cost = link_cost(chain, d, bank, indices)
                if cost is not None:
                    beam.append((value + d["gain"] + 0.22 - cost, chain + [d]))
            nxt += sorted(beam, key=lambda z: -z[0])[:3]
        frontier.extend(nxt)
        complete.extend(
            (
                (v, c)
                for v, c in nxt
                if len(c) >= 2 and c[-1]["slot"] - c[0]["slot"] >= 1
            )
        )
    if not complete:
        return None
    return max(complete, key=lambda z: z[0])
