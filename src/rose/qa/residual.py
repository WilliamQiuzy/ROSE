from __future__ import annotations

import numpy as np

from . import motion as _motion

REGIMES = ("transport", "local", "fused", "dispersion")


def pair(field, ref=2):
    body = field[:, 0]
    context = field[:, ref]
    mask = np.isfinite(body[:, 0]) & np.isfinite(context[:, 0])
    if mask.sum() < max(4, len(mask) * 0.65):
        return None
    return (body[mask], context[mask])


def feature(track, field, ref=2):
    if len(track) < 2 or not len(field):
        return None
    matched = pair(field, ref)
    if matched is None:
        return None
    b, s = matched
    if np.median(track[:, 5]) < 0.2:
        return None
    step = b[:, 0] - s[:, 0]
    mid = np.median(step)
    radius = max(0.003, 4.0 * np.median(abs(step - mid)))
    value = np.clip(step, mid - radius, mid + radius)
    width = np.median(track[:, 3])
    return dict(
        body=float(b[:, 0].sum()),
        camera=float(s[:, 0].sum()),
        center=float(track[-1, 1] - track[0, 1]),
        smooth=float(value.sum()),
        width=float(width),
        scatter=float(np.median(abs(step - mid)) * np.sqrt(len(step))),
        support=len(step),
        growth=float(np.log(np.prod(track[-1, 3:5] / track[0, 3:5])) * 0.5),
        body_scale=float(b[:, 2].sum()),
        camera_scale=float(s[:, 2].sum()),
    )


def measurement(track, field, regime):
    if regime not in REGIMES:
        raise ValueError("Unknown geometry")
    feat = feature(track, field, 1 if regime == "transport" else 2)
    if not feat:
        return None
    background = feat["camera"]
    obj = feat["body"]
    center = feat["center"]
    tol = np.clip(0.08 * feat["width"], 0.021, 0.048)
    if regime in ("transport", "local"):
        return _motion.operand("lateral", obj, background, tol, regime)
    distance = abs(obj - center)
    blend = 0.3 if distance < max(0.08, feat["width"] * 0.25) else 0.05
    camera = 0.9 * background
    if regime == "dispersion":
        tol += min(0.033, feat["scatter"] * 2)
        obj = background + feat["smooth"]
    return _motion.operand(
        "lateral", obj * (1 - blend) + blend * center, camera, tol, regime
    )
