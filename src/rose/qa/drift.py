from __future__ import annotations

import numpy as np

from . import motion as _motion


def robust_drift(t, x):
    c = np.array(t, dtype=float)
    v = np.array(x, dtype=float)
    if (
        len(v) < 2
        or v.shape != c.shape
        or (not np.isfinite(c).all())
        or (not np.isfinite(v).all())
        or (np.diff(c) <= 0).any()
    ):
        raise ValueError("Invalid observation times")
    i, j = np.triu_indices(len(v), 1)
    slope = np.median((v[j] - v[i]) / (c[j] - c[i]))
    return float(slope * (c[-1] - c[0]))


def measure(path, ticks, field, image):
    slots = path[:, 0].astype(int)
    t = np.asarray(ticks)[slots]
    dx = robust_drift(t, path[:, 1])
    width = np.median(path[:, 3])
    if len(field) != slots[-1] - slots[0]:
        raise ValueError("Changed time base")
    valid = np.isfinite(field[:, :, 0]).all(axis=1)
    if valid.mean() < 0.7:
        raise ValueError("Insufficient joint support")
    step = field[valid, :, 0]
    body, wide, near = step.T
    residual = body - near
    mid = np.median(residual)
    mad = np.median(np.abs(residual - mid))
    cap = max(0.003, 4 * mad)
    clean = np.clip(residual, mid - cap, mid + cap)
    radius = np.clip(0.12 * width, 0.025, 0.065)
    tol = (
        radius
        + min(0.04, 1.5 * mad * np.sqrt(len(step)))
        + min(0.025, abs(near.sum() - wide.sum()) * 0.25)
    )
    delta = float(clean.sum())
    cumulative = np.r_[0, np.cumsum(np.where(valid, field[:, 2, 0], 0))]
    center = robust_drift(t, path[:, 1] - cumulative[slots - slots[0]])
    if image:
        val = _motion.operand("lateral", dx, 0, radius, "screen")
    else:
        val = _motion.operand("lateral", delta, 0, tol, "matched")
    alt = _motion.operand("lateral", center, 0, tol, "centers")
    return (
        val,
        alt,
        dict(
            dx=dx,
            body=float(body.sum()),
            near=float(near.sum()),
            wide=float(wide.sum()),
            coverage=float(valid.mean()),
            steps=len(step),
            scatter=float(mad),
            interval=[int(t[0]), int(t[-1])],
        ),
    )
