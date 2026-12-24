from __future__ import annotations

import re

import numpy as np

from . import observations as _observations

REGIMES = ("image", "scene", "combined", "conservative")


def axis(text, options):
    """Only the unordered axis vocabulary. Never select a letter or score an option."""
    if re.search("\\b(?:turn|rotat\\w*)\\b", text.lower()):
        return None
    words = {str(x).strip().lower().replace("towards ", "toward ") for x in options}
    if {"left", "right"} <= words:
        return "lateral"
    if {"toward the camera", "away from the camera"} <= words:
        return "range"
    return None


def operand(axis, a, b, tol, channel):
    if not np.isfinite([a, b, tol]).all() or tol <= 0:
        raise ValueError("Invalid measurement")
    return dict(
        axis=axis, a=float(a), b=float(b), threshold=float(tol), channel=channel
    )


def quality(z):
    return float(np.median(z["support"]))


def measure(z, kind, policy):
    if policy not in REGIMES:
        raise ValueError("Unknown regime")
    if kind is None:
        return None
    if kind == "range":
        if z["growth"] is None:
            return None
        return operand(kind, z["growth"], 0, 0.085, "log size")
    if kind != "lateral":
        raise ValueError("Unknown axis")
    width = z["width"]
    dx = z["dx"]
    horizon = z["end"] - z["start"]
    refs = [
        (k, z[k])
        for k in ("surround", "edge", "low", "background")
        if z[k] and z[k]["n"] >= 0.4 * horizon
    ]
    raw = z["body"]
    image = raw["total"][0] if raw and raw["n"] >= 0.5 * horizon else None
    if dx is None and image is None:
        return None
    if dx is None:
        dx = image
    if image is None:
        image = dx
    tol = np.clip(0.08 * width, 0.021, 0.048)
    if policy == "image" or not refs:
        return operand(kind, dx, 0, tol, "image")
    name, ref = refs[0]
    obj = ref["body"]["total"][0]
    bg = ref["scene"]["total"][0]
    if policy == "scene":
        return operand(kind, obj, bg, tol, name)
    if policy == "conservative":
        if z["n"] < 2 or quality(z) < 0.22:
            return None
        return operand(kind, 0.7 * dx + 0.3 * obj, 0.45 * bg, tol, name)
    scene = np.median([np.clip(v["delta"]["total"][0], -0.45, 0.45) for _, v in refs])
    if z["n"] >= 2 and abs(dx) > 0.06:
        return operand(kind, dx, 0, tol, "resolved centers")
    if abs(dx) < 0.032 and abs(image) < 0.04 and (abs(scene) < 0.14):
        return operand(kind, 0.5 * (dx + image), 0, 0.039, "compact")
    return operand(
        kind,
        0.48 * dx + 0.17 * np.clip(image, -0.35, 0.35) + 0.35 * scene,
        0,
        0.028,
        "residual",
    )


def yaw(text, steps):
    """Estimate a camera turn from background transport. Screen movement is reversed."""
    s = text.lower()
    if not _observations.turns(s) or not re.search(
        "\\b(?:direction|way|side|clockwise|left|right)\\b", s
    ):
        return None
    if re.search(
        "\\b(?:turn|rotate)(?:s|ed|ing)? (?:it|an?|the (?!camera)|his|her)\\b", s
    ):
        return None
    if not steps:
        return None
    third = max(1, len(steps) // 3)
    if re.search("\\b(?:end|last|finally)\\b", s):
        steps = steps[-third:]
    elif re.search("\\b(?:start|beginning|initially|first)\\b", s):
        steps = steps[:third]
    dx = np.array([z for z in steps if z is not None])
    if len(dx) < 0.65 * len(steps):
        return None
    dx = np.clip(dx, -0.22, 0.22)
    total = dx.sum()
    if abs(total) < 0.16 or abs(total) < 0.27 * abs(dx).sum():
        return None
    return operand("lateral", 0, total, 0.05, "camera")
