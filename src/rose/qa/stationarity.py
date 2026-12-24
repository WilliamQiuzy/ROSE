from __future__ import annotations

import numpy as np

ROLES = ("rear", "ground", "context", "owner")


def valid(sample, minimum=0.6):
    return bool(sample and sample["coverage"] >= minimum and (sample["support"] >= 2))


def emit(row, s, source, a, b, tol, track, ref):
    if not np.isfinite([a, b, tol]).all() or tol <= 0:
        raise ValueError("Invalid measured interval")
    if row["origin"]:
        a, b = (b, a)
    return {
        "axis": "lateral",
        "source": source,
        "window": s["window"],
        "track": track,
        "ref": ref,
        "a": float(a),
        "b": float(b),
        "threshold": float(tol),
    }


def robust(row, s, source, ref, tol, track):
    p = s[ref]
    return emit(row, s, source, p["b"] + p["smooth"], p["b"], tol, track, ref)


def qualified(row, factor=1.0, lower=False, role_only=False):
    k = row["role"]
    if k not in ROLES:
        return None
    e = row["episode"]
    if k == "rear" and row["side"] and (not e or e["p"] < 0.2):
        z = row["side"]
        return emit(
            row,
            z,
            "regional",
            z["b"] + z["smooth"],
            z["b"],
            0.022 * factor,
            "region",
            "exterior",
        )
    if not e or e["p"] < 0.2:
        return None
    s = e["field"]
    if k == "owner" and e["attachment"] < 0.1 and (s["count"] < 3):
        return None
    if k == "rear" and e["depth_score"] < 0:
        return None
    width = s["size"][0]
    default = max(0.025, min(0.09, 0.2 * width))
    if role_only:
        if s["camera"] is not None:
            return emit(
                row,
                s,
                "centers",
                s["delta"][0],
                s["camera"],
                default,
                "episode",
                "scene",
            )
        return None
    if k == "owner":
        if row["vision"]["contact"] < 0.55 and e["attachment"] < 0.2:
            return None
        if row["vision"]["attached"] >= 0.7 and row["vision"]["contact"] >= 0.55:
            default = max(default, min(0.15, 0.36 * width))
    refs = ["object_scene", "object_near", "object_base"]
    if lower:
        refs = ["foot_base", "foot_scene", *refs]
    for key in refs:
        if valid(s[key]):
            return robust(row, s, "role", key, default * factor, "episode")
    if s["camera"] is not None and s["count"] >= 2:
        return emit(
            row,
            s,
            "short",
            s["delta"][0],
            s["camera"],
            max(0.018, min(0.05, 0.12 * width)) * factor,
            "episode",
            "scene",
        )
    return None


def body(row, factor=1.0, lower=False, use_dense=True):
    """Only replace measurements with corroborated evidence on the same support."""
    s = row["old"]
    c = row["vision"]
    e = row["episode"] if use_dense else None
    w = s["size"][0]
    valid_refs = [
        s["object_" + k]
        for k in ("scene", "lower", "base", "near")
        if valid(s["object_" + k], 0.7)
    ]
    tol = max(0.04, min(0.1, 0.2 * w))
    if len(valid_refs) >= 3:
        moves = np.array([v["smooth"] for v in valid_refs])
        coherent = np.all(moves > tol * factor) or np.all(moves < -tol * factor)
        strong = (
            abs(np.median(moves)) > max(0.1, 0.35 * w)
            and sum(abs(z["smooth"]) > 0.55 * z["path"] for z in valid_refs) >= 2
        )
        if coherent and strong:
            key = "object_lower" if lower else "object_scene"
            if valid(s[key]):
                return robust(row, s, "consensus", key, tol * factor, "original")
    truncated = s["cut"] >= 0.5 and (s["shape"] > 0.45 or s["scale"] > 0.45)
    anchored = c["contact"] >= 2 / 3 and c["attached"] >= 0.65 and (c["travels"] < 0.75)
    local = c["attached"] > 0.7 and c["travels"] < 0.5
    partial = truncated and c["focus"] < 0.75 and (c["attached"] > 0.65)
    if not (anchored or local or partial):
        return None
    track = "original"
    refs = ["object_scene", "object_base"]
    if (
        partial
        and e
        and (e["p"] >= 0.35)
        and (e["field"]["count"] >= 3)
        and (e["field"]["count"] > s["count"])
    ):
        s = e["field"]
        track = "episode"
        refs = ["foot_base", "object_base"]
    if lower:
        refs = ["foot_base", "foot_scene", *refs]
    tol = max(0.035, min(0.15, 0.36 * s["size"][0]))
    for key in refs:
        p = s[key]
        if not valid(p, 0.7):
            continue
        if abs(p["smooth"]) > tol or abs(p["a"] - p["b"]) > max(
            0.055, 0.5 * s["size"][0]
        ):
            continue
        return robust(row, s, "contact", key, factor * tol, track)
    return None
