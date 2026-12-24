from __future__ import annotations


def region(old, new):
    if not new:
        return False
    if not old:
        return True
    if old["axis"] != "lateral" or new["axis"] != "lateral":
        raise ValueError("Incompatible axes")
    return (
        min(abs(v["a"] - v["b"]) / v["threshold"] for v in (old, new)) <= 2.0
        or abs(old["a"] - new["a"]) > 0.2
    )
