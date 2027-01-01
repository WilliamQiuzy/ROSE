from __future__ import annotations


def bounds(p, factor):
    """Use one positive measurement unit. Do not encode a relative direction."""
    radius = factor * p["threshold"]
    step = max(0.006, abs(p["a"]) / 39, (abs(p["b"]) + radius) / 39)
    return (
        round(50 + p["a"] / step),
        round(50 + p["b"] / step),
        max(1, round(radius / step)),
    )
