from __future__ import annotations


def project(box, relation):
    """Propose a near and a farther contact point, in normalized image space."""
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("Invalid xyxy landmark")
    x = (x0 + x1) / 2
    h = y1 - y0

    def bound(u, v):
        return (
            round(max(0.012, min(0.988, u)), 4),
            round(max(0.012, min(0.988, v)), 4),
        )

    if relation == "in front of":
        return [
            bound(x, y1 + min(0.044, 0.4 * (1 - y1))),
            bound(0.84 * x + 0.08, y1 + min(0.116, 0.76 * (1 - y1))),
        ]
    if relation in ("left of", "right of"):
        side, direction = (x0, -1) if relation == "left of" else (x1, 1)
        return [
            bound(side + direction * 0.045, y1 - min(0.05, 0.24 * h)),
            bound(side + direction * 0.095, y1 + 0.009),
        ]
    if relation == "behind":
        return [bound(x0 - 0.039, y1 - 0.22 * h), bound(x1 + 0.039, y1 - 0.22 * h)]
    if relation == "above":
        return [bound(x, y0 + min(0.056, 0.21 * h)), bound(x, y0 - 0.035)]
    if relation == "below":
        return [bound(x, y0 + 0.705 * h), bound(x, y1 + 0.07)]
    raise ValueError("Unsupported spatial relation")
