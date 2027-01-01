from __future__ import annotations

import re

from . import detector as _detector
from . import parallax_probe as _parallax_probe


def labels(subject):
    full = _detector.phrase(_parallax_probe.clean(subject))
    if not full:
        raise ValueError("Empty subject")
    base = re.split(
        "\\b(?:in the background|closest to|on the|holding|with|threw|in red|in battle)\\b",
        full,
    )[0].strip()
    base = re.sub("^(?:real|adult|small|white|black|yellow|red|blue|two) +", "", base)
    nouns = {
        "people": "person",
        "men": "man",
        "cars": "car",
        "trees": "tree",
        "planes": "airplane",
        "plane": "airplane",
        "biker": "motorcyclist",
        "woman": "female person",
        "lock": "padlock",
    }
    root = nouns.get(base, base)
    terms = [full, root]
    if re.search("\\b(?:ground|background|real)\\b", full):
        terms.append("spectator" if root == "person" else "distant " + root)
    match = re.search("\\b(?:with|holding) (?:the |a )?(.+)", full)
    if match:
        terms.append(match[1])
    if root == "motorcyclist":
        terms += ["motorcycle", "bicycle"]
    if root == "airplane":
        terms += ["aircraft"]
    return list(dict.fromkeys(k for k in terms if k))
