from __future__ import annotations

from . import detector as _detector
from . import parallax_probe as _parallax_probe


def prompts(name):
    s = _detector.phrase(_parallax_probe.clean(name))
    return {
        "focus": (
            f"Is the {s} the main foreground subject in this video? Separate background spectators or other instances. Answer yes or no.",
            _parallax_probe.YES,
        ),
        "attached": (
            f"Consider only the {s}, even if a similar object is more prominent. Is it parked, standing in place, sitting, fixed, or only gesturing or turning without traveling across the scene? Ignore any changes caused by camera motion. Answer yes or no.",
            _parallax_probe.YES,
        ),
        "travels": (
            f"Watch the {s} specifically. Ignore camera movement. Does it actually travel from place to place across the ground, water or sky? Small body movements while staying at one spot do not count. Answer yes or no.",
            _parallax_probe.YES,
        ),
        "partial": (
            f"Is the view of the {s} cropped so tightly that its base or feet cannot be seen for most of the video? Answer yes or no.",
            _parallax_probe.YES,
        ),
        **{
            k: v
            for k, v in _parallax_probe.prompt_set(s).items()
            if k in ("first", "middle", "last", "contact", "follow")
        },
    }
