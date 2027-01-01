from __future__ import annotations

import re

LOC = (" left", " center", " right", " absent")

YES = (" yes", " no")


def clean(phrase):
    return re.sub(
        " slightly$", "", re.sub("^direction\\s*is (the )?", "", phrase)
    ).strip()


def prompt_set(phrase):
    name = clean(phrase)
    return {
        **{
            t: (
                f"Focus only on the {name}. In the {t} frame of this video, which horizontal third contains the center of the {name}? Choose left, center, right, or absent if not visible.",
                LOC,
            )
            for t in ("first", "middle", "last")
        },
        "follow": (
            f"Does the camera pan to follow the {name} as the background moves across the image? Answer yes or no.",
            YES,
        ),
        "contact": (
            f"Look at the {name} relative to the ground or surrounding scene, ignoring camera motion and limb movements. Does the {name} remain at the same spot throughout this clip? Answer yes or no.",
            YES,
        ),
    }
