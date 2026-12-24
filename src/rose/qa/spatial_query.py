from __future__ import annotations

import re


def parse(question):
    m = re.search(
        "(?:situated (?:to the )?|fit )(left of|right of|behind|in front of|above|below) the (.+?)[.?]",
        question,
    )
    if not m:
        raise ValueError(question)
    return m.groups()


def check(q):
    if set(q) != {"id", "clip", "media", "question", "split"}:
        raise ValueError("Use the unlabeled question manifest")
