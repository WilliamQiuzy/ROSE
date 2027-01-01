from __future__ import annotations

from . import language as _language


def frame_type(question):
    kind = _language.reference(question)
    if kind == "travel" and any(
        t in question.lower()
        for t in (
            "camera perspective",
            "camera's perspective",
            "camera’s perspective",
            "screen",
            "camera frame",
        )
    ):
        return "screen"
    return kind
