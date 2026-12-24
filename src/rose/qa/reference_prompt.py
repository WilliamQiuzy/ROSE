from __future__ import annotations

import json
import re

import numpy as np


def reference_rule(question, choices):
    """Interpret the requested frame, without inferring an answer from the wording."""
    q = question.casefold()
    options = " ".join(map(str, choices.values())).casefold()
    hints = []
    if re.search("\\b(how many|number of|how often)\\b", q):
        hints.append(
            "Count distinct subjects or completed events in the scene, as requested. A crop is never another occurrence. Tracks can split or be missing."
        )
    if re.search(
        "\\b(own|its left|its right|their left|their right)\\b|perspective of", q
    ):
        hints.append(
            "Use the subject's heading at the time of the action. Forward follows its nose, backward opposes it. For turns follow the change of heading relative to its body, which can reverse the viewer's left and right."
        )
    elif re.search("\\b(spin\\w*|rotat\\w*|turn\\w*|revolutions?|clockwise)\\b", q):
        hints.append(
            "Follow a recognizable feature around the rotation axis in the requested view. Centroid travel alone cannot establish rotation."
        )
    elif re.search("\\b(camera|viewer|closer|further|farther)\\b", q + " " + options):
        hints.append(
            "For distance from the viewer, compare subject scale and depth relative to the moving camera. Fixed Z is depth along the initial optical axis only. For camera motion, background flow opposes the camera pan."
        )
    elif re.search("\\b(direction|moving|moves?|travel\\w*|which way)\\b", q):
        hints.append(
            "Watch the whole subject relative to fixed landmarks, allowing for camera tracking. Facing and moving can differ. Compare early and late X of that same subject for lateral travel. Increasing X means right and decreasing X means left. Ignore small centroid jitter, moving parts and changes of visible surface."
        )
    return " ".join(hints)


def spans(n, chapters):
    if n < 2:
        raise ValueError("Expected at least two scene frames")
    if not chapters:
        return [(0, n)]
    pairs = n // 2
    boundaries = [2 * (i * pairs // min(4, pairs)) for i in range(min(4, pairs))]
    return list(zip(boundaries, boundaries[1:] + [n], strict=True))


def reference_messages(
    frames, fps, indices, tracks, graph_file, question, choices, chapters, *, axis=False
):
    """Preserve all scene frames, complete metric records and original option order."""

    def text(value):
        return {"type": "text", "text": value}

    def dumps(x):
        return json.dumps(x, separators=(",", ":"), allow_nan=False)

    if len(indices) < len(frames) or not 0 < fps < float("inf"):
        raise ValueError("Invalid sample timebase")
    sampled = np.linspace(0, len(indices) - 1, len(frames), dtype=int)
    scale = (len(frames) - 1) / (fps * (indices[-1] - indices[0]))
    times = [(i - indices[0]) * scale for i in indices]
    content = [text('{"scene":[')]
    for start, stop in spans(len(frames), chapters):
        t0, t1 = (times[sampled[start]], times[sampled[stop - 1]])
        if t1 <= t0:
            raise ValueError("Non-increasing scene times")
        content.extend(
            [
                text(
                    ("," if start else "")
                    + '{"seconds":'
                    + dumps([round(t0, 4), round(t1, 4)])
                    + ',"video":"'
                ),
                {
                    "type": "video",
                    "video": frames[start:stop],
                    "fps": (stop - start - 1) / (t1 - t0),
                },
                text('"}'),
            ]
        )
    content.append(text('],"graph":['))
    content.append(
        text('],"question":' + dumps(question) + ',"choices":' + dumps(choices) + "}")
    )
    instruction = (
        "You are a careful video observer. Answer with the option letter alone. First locate the specified subject in the video. Check whether it exists. Choose the requested point of view and time interval. A camera following a subject can keep it centered. Compare it to fixed landmarks. The graph is incomplete. Check that a crop really shows the requested subject. It is a reference image, not a new moment. Size is in metres. Each motion row is [X,Y,Z,time] in metres and seconds relative to the FIRST camera axes. Even stationary subjects have a motion array. Before inferring travel, check whether typical positions near the beginning and end differ substantially compared with object size and measurement jitter. Ignore isolated jumps. Use late minus early, never the sign of the coordinate itself. Positive changes point right, down, farther along the original optical axis. Ground all other judgments in the video. "
        + reference_rule(question, choices)
    )
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": content},
    ]
