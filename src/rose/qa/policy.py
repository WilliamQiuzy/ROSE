from __future__ import annotations

import ast
import hashlib
import math
import re

from . import projection as _projection
from . import prompts as _prompts
from . import spatial_query as _spatial_query

REVISION = "7cfb30d71a1f4f49a57592323337a4a4727301da"

PROFILE = {
    "config.json": "6a6152f97a7c91db7574ba13a6586fd2846438088befcce811511ad430d82280",
    "preprocessor_config.json": "b768ac359f15303a500de73a5f218c266969156ed9822e86cdeb26fe4b690f2b",
}

STATIC = {"configuration": "pixel", "compatibility": "pixel-raw", "context": "detail"}


def require_reader(path):
    """Match the pinned 32B model and image processor configs before GPU startup."""
    for filename, digest in PROFILE.items():
        if hashlib.sha256((path / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Expected Qwen2.5-VL-32B-Instruct {REVISION} ({filename})"
            )


def prompt_kind(q):
    if "ego4d/" not in q["media"]:
        return "original"
    text = q["question"].lower()
    if re.search("\\b(?:how many|how often|number of|times)\\b", text):
        return "original"
    if not re.search("turn|rotat|clockwise|spin|pan ", text) and re.search(
        "\\b(?:hands?|pick\\w*|arms?)\\b", text
    ):
        return "plain"
    return "view"


def strong(edge, factor=2):
    a, b, radius = edge["operands"]
    if radius <= 0:
        raise ValueError("Invalid motion tolerance")
    return abs(a - b) > factor * radius


def first_route(q, edge, presence):
    if presence and presence["token"] == " absent":
        cutoff = 0.99 if edge and (not strong(edge)) else 0.9995
        if presence["confidence"] >= cutoff:
            return "visibility"
    return "direct" if edge else prompt_kind(q)


def read_video(reader, q):
    """Exactly one final answer request per initial question, using all scene tokens."""
    out = {}
    if q["subject"]:
        out["presence"] = _prompts.presence(reader, q["subject"])
    name = first_route(q, q["edge"], out.get("presence"))
    if name == "visibility":
        text = _prompts.relay(q, out["presence"]["token"], "visibility")
        out[name] = reader.ask(text, _prompts.LETTERS)
    elif name == "direct":
        out[name] = _prompts.observed(reader, q, precise=True)
    elif name == "original":
        out[name] = reader.original(q)
    else:
        out[name] = reader.ask(_prompts.prompt(q, name == "view"), _prompts.LETTERS)
    out["answer"] = answer(out[name])
    return out


def answer(call):
    result = call.get("result", call)
    token = result["token"]
    if token not in _prompts.LETTERS or result["raw"].strip() != token:
        raise ValueError("Expected the model's own top letter")
    return token


def video(q, initial, camera=None, revision=None):
    """Resolve the final read using identity, measured displacement and camera support."""
    if revision:
        return ("support", answer(revision["motion"]))
    if camera:
        calls = camera["calls"]
        if "probes" not in camera:
            key = calls.get("extended")
        elif "identity" in calls:
            key = calls["identity"]
        elif "multi" in camera["reads"] and strong(camera["edges"]["multi"]):
            key = "multi"
        else:
            key = calls.get("frame")
        if key:
            return (key, answer(camera["reads"][key]))
    name = first_route(q, initial["edge"], initial.get("presence"))
    return (name, answer(initial[name]))


def merge_boxes(a, b):
    """Mirror coordinates must already be restored to the original axes."""
    if a.keys() != b.keys():
        raise ValueError("Mismatched detector passes")
    result = {}
    for image, boxes in a.items():
        if boxes.keys() != b[image].keys():
            raise ValueError("Mismatched landmarks")
        result[image] = {
            name: max((box, b[image][name]), key=lambda m: m["confidence"])
            for name, box in boxes.items()
        }
    return result


def static_route(q, landmarks):
    if q["split"] != "compatibility":
        return STATIC[q["split"]]
    match = re.match("Can the (.+?) fit ", q["question"])
    if match is None:
        raise ValueError("Unknown compatibility prompt")
    _, name = _spatial_query.parse(q["question"])
    boxes = landmarks[q["media"]]

    def width(key):
        x0, _, x1, _ = boxes[key]["xyxy"]
        return x1 - x0

    return "detail" if width(match[1]) > width(name) else "pixel-raw"


def points(text):
    try:
        data = ast.literal_eval(text)
        coords = [(float(x), float(y)) for x, y in data[:2]]
    except (TypeError, SyntaxError, ValueError):
        return []
    return [(x, y) for x, y in coords if 0 <= x <= 1 and 0 <= y <= 1]


def static_answer(q, decoded, landmarks):
    """One visual read. No more than two points, in normalized original coordinates."""
    if q["split"] in ("configuration", "compatibility"):
        if not decoded.strip().lower().startswith(("yes", "no")):
            raise ValueError("Non-binary answer")
        return decoded
    if q["split"] != "context":
        raise ValueError("Unknown static question")
    relation, name = _spatial_query.parse(q["question"])
    box = landmarks[q["media"]][name]["xyxy"]
    anchor = _projection.project(box, relation)[0]
    x0, y0, x1, y1 = box

    def bound(v):
        return round(max(0.005, min(0.995, v)), 5)

    if relation == "in front of":
        anchor = (bound((x0 + x1) / 2), bound(y1 + min(0.035, 0.3 * (1 - y1))))
    elif relation == "behind":
        anchor = (bound((x0 + x1) / 2), bound(y0 - 0.03))
    hypotheses = points(decoded)
    if not hypotheses:
        return "[]"
    p = max(hypotheses, key=lambda pt: math.dist(pt, anchor))
    if relation == "above":
        p = (bound(p[0]), bound(y0 + min(0.07, 0.2 * (y1 - y0))))
    return str([p, anchor])
