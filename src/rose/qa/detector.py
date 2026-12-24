from __future__ import annotations

import re

import numpy as np

from . import sampling as _sampling

SHA = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"

LANDMARKS = ("building", "tree", "pole", "traffic sign", "fence", "bench")


def phrase(text):
    n = re.sub("^(?:the|a|an) ", "", text.lower().strip(" ?."))
    n = re.sub(" (?:heading|moving|running) (?:towards|to)$", "", n)
    n = re.sub("[^a-z0-9 '-]+", " ", n)
    return " ".join(n.split())


def description(name):
    """An instance phrase and a short noun for generating alternative boxes."""
    words = phrase(name)
    stem = re.split(
        " (?:in|at|on|with|wearing|behind|of|holding|just|to|crossing|standing|sitting|pushing|playing|silhouetted|from) ",
        words,
        maxsplit=1,
    )[0]
    short = re.sub(
        "^(?:(?:left|right|middle|big|tall|nearer|small|smaller|large|black|blue|red|brown|gray|white|yellow|green|silver|pink|dark|and|walking|running|drifting|seated) )+",
        "",
        stem,
    )
    short = short or words
    people = (
        "cyclist",
        "cyclists",
        "pedestrian",
        "pedestrians",
        "guitarist",
        "rider",
        "performer",
        "skater",
        "spectator",
        "schoolgirl",
        "woman",
        "man",
        "girl",
        "boy",
        "dancer",
        "people",
        "runner",
        "runners",
        "vaulter",
    )
    if any(k in short.split() for k in people):
        short = "person"
    return list(dict.fromkeys([words, short])) if words else []


def iou(a, b):
    a, b = (np.asarray(a), np.asarray(b))
    left = np.maximum(a[:2] - a[2:] * 0.5, b[:2] - b[2:] * 0.5)
    right = np.minimum(a[:2] + a[2:] * 0.5, b[:2] + b[2:] * 0.5)
    inside = np.maximum(0, right - left).prod()
    return float(inside / max(1e-09, a[2:].prod() + b[2:].prod() - inside))


def candidates(boxes, scores, limit):
    out = []
    for j in np.argsort(-scores, kind="stable")[:100]:
        if scores[j] < 0.095:
            break
        b = boxes[j].astype(float)
        if not np.isfinite(b).all() or b[2:].min() < 0.011 or b[2:].prod() > 0.94:
            continue
        if any(iou(b, v["box"]) > 0.68 for v in out):
            continue
        out.append({"box": b.tolist(), "p": float(scores[j])})
        if len(out) >= limit:
            break
    return out


class Detector:
    def __init__(self, folder):
        import torch
        from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor

        if _sampling.digest(folder / "model.safetensors") != SHA:
            raise ValueError("Unexpected detector weights")
        torch.set_num_threads(4)
        self.torch = torch
        self.p = GroundingDinoProcessor.from_pretrained(folder, local_files_only=True)
        self.m = GroundingDinoForObjectDetection.from_pretrained(
            folder, local_files_only=True
        ).eval()
        self.m.config.disable_custom_kernels = True

    def detect(self, images, name, background):
        parts = description(name)
        extras = [word for word in LANDMARKS if word not in parts] if background else []
        tokens = parts + extras
        text = ". ".join(tokens) + "."
        side = 512 if background else 640
        batch = self.p(
            images=images,
            text=[text] * len(images),
            return_tensors="pt",
            size={"shortest_edge": side, "longest_edge": side},
        )
        ids = batch.input_ids[0].tolist()
        periods = [
            i
            for i, x in enumerate(ids)
            if x == self.p.tokenizer.convert_tokens_to_ids(".")
        ]
        if len(periods) != len(tokens) or periods[-1] >= 255:
            raise ValueError("Detector token spans")
        spans = [
            slice(a + 1, b) for a, b in zip([0, *periods[:-1]], periods, strict=True)
        ]
        with self.torch.inference_mode():
            output = self.m(**batch)
        scores = output.logits.sigmoid().numpy()
        boxes = output.pred_boxes.numpy()
        if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
            raise ValueError("Nonfinite detections")
        for p, b in zip(scores, boxes, strict=True):
            raw = np.stack([p[:, s].max(axis=1) for s in spans])
            main = raw[0] if len(parts) == 1 else 0.72 * raw[0] + 0.28 * raw[1]
            item = {"objects": candidates(b, main, 8), "landmarks": []}
            if extras:
                other = raw[len(parts) :]
                select = other.max(0)
                for obj in candidates(b, select, 6):
                    j = int(np.argmin(np.abs(b - obj["box"]).sum(1)))
                    obj["name"] = extras[int(other[:, j].argmax())]
                    item["landmarks"].append(obj)
            yield item
