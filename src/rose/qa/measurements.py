from __future__ import annotations

import base64
import itertools
import re
from types import SimpleNamespace

import cv2
import numpy as np

from . import detector as _detector
from . import drift as _drift
from . import edges as _edges
from . import flow_frames as _flow_frames
from . import frame as _frame
from . import geometry as _geometry
from . import identity as _identity
from . import language as _language
from . import model as _model
from . import motion as _motion
from . import observations as _observations
from . import optical_flow as _optical_flow
from . import parallax_detect as _parallax_detect
from . import population as _population
from . import prompts as _prompts
from . import quantization as _quantization
from . import reference_field as _reference_field
from . import region as _region
from . import residual as _residual
from . import sampling as _sampling
from . import scene_detect as _scene_detect
from . import stationarity as _stationarity
from . import subjects as _subjects
from . import visual_cues as _visual_cues


def detector(folder):
    """Reuse both existing detector grammars, returning just boxes and logits on CPU."""
    d = _detector.Detector(folder)
    m = d.m.to("cuda")

    def predict(**batch):
        result = m(**{k: v.to("cuda") for k, v in batch.items()})
        return SimpleNamespace(
            logits=result.logits.cpu(), pred_boxes=result.pred_boxes.cpu()
        )

    d.m = predict
    return d


def query(q):
    s = q["question"].lower()
    if "ego4d/" in q["media"]:
        if re.search(
            "\\b(?:how many|number of|how often)\\b", s
        ) or not _observations.turns(s):
            return None
        if re.search(
            "\\b(?:turn(?:s|ed|ing)?|rotat(?:e|es|ed|ing)|camera (?:is )?pan(?:s|ned|ning)?)\\b",
            s,
        ):
            return ("yaw", "")
        return None
    if "videos_synthetic/" in q["media"]:
        return ("synthetic", _subjects.subject(s))
    name = _detector.phrase(_language.target(s))
    if not name or len(name.split()) > 10:
        return None
    if _population.count_type(s) == "translation":
        return ("count", name)
    kind = _frame.frame_type(s)
    if kind not in ("screen", "travel", "depth"):
        return None
    if re.search("\\b(?:first|initially|end|last|beginning|after|before|until)\\b", s):
        return None
    axis = _motion.axis(s, q["choices"].values())
    if axis == "range":
        return ("range", name)
    if axis == "lateral" and kind != "depth":
        return ("screen" if kind == "screen" else "world", name)
    return None


def edge(source, spec):
    if spec is None:
        return None
    return {
        "source": source,
        "axis": spec["axis"],
        "operands": list(_quantization.bounds(spec, 1.0)),
    }


def transport(path, ids):
    images = _flow_frames.frames(path, ids)
    bank = [_optical_flow.step(x, y) for x, y in itertools.pairwise(images)]
    if len(bank) + 1 != len(ids):
        raise ValueError("Incomplete measurement")
    return bank


def synth(q, bank, slots, observations, ratio):
    axis = _motion.axis(q["question"], q["choices"].values())
    if not axis or "at first" in q["question"].lower():
        return None
    state = _observations.observe(bank, slots, observations)
    old = _motion.measure(state, axis, "conservative")
    if axis == "lateral":
        t = _geometry.follow(observations, [slots[i] for i in _subjects.SLOTS], bank)
        if t is not None:
            field = _geometry.tape(bank, t, ratio)
            fused = _residual.measurement(t, field, "fused")
            if _region.region(old, fused):
                return edge("fused", fused)
    return edge("motion", old)


def exo(q, kind, name, bank, slots, observations, ratio):
    if kind == "count":
        record = {
            "indices": slots,
            "observations": {name: dict(enumerate(observations))},
        }
        data = _population.group(q, record, bank)
        return edge("count", data and data["scene"])
    layers = [{"named": x["objects"]} for x in observations]
    path = _geometry.follow(layers, slots, bank)
    if path is None or len(path) < 3 or np.median(path[:, 5]) < 0.21:
        return None
    if path[-1, 0] - path[0, 0] < 0.38 * len(bank):
        return None
    if kind == "range":
        scale = np.sqrt(path[:, 3] * path[:, 4])
        change = _drift.robust_drift(path[:, 0], np.log(scale))
        return edge("range", _motion.operand("range", change, 0, 0.085, "size"))
    field = _geometry.tape(bank, path, ratio)
    if np.isfinite(field[:, :, 0]).all(1).mean() < 0.7:
        return None
    val, _, _ = _drift.measure(path, np.arange(len(bank) + 1), field, kind == "screen")
    return edge(kind, val)


def probe(reader, name, role):
    """Fresh full-video evidence only. These probes never receive any choices."""
    cues = {}
    for label, (prompt, vocab) in _visual_cues.prompts(name).items():
        if label not in ("contact", "attached", "travels", "focus") and (
            not (role in _stationarity.ROLES and label in ("first", "middle", "last"))
        ):
            continue
        text = "\n" + prompt + _prompts.END + "Answer:"
        tok = reader.p.tokenizer
        vocab_ids = [tok.encode(x, add_special_tokens=False) for x in vocab]
        if any(len(x) != 1 for x in vocab_ids):
            raise ValueError("Expected single-token probe")
        logits = reader.forward(tok.encode(text, add_special_tokens=False), 0)
        reader.cache.crop(reader.cut)
        scores = logits[[v[0] for v in vocab_ids]].softmax(-1)
        cues[label] = {"prob": scores.tolist(), "token": vocab[int(scores.argmax())]}
    return cues


def picture(im):
    thumb = im.copy()
    thumb.thumbnail((384, 384))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(thumb), cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Preview encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


def contextual(q, kind, name, bank, slots, obs, images, d, reader):
    """Bind the subject to its context and check contact and reference cues."""
    role = _identity.role(name)
    path = _geometry.follow([{"named": x["objects"]} for x in obs], slots, bank)
    original = None
    if path is not None:
        use = {str(slots.index(int(row[0]))): row[1:5].tolist() for row in path}
        original = _reference_field.field(use, bank, slots)
    if role not in _stationarity.ROLES and (original is None or kind == "screen"):
        return (None, {})
    cues = probe(reader, name, role)
    vision = {k: v["prob"][0] for k, v in cues.items() if len(v["prob"]) == 2}
    episode = side = None
    if role in _stationarity.ROLES:
        terms = _scene_detect.labels(name)
        entry = {
            "indices": slots,
            "meta": {"terms": terms},
            "obs": list(_parallax_detect.detect(d, images, terms)),
        }
        episode = _identity.episode(
            entry, [picture(x) for x in images], cues, role, bank
        )
        if episode:
            episode["field"] = _reference_field.field(episode["track"], bank, slots)
        if role == "rear" and (not original or original["size"][0] > 0.75):
            side = _reference_field.residual(bank, cues)
    row = {
        "role": role,
        "vision": vision,
        "old": original,
        "episode": episode,
        "side": side,
        "origin": False,
    }
    spec = _stationarity.qualified(row)
    if not spec and original and (kind != "screen"):
        spec = _stationarity.body(row)
    if spec:
        return (edge(spec["source"], spec), cues)
    return (None, cues)


def orient(q, reading):
    """Asking where movement came from reverses the displacement, not an answer."""
    if not reading or not re.search(
        "\\b(?:come|coming) from\\b", q["question"], re.IGNORECASE
    ):
        return reading
    a, b, r = reading["operands"]
    return dict(reading, operands=[b, a, r])


def measure(path, ids, qs, d, bank, reader=None, rose=None, support=None):
    plans = [query(q) for q in qs]
    slots = _sampling.grids(len(ids))["base"]
    yaw = _observations.camera(bank) if ("yaw", "") in plans else None
    images = None
    cache = {}
    for q, plan in zip(qs, plans, strict=True):
        if "edge" in q or "subject" in q:
            raise ValueError("Precomputed measurements not allowed")
        z = dict(q, edge=None, subject=None)
        if plan:
            kind, name = plan
            if kind == "yaw":
                z["edge"] = edge(kind, _motion.yaw(q["question"], yaw))
            else:
                if images is None:
                    images = _model.read_frames(path, ids, 8)
                    ratio = images[0].width / images[0].height
                if name not in cache:
                    if kind == "synthetic":
                        observations = list(
                            _subjects.locate(
                                d, [images[k] for k in _subjects.SLOTS], name
                            )
                        )
                    else:
                        observations = list(d.detect(images, name, True))
                    cache[name] = observations
                if kind == "synthetic":
                    z["subject"] = name
                    z["edge"] = synth(q, bank, slots, cache[name], ratio)
                else:
                    if reader is not None and kind in ("world", "screen"):
                        z["edge"], z["probes"] = contextual(
                            q, kind, name, bank, slots, cache[name], images, d, reader
                        )
                    if not z["edge"]:
                        z["edge"] = exo(q, kind, name, bank, slots, cache[name], ratio)
                    if kind == "world" and rose and (_identity.role(name) == "subject"):
                        layers = [{"named": x["objects"]} for x in cache[name]]
                        tube = _geometry.follow(layers, slots, bank)
                        link = _edges.associate(tube, rose, support)
                        if link:
                            metric = _edges.measure(link, rose, support)
                            z["association"] = dict(
                                **link, metric=metric, flow=z["edge"]
                            )
                            if metric and (
                                not z["edge"] or z["edge"]["source"] == "world"
                            ):
                                z["edge"] = edge("metric", metric)
                    if kind in ("world", "screen"):
                        z["edge"] = orient(q, z["edge"])
        yield z
