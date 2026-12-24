from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import cv2
import numpy as np
import torch

from . import geometry as _geometry
from . import identity as _identity
from . import measurements as _measurements
from . import model as _model
from . import motion as _motion
from . import prompts as _prompts
from . import reader as _reader
from . import reference_field as _reference_field
from . import rotation as _rotation
from . import sampling as _sampling
from . import stationarity as _stationarity
from . import tokens as _tokens


def schedule(q, old):
    if old is None and (heading := _rotation.plan(q)):
        return heading
    plan = _measurements.query(q)
    if not plan or plan[0] not in ("world", "screen"):
        return None
    if re.search("\\b(screen|frame|image|pixels?)\\b", q["question"], re.IGNORECASE):
        return None
    if old and old["source"] not in ("screen", "world", "role"):
        return None
    return plan


def relative(trace, bank, slots, traveling, anchored):
    """Co-timed displacement relative to the local environment in viewer axes."""
    if trace is None or len(trace) < 3 or np.median(trace[:, 5]) < 0.2:
        return {}
    if trace[-1, 0] - trace[0, 0] < 0.38 * len(bank):
        return {}
    track = {str(slots.index(int(row[0]))): row[1:5].tolist() for row in trace}
    field = _reference_field.field(track, bank, slots)
    good = {
        k: field["object_" + k]
        for k in ("base", "lower", "scene", "near")
        if _stationarity.valid(field["object_" + k], 0.65)
    }
    if len(good) < 2:
        return {}
    width = field["size"][0]
    base = next(iter(good.values()))
    radius = float(np.clip(0.16 * width, 0.025, 0.075))
    simple = _motion.operand("lateral", base["a"], base["b"], radius, "base")
    values = np.array(
        [0.65 * (p["a"] - p["b"]) + 0.35 * p["smooth"] for p in good.values()]
    )
    shift = float(np.median(values))
    scatter = float(np.median(abs(values - shift)))
    if traveling and (not anchored):
        radius = float(np.clip(0.065 * width, 0.012, 0.035))
    elif anchored:
        radius = float(np.clip(0.35 * width, 0.055, 0.16))
    radius += min(scatter, 0.025)
    alt = _motion.operand("lateral", base["b"] + shift, base["b"], radius, "multi")
    return {
        "base": simple,
        "multi": alt,
        "window": field["window"],
        "scatter": scatter,
        "channels": list(good),
    }


def treatments(reader, q, old, name, kind, bank, slots, images, detector, cache):
    present = _prompts.presence(reader, name)
    if name not in cache:
        raw = list(detector.detect(images, name, True))
        cache[name] = _geometry.follow(
            [{"named": x["objects"]} for x in raw], slots, bank
        )
    trace = cache[name]
    if kind in ("spin", "heading"):
        return _rotation.run(
            reader,
            q,
            trace,
            bank,
            images[0].width / images[0].height,
            present,
            kind,
            name,
        )
    cues = _measurements.probe(reader, name, "subject")
    attached = cues["attached"]["prob"][0]
    travels = cues["travels"]["prob"][0]
    anchored = attached >= 0.75 and travels < 0.3
    moving = travels >= 0.55 and attached < 0.4
    role = _identity.role(name)
    data = (
        relative(trace, bank, slots, moving, anchored)
        if role not in _stationarity.ROLES
        else {}
    )
    edges = {}
    if data:
        for key in ("base", "multi"):
            edges[key] = _measurements.orient(q, _measurements.edge(key, data[key]))
    if old and old["source"] == "role" and anchored:
        a, b, r = old["operands"]
        edges["role"] = dict(old, operands=[a, b, min(39, max(r + 1, round(1.4 * r)))])
    absent = present["token"] == " absent" and present["confidence"] >= 0.98
    evidence = {
        "name": name,
        "role": role,
        "kind": kind,
        "source": old,
        "data": data,
        "presence": present,
        "probes": cues,
        "edges": edges,
        "calls": {},
    }
    if kind == "screen" and "base" in edges:
        evidence["calls"]["frame"] = "base"
    if "multi" in edges:
        evidence["calls"]["transport"] = "multi"
    if "role" in edges:
        evidence["calls"]["transport"] = "role"
    if absent:
        evidence["calls"]["identity"] = "absent"
    key = evidence["calls"].get("identity") or evidence["calls"].get("transport")
    if key:
        evidence["calls"]["joint"] = key
        evidence["calls"]["extended"] = key
    reads = {}
    for key in sorted(set(evidence["calls"].values())):
        if key == "absent":
            reads[key] = {
                "result": reader.ask(
                    _prompts.relay(q, present["token"], "visibility"), _prompts.LETTERS
                )
            }
        else:
            reads[key] = _prompts.observed(
                reader, dict(q, edge=edges[key]), precise=True
            )
    evidence["reads"] = reads
    return evidence


def inputs(a):
    stats = json.loads((a.live / "summary.json").read_bytes())
    path = a.live / "calls.jsonl"
    if (
        _tokens.digest(path) != stats["calls_sha256"]
        or _tokens.digest(a.questions) != stats["questions_sha256"]
    ):
        raise ValueError("Missing or stale base")
    raw = {q["id"]: q for q in json.loads(a.questions.read_bytes())}
    calls = [json.loads(line) for line in path.read_bytes().splitlines()]
    index = {}
    jobs = defaultdict(list)
    for c in calls:
        for k, out in c["outputs"].items():
            q = raw.pop(k)
            if q["sha256"] != c["sha256"] or q["clip"] != c["clip"] or len(q) != 6:
                raise ValueError("Changed source")
            index[k] = out["edge"]
            plan = schedule(q, index[k])
            if plan:
                jobs[c["clip"]].append((q, plan))
    if raw or len(index) != stats["questions"]:
        raise ValueError("Missing question")
    return (stats, index, list(jobs.items()), calls)


@torch.inference_mode()
def main(a, *, runtime=None, detector=None):
    torch.cuda.synchronize()
    t0 = perf_counter()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    a.output.mkdir(exist_ok=False, parents=True)
    stats, index, jobs, calls = inputs(a)
    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() != stats["device"]
    ):
        raise ValueError("Require the same single GPU")
    locked = {}
    for j, clip in enumerate(calls):
        folder = a.live / f"batch-{j // stats['chunk'] * stats['chunk']:04d}"
        (path,) = folder.glob(f"{j % stats['chunk']:04d}-*/graph.json")
        locked[clip["clip"]] = json.loads(path.read_bytes())["metadata"][
            "source_indices"
        ]
    (a.output / "clocks.json").write_text(json.dumps(locked))
    if detector is None:
        detector = _measurements.detector(a.detector)
    m, p, _ = runtime or _model.load_qa(str(a.model), vision_fa3=True)
    initial = perf_counter() - t0
    print("ready", len(jobs), initial, flush=True)
    by_clip = {c["clip"]: c for c in calls}

    def prep(job):
        i, items = job
        q = items[0][0]
        path = a.media / q["media"]
        ids = locked[i]
        packet = _reader.preprocess(q, ids, a.media, p)
        return (
            packet,
            _measurements.transport(path, ids),
            _model.read_frames(path, ids, 8),
        )

    output = {}
    with (
        ThreadPoolExecutor(max_workers=2) as pool,
        (a.output / "updates.jsonl").open("x") as f,
    ):
        pending = {j: pool.submit(prep, v) for j, v in enumerate(jobs[:2])}
        for j, (i, items) in enumerate(jobs):
            packet, bank, images = pending.pop(j).result()
            if j + 2 < len(jobs):
                pending[j + 2] = pool.submit(prep, jobs[j + 2])
            ids = locked[i]
            slots = _sampling.grids(len(ids))["base"]
            reader = _reader.Reader(m, p, packet, ids)
            c = by_clip[i]
            if (
                len(reader.video[0]) != c["tokens"]
                or reader.video[1] != c["grid"]
                or len(ids) != c["sampled"]
            ):
                raise ValueError("Changed scene prefix")
            cache = {}
            for q, (kind, name) in items:
                k = q["id"]
                z = treatments(
                    reader,
                    q,
                    index[k],
                    name,
                    kind,
                    bank,
                    slots,
                    images,
                    detector,
                    cache,
                )
                output[k] = z
                print(
                    json.dumps(
                        {"id": k, "tokens": len(reader.video[0]), **z}, allow_nan=False
                    ),
                    file=f,
                    flush=True,
                )
            del reader
            if (j + 1) % 20 == 0:
                print(
                    "clips",
                    j + 1,
                    len(output),
                    round(perf_counter() - t0, 2),
                    flush=True,
                )
        os.fsync(f.fileno())
    torch.cuda.synchronize()
    elapsed = perf_counter() - t0
    summary = {
        "clips": len(jobs),
        "scheduled": len(output),
        "extra_s": elapsed,
        "init_s": initial,
        "base_s": stats["measured_s"],
        "base_cold_s": stats["cold_s"],
        "combined_hz": stats["frames"] / (stats["measured_s"] + elapsed),
        "cold_hz": stats["frames"] / (stats["cold_s"] + elapsed),
        "timeline": _tokens.digest(a.output / "clocks.json"),
        "base": stats["calls_sha256"],
        "updates": _tokens.digest(a.output / "updates.jsonl"),
    }
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print("done", elapsed, summary["combined_hz"], flush=True)
