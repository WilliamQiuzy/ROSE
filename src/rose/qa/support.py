from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import torch

from . import model as _model
from . import prompts as _prompts
from . import reader as _reader
from . import tokens as _tokens


def plan(z):
    if "probes" not in z or "identity" in z["calls"]:
        return None
    anchored = z["probes"]["attached"]["prob"][0]
    travels = z["probes"]["travels"]["prob"][0]
    weak = travels < 0.2 and anchored >= 0.4
    if not weak and z["role"] == "subject":
        return None
    edge = z["source"] or z["edges"].get("multi")
    if not edge:
        return None
    a, b, r = edge["operands"]
    if weak:
        r = min(40, 2 * r)
    elif z["role"] != "subject" and anchored < 0.25:
        r = max(1, round(0.8 * r))
    return dict(edge, operands=[a, b, r])


@torch.inference_mode()
def main(a, *, runtime=None):
    torch.cuda.synchronize()
    start = perf_counter()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    a.output.mkdir(exist_ok=False, parents=True)
    meta = json.loads((a.camera / "summary.json").read_bytes())
    base = json.loads((a.live / "summary.json").read_bytes())
    sources = {
        "updates": a.camera / "updates.jsonl",
        "base": a.live / "calls.jsonl",
        "timeline": a.camera / "clocks.json",
    }
    if (
        any((_tokens.digest(p) != meta[k] for k, p in sources.items()))
        or _tokens.digest(a.questions) != base["questions_sha256"]
    ):
        raise ValueError("Source mismatch")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != base["device"]:
        raise ValueError("Unexpected GPU")
    by_key = {q["id"]: q for q in json.loads(a.questions.read_bytes())}
    updates = {
        z["id"]: z
        for z in map(json.loads, sources["updates"].read_bytes().splitlines())
    }
    clocks = json.loads(sources["timeline"].read_bytes())
    jobs = defaultdict(list)
    for k, z in updates.items():
        edge = plan(z)
        if edge:
            jobs[by_key[k]["clip"]].append((k, edge))
    m, p, _ = runtime or _model.load_qa(str(a.model), vision_fa3=True)
    print("ready", len(jobs), perf_counter() - start, flush=True)
    revisions = {}
    for i, items in jobs.items():
        ids = clocks[str(i)]
        packet = _reader.preprocess(by_key[items[0][0]], ids, a.media, p)
        r = _reader.Reader(m, p, packet, ids)
        for k, edge in items:
            if len(r.video[0]) != updates[k]["tokens"]:
                raise ValueError("Missing scene tokens")
            q = dict(by_key[k], edge=edge)
            measurement = _prompts.observed(r, q, precise=True)
            revisions[k] = {"edge": edge, "motion": measurement}
        del r
    with (a.output / "revisions.json").open("x") as f:
        json.dump(revisions, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    stats = {
        "extra_s": elapsed,
        "clips": len(jobs),
        "probes": len(revisions),
        "hz": base["frames"] / (base["measured_s"] + meta["extra_s"] + elapsed),
        "cold_hz": base["frames"] / (base["cold_s"] + meta["extra_s"] + elapsed),
        "code": _tokens.digest(Path(__file__)),
        "revisions": _tokens.digest(a.output / "revisions.json"),
    }
    (a.output / "summary.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)
