from __future__ import annotations

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from rose.engine.config import ROSEConfig
from rose.engine.pipeline.vista_runtime import VistaRunner

from . import edges as _edges
from . import hardware as _hardware
from . import measurements as _measurements
from . import model as _model
from . import policy as _policy
from . import prompts as _prompts
from . import reader as _reader
from . import tokens as _tokens


class LinkedRunner(VistaRunner):
    """Keep box support for matching, without changing ROSE nodes or edge schema."""

    def _finish(self, pending):
        stats = super()._finish(pending)
        frames, _, _, builder, _ = pending[0].result()
        stats["support"] = _edges.supports(builder, frames)
        return stats


def batches(rows):
    jobs = defaultdict(list)
    keys = set()
    for q in rows:
        if (
            set(q) != {"media", "id", "sha256", "clip", "question", "choices"}
            or q["id"] in keys
        ):
            raise ValueError("Require unique raw questions without prior measurements")
        _prompts.options(q)
        keys.add(q["id"])
        jobs[q["clip"]].append(q)
    for qs in jobs.values():
        if len({(q["sha256"], q["media"]) for q in qs}) != 1:
            raise ValueError("Inconsistent source")
    return sorted(jobs.items(), key=_reader.order)


def build(models, paths):
    cfg = ROSEConfig()
    cfg.sampling.max_frames = None
    cfg.sampling.target_fps = 10.0
    cfg.sam3.sam3_propagate_stride = 3
    cfg.sam3.memory_temporal_stride, cfg.sam3.num_maskmem = (4, 7)
    cfg.sam3.multiplex_model_path = str(models / "sam3.1")
    cfg.da3.model_path = str(models / "da3nested-giant-large")
    cfg.da3.require_metric = True
    cfg.da3.process_res = 504
    cfg.fastsam.model_path = str(models / "fastsam/FastSAM-s.pt")
    errors = _hardware.preflight(cfg, "paper", paths)
    if errors:
        raise RuntimeError(errors)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    return LinkedRunner(
        cfg,
        "paper",
        adaptive_confidence=True,
        selection="length",
        rediscover=True,
        graph_slots=64,
        stream_fastsam=True,
        relative_area=True,
        recover_large=True,
    )


def timed_jobs(jobs, paths, report, detector, runtime, f, a):

    def prep(index):
        i, qs = jobs[index]
        path = paths[index]
        src = report["clips"][index]
        if Path(src["video"]) != path:
            raise ValueError("Clip order changed")
        scene = json.loads(Path(src["graph"]).read_bytes())
        ids = scene["metadata"]["source_indices"]
        if len(ids) != src["frames"]:
            raise ValueError("Truncated track timeline")
        if len(ids) < 8:
            raise ValueError(
                f"Video questions require at least eight sampled frames: {path}"
            )
        bank = (
            _measurements.transport(path, ids)
            if any(map(_measurements.query, qs))
            else []
        )
        packet = _reader.preprocess(qs[0], ids, a.media, runtime[1])
        return (i, qs, path, ids, bank, packet, scene)

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {j: pool.submit(prep, j) for j in range(min(2, len(jobs)))}
        for j in range(len(jobs)):
            i, qs, path, ids, bank, packet, scene = pending.pop(j).result()
            if j + 2 < len(jobs):
                pending[j + 2] = pool.submit(prep, j + 2)
            z = {
                "clip": i,
                "sha256": qs[0]["sha256"],
                "sampled": len(ids),
                "outputs": {},
            }
            r = _reader.Reader(runtime[0], runtime[1], packet, ids)
            z.update(tokens=len(r.video[0]), grid=r.video[1], frames=r.n, prefix=r.cut)
            for q in _measurements.measure(
                path,
                ids,
                qs,
                detector,
                bank,
                r,
                scene,
                report["clips"][j]["support"],
            ):
                item = {
                    "edge": q["edge"],
                    "subject": q["subject"],
                    "probes": q.get("probes", {}),
                    "association": q.get("association"),
                }
                item.update(_policy.read_video(r, q))
                z["outputs"][q["id"]] = item
            z["calls"] = r.calls
            del r
            print(json.dumps(z, allow_nan=False), file=f, flush=True)


def main(a):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected a single visible H200")
    jobs = batches(json.loads(a.questions.read_bytes()))
    paths = [a.media / qs[0]["media"] for _, qs in jobs]
    if not jobs or any(
        not p.resolve().is_relative_to(a.media.resolve()) for p in paths
    ):
        raise ValueError("Invalid manifest")
    a.output.mkdir(parents=True, exist_ok=False)
    t0 = perf_counter()
    runner = build(a.models, paths)
    print("graph ready", perf_counter() - t0, flush=True)
    if a.warmup:
        warm = runner.run(paths[: a.warmup], a.output / "warmup", overlap=False)
        (a.output / "warmup.json").write_text(json.dumps(warm))
    torch.cuda.empty_cache()
    gpu, cpu = (torch.cuda.get_rng_state(), torch.get_rng_state())
    detector = _measurements.detector(a.detector)
    runtime = _model.load_qa(str(a.model), vision_fa3=True)
    torch.cuda.set_rng_state(gpu)
    torch.set_rng_state(cpu)
    torch.cuda.synchronize()
    start = perf_counter()
    print("ready", start - t0, flush=True)
    frames = questions = empty = nodes = edges = 0
    graph_s = qa_s = 0.0
    with (a.output / "calls.jsonl").open("x") as f:
        for j in range(0, len(jobs), a.chunk):
            sub = jobs[j : j + a.chunk]
            sample = paths[j : j + a.chunk]
            batch = a.output / f"batch-{j:04d}"
            tick = perf_counter()
            report = runner.run(sample, batch, overlap=True, prefetch_videos=True)
            (batch / "report.json").write_text(json.dumps(report, allow_nan=False))
            split = perf_counter()
            graph_s += split - tick
            print("built", j, report["frames"], report["construction_hz"], flush=True)
            with torch.inference_mode():
                timed_jobs(sub, sample, report, detector, runtime, f, a)
            os.fsync(f.fileno())
            torch.cuda.synchronize()
            qa_s += perf_counter() - split
            frames += report["frames"]
            nodes += sum(c["tracks"] for c in report["clips"])
            edges += sum(c["edges"] for c in report["clips"])
            empty += report["empty_graphs"]
            questions += sum((len(q) for _, q in sub))
            elapsed = perf_counter() - start
            print(
                "done",
                j + len(sub),
                questions,
                frames,
                round(elapsed, 2),
                round(frames / elapsed, 3),
                flush=True,
            )
    torch.cuda.synchronize()
    end = perf_counter()
    stats = {
        "device": torch.cuda.get_device_name(),
        "clips": len(jobs),
        "questions": questions,
        "frames": frames,
        "tracks": nodes,
        "edges": edges,
        "empty": empty,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "warmup": a.warmup,
        "chunk": a.chunk,
        "init_s": start - t0,
        "graph_s": graph_s,
        "edges_and_reader_s": qa_s,
        "measured_s": end - start,
        "cold_s": end - t0,
        "construction_hz": frames / graph_s,
        "hz": frames / (end - start),
        "cold_hz": frames / (end - t0),
        "calls_sha256": _tokens.digest(a.output / "calls.jsonl"),
        "questions_sha256": _tokens.digest(a.questions),
    }
    (a.output / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(json.dumps(stats), flush=True)
    return (runtime, detector)
