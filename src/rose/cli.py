"""Command line interface for the full inference pipeline."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

from .qa import records

IMAGE = {".jpg", ".jpeg", ".png"}


def media_path(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Expected a relative media path")
    path = root / name
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or out-of-tree media file {name!r}")
    return path


def manifest(a):
    rows = records.read(a.questions)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Supply a nonempty JSON array")
    if a.task == "graph":
        return [media_path(a.media, name) for name in rows], {}

    video = a.task == "video"
    fields = {"id", "media", "question", "choices" if video else "split"}
    optional = {"clip", "sha256"} if video else {"clip"}
    files, clips, digests = {}, {}, {}
    for q in rows:
        if not isinstance(q, dict) or not fields <= q.keys() <= fields | optional:
            raise ValueError(f"Expected unlabeled questions with {sorted(fields)}")
        if type(q["id"]) not in (int, str) or not str(q["id"]):
            raise ValueError("Each question needs a unique string or integer ID")
        if not isinstance(q["question"], str) or not q["question"].strip():
            raise ValueError("Empty question")
        path = media_path(a.media, q["media"])
        if (path.suffix.lower() in IMAGE) == video:
            raise ValueError(f"Unexpected input for {a.task} mode: {path}")
        clip = q.setdefault("clip", files.setdefault(path, len(files)))
        if type(clip) is not int or clip < 0 or clips.setdefault(clip, path) != path:
            raise ValueError("Each nonnegative clip index must map to one file")
        if video:
            q["id"] = str(q["id"])
            choices = q["choices"]
            if (
                not isinstance(choices, dict)
                or set(choices) != set("ABCD")
                or not all(
                    type(x) is int or (isinstance(x, str) and x.strip())
                    for x in choices.values()
                )
            ):
                raise ValueError("Expected four nonempty choices A through D")
            q["choices"] = {key: choices[key] for key in "ABCD"}
            if path not in digests:
                with path.open("rb") as f:
                    digests[path] = hashlib.file_digest(f, "sha256").hexdigest()
            if q.setdefault("sha256", digests[path]) != digests[path]:
                raise ValueError(f"Media checksum mismatch for {path}")
        else:
            from .qa import landmarks, spatial_query

            if q["split"] not in ("context", "configuration", "compatibility"):
                raise ValueError("Unexpected spatial split")
            if q["split"] != "configuration":
                landmarks.relation(q["question"])
                spatial_query.parse(q["question"])
    if not video and not a.report and sorted(clips) != list(range(len(clips))):
        raise ValueError("Use consecutive image indices starting at zero")
    return [clips[k] for k in sorted(clips)], records.index(rows)


def construct(a, paths):
    import torch

    from .qa.stream import build

    runner = build(a.models, paths)
    report = runner.run(paths, a.out / "graphs", overlap=True, prefetch_videos=True)
    a.report = a.out / "report.json"
    records.save(a.report, report)
    del runner
    gc.collect()
    torch.cuda.empty_cache()
    return report


def run(a):
    start = perf_counter()
    a.out, a.media, a.models = a.out.resolve(), a.media.resolve(), a.models.resolve()
    if a.out.exists():
        raise FileExistsError(f"Choose a new output directory: {a.out}")
    paths, panel = manifest(a)
    if a.task == "graph":
        a.out.mkdir(parents=True)
        report = construct(a, paths)
        return {k: report[k] for k in ("frames", "wall_s", "construction_hz")}

    from .qa import pipeline, policy

    a.model = a.models / "qwen2.5-vl-32b"
    a.detector = a.models / "grounding-dino-tiny"
    policy.require_reader(a.model)
    a.out.mkdir(parents=True)
    a.questions = a.out / "queries.json"
    records.save(a.questions, list(panel.values()))
    if a.task == "static":
        if not a.report:
            construct(a, paths)
        results = pipeline.static(a, panel)
    else:
        results = pipeline.video(a, panel)
    records.save(a.out / "predictions.json", {a.task: results})
    stats = {
        "questions": len(results),
        "revision": policy.REVISION,
        "wall_s": perf_counter() - start,
    }
    if a.task == "video":
        base = records.read(a.live / "summary.json")
        stats.update(
            frames=base["frames"],
            graph_hz=base["construction_hz"],
            wall_hz=base["frames"] / stats["wall_s"],
        )
    records.save(a.out / "timing.json", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(
        prog="rose", description="Build 4D scene graphs and answer spatial questions."
    )
    modes = parser.add_subparsers(required=True, dest="task")
    for name, description in (
        ("graph", "Build scene graphs for videos or images"),
        ("video", "Answer four-choice video questions"),
        ("static", "Answer spatial questions about still images"),
    ):
        sub = modes.add_parser(name, help=description, description=description)
        sub.add_argument(
            "--manifest" if name == "graph" else "--questions",
            dest="questions",
            metavar="MANIFEST" if name == "graph" else "QUESTIONS",
            type=Path,
            required=True,
            help="JSON array of paths"
            if name == "graph"
            else "JSON array of unlabeled questions",
        )
        sub.add_argument(
            "--media",
            type=Path,
            required=True,
            help="Root directory for relative media paths",
        )
        sub.add_argument(
            "--models",
            type=Path,
            default=Path("models"),
            help="Local checkpoint directory (default: models)",
        )
        sub.add_argument(
            "--out", type=Path, required=True, help="New directory for all outputs"
        )
        if name == "video":
            sub.add_argument(
                "--chunk",
                type=int,
                default=64,
                help="Clips per graph batch (default: 64)",
            )
        if name == "static":
            sub.add_argument(
                "--report",
                type=Path,
                help="Reuse an existing graph report with matching image indices",
            )
    a = parser.parse_args()
    if getattr(a, "chunk", 1) < 1:
        parser.error("--chunk must be positive")
    try:
        print(json.dumps(run(a), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
