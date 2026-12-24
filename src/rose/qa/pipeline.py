from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from . import camera as _camera
from . import detector as _detector
from . import landmarks as _landmarks
from . import model as _model
from . import policy as _policy
from . import records as _records
from . import spatial_query as _spatial_query
from . import still as _still
from . import stream as _stream
from . import support as _support


def video(a, panel):
    a.warmup = 4
    a.live = a.out / "online"
    a.camera = a.out / "camera"
    a.output = a.live
    runtime, detector = _stream.main(a)
    a.output = a.camera
    _camera.main(a, runtime=runtime, detector=detector)
    a.output = a.out / "support"
    _support.main(a, runtime=runtime)
    calls, _ = _records.group(a.live / "calls.jsonl", panel)
    updates = _records.index(_records.lines(a.camera / "updates.jsonl"))
    revisions = _records.read(a.output / "revisions.json")
    if (
        calls.keys() != panel.keys()
        or not revisions.keys() <= updates.keys() <= panel.keys()
    ):
        raise ValueError("Incomplete video inference")
    result = []
    for k, q in panel.items():
        route, answer = _policy.video(q, calls[k], updates.get(k), revisions.get(k))
        result.append({"id": k, "route": route, "answer": answer})
    return result


def landmarks(rows, root, model):
    from PIL import Image, ImageOps

    detector = _detector.Detector(model)
    original, mirror = ({}, {})
    for media, names in _landmarks.collect(rows).items():
        path = root / media
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Image outside media directory")
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        original[media] = _landmarks.detect(detector, rgb, names)
        mirror[media] = _landmarks.detect(detector, ImageOps.mirror(rgb), names)
        for item in mirror[media].values():
            x0, y0, x1, y1 = item["xyxy"]
            item["xyxy"] = [round(1 - x1, 5), y0, round(1 - x0, 5), y1]
    return _policy.merge_boxes(original, mirror)


def static(a, panel):
    rows = list(panel.values())
    for q in rows:
        _spatial_query.check(q)
        q["media"] = str((a.media / q["media"]).resolve())
        if not Path(q["media"]).is_relative_to(a.media.resolve()):
            raise ValueError("Image outside media directory")
    boxes = landmarks(rows, a.media, a.detector)
    _records.save(a.out / "boxes.json", boxes)
    runtime = _model.load_qa(str(a.model), vision_fa3=True)
    jobs = defaultdict(list)
    for q in rows:
        jobs[_policy.static_route(q, boxes)].append(q)
    results = {}
    for mode, questions in jobs.items():
        src = a.out / (mode + "-queries.json")
        dest = a.out / (mode + "-answers.json")
        _records.save(src, questions)
        _still.run_qa(
            a.report,
            src,
            dest,
            batch_size=8,
            runtime=runtime,
            frames_only=mode == "pixel-raw",
            selection="sectors" if mode == "detail" else "all",
            still_budget=1024 if mode == "detail" else None,
        )
        decoded = _records.static_rows(questions, _records.read(dest)["rows"])
        for q in questions:
            k = q["id"]
            results[k] = {
                "id": k,
                "route": mode,
                "answer": _policy.static_answer(q, decoded[k], boxes),
            }
    return [results[k] for k in panel]
