from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image

from . import model as _model


def normalize_pixel_points(answer, size):
    """Convert the first two returned pixel points to RoboSpatial coordinates."""
    width, height = size
    if width < 2 or height < 2:
        raise ValueError("Invalid processed dimensions")
    points = re.findall("[\\[(]\\s*(-?\\d+)\\s*,\\s*(-?\\d+)\\s*[\\])]", answer)
    result = []
    for x, y in points[:2]:
        x, y = (int(x), int(y))
        if not (0 <= x < width and 0 <= y < height):
            return "invalid pixel coordinates"
        result.append(f"({x / (width - 1):.8f},{y / (height - 1):.8f})")
    return "[" + ",".join(result) + "]"


def ordered_batches(batches, prepare, prefetch):
    """Overlap at most one CPU batch with generation. Propagate worker errors in order."""
    if not prefetch:
        yield from map(prepare, batches)
        return
    iterator = iter(batches)
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = None
        for batch in iterator:
            if pending is None:
                pending = worker.submit(prepare, batch)
                continue
            result = pending.result()
            pending = worker.submit(prepare, batch)
            yield result
        if pending is not None:
            yield pending.result()


def question_batches(items, size):
    """Keep order, image bindings and the generation limit of each question."""
    if size < 1:
        raise ValueError("Batch size must be positive")
    batch = []
    for item in items:
        if batch and (
            len(batch) == size
            or bool(item.get("choices")) != bool(batch[0].get("choices"))
            or item.get("split") != batch[0].get("split")
        ):
            yield batch
            batch = []
        batch.append(item)
    if batch:
        yield batch


def object_record(track, graph_file: Path, anchors_only):
    ref = track["visual_anchor"]
    if "visual_tokens" in ref and "path" not in ref:
        crop = None
    else:
        with Image.open(graph_file.parent / ref["path"]) as img:
            crop = img.convert("RGB")
    data = {
        "id": track["object_id"],
        "first_position": track["image_position"],
        "anchor_index": ref["frame"],
    }
    if not anchors_only:
        data.update(
            extent=[round(v, 3) for v in track["extent"]],
            motion=[
                [*(round(x, 3) for x in p["c"]), round(p["t"], 4)] for p in track["F_k"]
            ],
        )
    picture = {"type": "image", "image": crop}
    if "source_id" in track:
        picture["alias"] = (track["object_id"], track["source_id"])
    return (picture, data)


def choose_tracks(graph, selection, *, graph_file=None):
    """Filter the prompt view only. Do not mutate the canonical graph or its edges."""
    tracks = graph["tracks"]
    if selection == "all":
        return tracks
    if selection == "sectors":
        if graph["metadata"]["num_frames"] != 1:
            raise ValueError("Sector selection only supports still images")
        best = {}
        for i, track in enumerate(tracks):
            cell = track["image_position"]
            rank = (track["visual_anchor"]["score"], -i)
            if cell not in best or rank > best[cell]:
                best[cell] = rank
        return [t for i, t in enumerate(tracks) if best[t["image_position"]][1] == -i]
    raise ValueError("Expected all or sectors")


def image_prompt(graph_file, image, question, frames_only, selection):
    content = []

    def say(text):
        content.append({"type": "text", "text": text})

    graph = json.loads(graph_file.read_bytes())
    if graph["metadata"]["num_frames"] != 1:
        raise ValueError("Expected one frame per image")
    tracks = [] if frames_only else choose_tracks(graph, selection)
    if tracks:
        say(
            "Reference crops, NOT chronological frames. Each crop belongs only to the record immediately after it. The same thing can have multiple parts or interrupted tracks. Some objects are missing. first_position is approximate, anchor_index is zero-based in the sampled clip.\n"
        )
        say(
            "Extent is [width,height,depth] in metres. Motion samples are [x,y,z,seconds] in the fixed first-camera frame. Positive X is right, positive Y down and positive Z farther. Use changes, not position signs. Small changes and jumps may be measurement noise.\n"
        )
        for track in tracks:
            crop, record = object_record(track, graph_file, False)
            content.append(crop)
            say(json.dumps(record, separators=(",", ":")) + "\n")
    say(
        "The following is the original, complete scene. Use it for all image positions.\n"
    )
    content.append({"type": "image", "image": image})
    if "Pinpoint" in question:
        question = question.split("Your answer should be formatted", 1)[0].rstrip()
        question += " Output exactly two distinct pixel points (x,y) in the empty area on that side, on a physically plausible supporting surface. Use the last full image, origin top left, x rightward and y downward. Return only [(x1,y1), (x2,y2)] using integer pixel coordinates."
    elif " fit " in question.lower():
        say(
            "This asks whether there is room for the item if placed there, not whether it is already there. Estimate the object's usual size and shape. Consider any free location in the requested direction that accommodates it, allowing a different orientation. If it is obstructed or too small, answer no. Otherwise answer yes.\n"
        )
    say(question)
    return [
        {
            "role": "system",
            "content": "Answer the spatial question using the supplied visual evidence. Follow the requested answer format.",
        },
        {"role": "user", "content": content},
    ]


def run_qa(
    report,
    items_path,
    output,
    *,
    runtime,
    batch_size,
    frames_only,
    selection,
    still_budget,
):
    clips = json.loads(report.read_bytes())["clips"]
    items = json.loads(items_path.read_bytes())
    model, processor, _ = runtime
    import copy

    decoder = copy.deepcopy(processor.tokenizer)

    def prepare(batch):
        texts, images, counts = ([], [], [])
        for q in batch:
            if not 0 <= q["clip"] < len(clips):
                raise ValueError("Image index out of bounds")
            clip = clips[q["clip"]]
            path = Path(clip["video"])
            if path.resolve() != Path(q["media"]).resolve() or clip["frames"] != 1:
                raise ValueError("Static graph and frame mismatch")
            image = _model.read_frames(path, [0], 32)[0]
            chat = image_prompt(
                Path(clip["graph"]), image, q["question"], frames_only, selection
            )
            texts.append(
                processor.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=True
                )
            )
            images.extend(
                t["image"] for t in chat[-1]["content"] if t["type"] == "image"
            )
            counts.append(len(images))
        kwargs = {}
        if still_budget:
            kwargs["images_kwargs"] = {
                "min_pixels": 4 * 28**2,
                "max_pixels": still_budget * 28**2,
            }
        packet = processor(
            text=texts, images=images, return_tensors="pt", padding=True, **kwargs
        )
        patch = int(processor.image_processor.patch_size)
        if len(packet.image_grid_thw) != len(images):
            raise ValueError("Image grid mismatch")
        sizes = [
            (patch * w, patch * h)
            for _, h, w in packet.image_grid_thw[[i - 1 for i in counts]].tolist()
        ]
        return (batch, packet, sizes)

    rows = []
    for batch, cpu, sizes in ordered_batches(
        question_batches(items, batch_size), prepare, True
    ):
        inputs = cpu.to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        answers = decoder.batch_decode(
            ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        for item, size, answer in zip(batch, sizes, answers, strict=True):
            decoded = answer.strip()
            if item["split"] == "context":
                decoded = normalize_pixel_points(decoded, size)
            rows.append(dict(item, answer=decoded))
    with output.open("x") as f:
        json.dump({"rows": rows}, f, allow_nan=False)
