"""Prepare pinned, unlabeled ROSE inputs or grade complete prediction files."""

import argparse
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image

DATASETS = {
    "vlm4d": ("shijiezhou/VLM4D", "9562dc8608cf9715f979ed0c6a5409a11b3978ca"),
    "robospatial": (
        "chanhee-luke/RoboSpatial-Home",
        "733e282c5313886106f96251c95b1b5dfc1654b8",
    ),
}
FILES = {
    "vlm4d": {
        "QA/real_mc.json": "f6d67a5cdd2c1c1dc98f5d7ed7e1f4811dd380f1626ab7fda672b904434c63c3",
        "QA/synthetic_mc.json": "af4651114b4d98f8b4404a9d84d97abd24bb021fdf711cfd645937463e40e117",
    },
    "robospatial": {
        "data/configuration-00000-of-00001.parquet": "f4da5bce08208b65fbb59bcb05b32ff6fb18073c89884603832d439a6da49f16",
        "data/compatibility-00000-of-00001.parquet": "a740caa089f91d49611173e98043160d33213afdeff964808a7a28fc1da71ca2",
        "data/context-00000-of-00001.parquet": "cef8709a49b2672b904e4c6f12e9f2befd9bc9c65154a51fd4e38b05d62e49c3",
    },
}
# Canonical unlabeled questions, including clip order and video SHA-256 values.
QUESTIONS = {
    "vlm4d": "acb04be58f2c7cce0ac813d1c69ba68af9f6dffa871ea9842817e9c709ff8867",
    "robospatial": "7415e1b07c52f603aa1a03915f1b2e476e7aff74a18e11d6191095f98f3691c3",
}
NUMBER = r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
POINT = re.compile(r"[\[(]\s*" + NUMBER + r"\s*,\s*" + NUMBER + r"\s*[\])]")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    """Allow identical reruns without replacing local edits."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(
                f"Different content already at {path}, choose a fresh directory"
            )
        return
    with path.open("xb") as f:
        f.write(data)


def download(name, root):
    from huggingface_hub import snapshot_download

    repo, revision = DATASETS[name]
    paths = list(FILES[name])
    if name == "vlm4d":
        paths.extend(["videos_real/*.mp4", "videos_synthetic/*.mp4"])
    snapshot_download(
        repo,
        repo_type="dataset",
        revision=revision,
        allow_patterns=paths,
        local_dir=root,
        max_workers=4,
    )


def video_rows(root, prepare):
    clips, hashes = {}, {}
    for split in ("real", "synthetic"):
        for row in json.loads((root / "QA" / f"{split}_mc.json").read_bytes()):
            path = row["video"].split("/resolve/main/", 1)[1]
            if prepare and path not in hashes:
                hashes[path] = digest(root / path)
            q = {
                "id": f"{split}/{row['id']}",
                "clip": clips.setdefault(path, len(clips)),
                "media": path,
                "question": row["question"],
                "choices": row["choices"],
            }
            if prepare:
                q["sha256"] = hashes[path]
            yield q, row


def check_questions(name, questions):
    canonical = json.dumps(questions, sort_keys=True).encode()
    if hashlib.sha256(canonical).hexdigest() != QUESTIONS[name]:
        raise ValueError(
            f"{name} questions or video hashes differ from the pinned revision"
        )


def image_rows(root, prepare):
    import pyarrow.parquet as pq

    images = {}
    index = 0
    for file in FILES["robospatial"]:
        split = Path(file).stem.split("-")[0]
        columns = ["question", "img"]
        if not prepare:
            columns.append("mask" if split == "context" else "answer")
        for i, row in enumerate(
            pq.read_table(root / file, columns=columns).to_pylist()
        ):
            rgb = row["img"]["bytes"]
            key = hashlib.sha256(rgb).hexdigest()
            if key not in images:
                name = f"{split}-{i:04d}.jpg"
                if prepare:
                    save(root / name, rgb)
                images[key] = len(images), name
            clip, name = images[key]
            yield (
                {
                    "id": index,
                    "clip": clip,
                    "media": name,
                    "question": row["question"],
                    "split": split,
                },
                row,
            )
            index += 1


def rows(name, root, prepare=False):
    for file, expected in FILES[name].items():
        if digest(root / file) != expected:
            raise ValueError(f"Wrong dataset revision or damaged file: {root / file}")
    return (video_rows if name == "vlm4d" else image_rows)(root, prepare)


def prepare(name, root):
    questions = [q for q, _ in rows(name, root, prepare=True)]
    check_questions(name, questions)
    clips = list(dict.fromkeys(q["media"] for q in questions))
    example = [q for q in questions if q["clip"] == 0]
    for file, content in (
        ("clips", clips),
        ("questions", questions),
        ("example", example),
    ):
        save(root / f"{file}.json", (json.dumps(content, indent=2) + "\n").encode())
    print(f"{len(questions)} questions, {len(clips)} inputs in {root}")


def video_score(q, row, answer):
    gold = str(row["answer"]).strip()
    choices = row["choices"]
    keys = (
        [gold]
        if gold in choices
        else [k for k, v in choices.items() if str(v).strip() == gold]
    )
    if not keys:
        raise ValueError(f"Missing correct option for {q['id']}")
    if q["id"].startswith("real/"):
        group = "ego" if int(row["id"].rsplit("_", 1)[1]) > 922 else "exo"
    else:
        group = "fp" if gold.lower().split(" ", 1)[0] == "no" else "direction"
    return group, answer.strip("(). ").upper() in keys


def image_score(q, row, answer):
    split = q["split"]
    if split != "context":
        gold = row["answer"].strip().lower()
        if gold not in {"yes", "no"}:
            raise ValueError(f"Invalid reference for {q['id']}")
        return split, answer.strip().lower().startswith(gold)
    with Image.open(io.BytesIO(row["mask"]["bytes"])) as image:
        mask = image.convert("L")
        for point in POINT.findall(answer)[:2]:
            xy = tuple(
                round(max(0, min(1, float(c))) * (size - 1))
                for c, size in zip(point, mask.size, strict=True)
            )
            if mask.getpixel(xy):
                return split, True
    return split, False


def score(name, root, predictions, details=None):
    video = name == "vlm4d"
    task, evaluate = ("video", video_score) if video else ("static", image_score)
    queries = predictions.with_name("queries.json")
    if queries.exists():
        check_questions(name, json.loads(queries.read_bytes()))
    document = json.loads(predictions.read_bytes())
    results = document.get(task) if isinstance(document, dict) else None
    if not isinstance(results, list):
        raise ValueError(f"Expected a predictions.json with a {task} array")
    answers = {}
    id_type = str if video else int
    for r in results:
        if not isinstance(r, dict):
            raise ValueError("Expected prediction objects")
        key = r["id"]
        if type(key) is not id_type or key in answers:
            raise ValueError(f"Invalid or duplicate prediction ID: {key!r}")
        if not isinstance(r["answer"], str):
            raise ValueError(f"Expected a string answer for {key!r}")
        answers[key] = r["answer"]
    scores = defaultdict(list)
    graded = []
    for q, row in rows(name, root):
        if q["id"] not in answers:
            raise ValueError(f"Missing prediction for {q['id']}")
        answer = answers.pop(q["id"])
        group, correct = evaluate(q, row, answer)
        graded.append(dict(id=q["id"], group=group, answer=answer, correct=correct))
        scores[group].append(correct)
        scores["overall"].append(correct)
    if answers:
        raise ValueError(f"Unexpected prediction ID: {next(iter(answers))!r}")
    if details:
        save(details, (json.dumps(graded, indent=2) + "\n").encode())
    return {
        k: dict(
            correct=sum(v), total=len(v), accuracy_pct=round(100 * sum(v) / len(v), 2)
        )
        for k, v in scores.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    for command in ("prepare", "score"):
        sub = commands.add_parser(command)
        sub.add_argument("dataset", choices=DATASETS)
        sub.add_argument("--root", type=Path, help="Default: data/<dataset>")
        if command == "prepare":
            sub.add_argument(
                "--local-only", action="store_true", help="Use existing downloads"
            )
        else:
            sub.add_argument("--predictions", type=Path, required=True)
            sub.add_argument(
                "--details", type=Path, help="Save per-question grades as JSON"
            )
    args = parser.parse_args()
    root = args.root or Path("data") / args.dataset
    try:
        if args.action == "prepare":
            if not args.local_only:
                download(args.dataset, root)
            prepare(args.dataset, root)
        else:
            result = score(args.dataset, root, args.predictions, args.details)
            print(json.dumps(result, indent=2))
    except (KeyError, ValueError, OSError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
