"""Download the pinned ROSE checkpoints or verify a local installation."""

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {path}")


def fetch(path, entry):
    path.parent.mkdir(parents=True, exist_ok=True)
    if entry["revision"]:
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            entry["source"],
            path.name,
            revision=entry["revision"],
            local_dir=path.parent,
        )
    else:
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            target = Path(tmp) / path.name
            with (
                urllib.request.urlopen(entry["source"], timeout=90) as data,
                target.open("xb") as f,
            ):
                shutil.copyfileobj(data, f)
            verify(target, entry["sha256"])
            target.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--verify-only", action="store_true", help="Check files without network access"
    )
    parser.add_argument(
        "--graph-only",
        action="store_true",
        help="Omit the question answering checkpoints",
    )
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("checkpoints.json").read_bytes())
    files = manifest["graph"]
    if not args.graph_only:
        files += manifest["qa"]
    for item in files:
        target = args.models / item["path"]
        try:
            if not target.exists():
                if args.verify_only:
                    parser.error(
                        f"Missing {target}. Run prepare_models.py without --verify-only."
                    )
                fetch(target, item)
            verify(target, item["sha256"])
        except (OSError, ValueError) as exc:
            parser.error(f"Could not prepare {target}. {exc}")
        print(f"Verified {target}", flush=True)


if __name__ == "__main__":
    main()
