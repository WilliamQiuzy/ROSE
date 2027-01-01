from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


def preflight(cfg, backend, videos):
    errors = []
    files = [
        Path(cfg.fastsam.model_path),
        Path(cfg.da3.model_path) / "config.json",
        Path(cfg.da3.model_path) / "model.safetensors",
        *videos,
    ]
    if backend != "cpu":
        files.append(Path(cfg.da3.model_path).parent / "dinov2/model.safetensors")
        files.append(Path(cfg.sam3.multiplex_model_path) / "sam3.1_multiplex.pt")
        if not torch.cuda.is_available():
            errors.append("CUDA unavailable")
        elif backend == "paper" and torch.cuda.get_device_capability() != (9, 0):
            errors.append("Expected a Hopper GPU")
        if (
            backend == "paper"
            and importlib.util.find_spec("flash_attn_interface") is None
        ):
            errors.append("Missing Hopper flash_attn_interface")
    for path in files:
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing {path}")
    return errors
