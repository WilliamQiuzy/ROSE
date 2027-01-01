from __future__ import annotations

import hashlib

import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def grids(n):
    if n < 8:
        raise ValueError("Expected at least 8 timestamps")
    return {
        "base": np.linspace(0, n - 1, 8, dtype=int).tolist(),
        "detail": [int((j + 0.5) * n / 8) for j in range(8)],
    }
