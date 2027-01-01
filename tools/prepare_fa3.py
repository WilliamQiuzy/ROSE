"""Install the verified Torch 2.8/cu128 FA3 build into an isolated PYTHONPATH."""

import argparse
import hashlib
import platform
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

RELEASE = "e29f138fc363b396e5d2706c8a5f6fa7d36f41e0"
BASE = f"https://huggingface.co/kernels-community/flash-attn3/resolve/{RELEASE}/build/torch28-cxx11-cu128-x86_64-linux/"
CHECKSUMS = {
    "__init__.py": "29756640933e2a159cd94a9625eb2ea4268ffa6a80bd3c7bc86b9e1404e09471",
    "_ops.py": "8f5f15c7e10c1f7128bda2eaee5254fdf6db78d9abadb02a1faa246dce0f7c36",
    "flash_attn_config.py": "bb1a3e7b231c0e2b7fffc603692e11b64e414cc2b34d22bdb4e2938dd5957bfc",
    "flash_attn_interface.py": "cb46c3d89606305817ea20eb7b7cc9376b013eeabfd7637a328e7967e1d008d4",
    "_flash_attn3_5630d32.abi3.so": "2391775caf0ae40d0fd5d06a011b60d47380ce42527ea84ef0cff3e88330a95c",
    "metadata.json": "8b3dd246b49a19923c0ffbddf525fb031af9c9cc683ca618756ad7ed632cd50c",
}


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"FA3 digest mismatch: {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    import torch

    if not (
        platform.system() == "Linux"
        and platform.machine() == "x86_64"
        and torch.__version__.split("+")[0] == "2.8.0"
        and torch.version.cuda == "12.8"
        and torch.compiled_with_cxx11_abi()
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
    ):
        parser.error(
            "Expected Linux x86_64, Torch 2.8.0+cu128, CXX11 ABI and a Hopper GPU"
        )
    root = args.directory.resolve()
    dest = root / "flash_attn_interface"
    if not args.verify_only and not dest.exists():
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            src = Path(temp) / "flash_attn_interface"
            src.mkdir()
            for name, expected in CHECKSUMS.items():
                with (
                    urllib.request.urlopen(BASE + name, timeout=120) as response,
                    (src / name).open("xb") as output,
                ):
                    shutil.copyfileobj(response, output)
                verify(src / name, expected)
            src.rename(dest)
    for name, expected in CHECKSUMS.items():
        if not (dest / name).is_file():
            parser.error(f"Missing {dest / name}. Install FA3 into a fresh directory.")
        verify(dest / name, expected)
    sys.path.insert(0, str(root))
    import importlib

    importlib.invalidate_caches()
    import flash_attn_interface as fa3

    if Path(fa3.__file__).resolve() != dest / "__init__.py":
        raise ImportError("Unexpected FA3 import path")
    for width in [64, 128, 256]:
        x = torch.randn(1, 256, 2, width, device="cuda").to(torch.float8_e4m3fn)
        y = fa3.flash_attn_func(x, x, x)
        if (
            y.shape != x.shape
            or y.dtype != torch.bfloat16
            or not torch.isfinite(y).all()
        ):
            raise RuntimeError(f"Bad FP8 attention output at width {width}")
    print(f"Verified {RELEASE}, FP8 widths 64/128/256. Add {root} to PYTHONPATH.")


if __name__ == "__main__":
    main()
