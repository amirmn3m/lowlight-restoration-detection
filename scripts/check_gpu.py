#!/usr/bin/env python
"""Check that PyTorch can see the GPU, and print what it found.

Run this right after installing the dependencies. If it says CUDA is not
available, PyTorch is the CPU build or the driver is missing; fix that before
running anything else, because every script defaults to ``cuda`` and refuses to
fall back silently.

Example
-------
    python scripts/check_gpu.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime import environment_metadata  # noqa: E402


def main() -> int:
    metadata = environment_metadata()
    packages = metadata["packages"]
    gpu = metadata["gpu"]

    print(f"Python           : {metadata['python']} on {metadata['platform']}")
    print(f"torch            : {packages.get('torch')}")
    print(f"torchvision      : {packages.get('torchvision')}")
    print(f"ultralytics      : {packages.get('ultralytics')}")
    print(f"CUDA available   : {gpu['available']}")

    if not gpu["available"]:
        print("")
        print("PyTorch cannot see a GPU.")
        print("  1. Check the driver: run 'nvidia-smi' in a terminal.")
        print("  2. Reinstall the CUDA build of PyTorch (see README, step 2):")
        print("       pip uninstall -y torch torchvision")
        print("       pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130")
        print("  3. If you have no GPU available right now, add --device cpu to any of the stage")
        print("     scripts, and --device cpu --allow-cpu to run_grid.py, which refuses the CPU")
        print("     on its own because a grid that quietly runs on the CPU takes a day.")
        return 1

    print(f"CUDA version     : {gpu.get('cuda_version')}")
    print(f"cuDNN version    : {gpu.get('cudnn_version')}")
    for device in gpu["devices"]:
        print(
            f"GPU {device['index']}            : {device['name']} | "
            f"{device['total_memory_gb']} GB VRAM | compute capability {device['compute_capability']}"
        )
    print("")
    print("The pipeline can use this GPU.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
