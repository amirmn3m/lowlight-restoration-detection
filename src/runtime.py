"""Device selection, seeding and environment metadata.

The pipeline defaults to CUDA and refuses to fall back silently: a run that
quietly moved to the CPU would take hours instead of minutes and its timings
would be meaningless. Callers that really want the CPU pass ``--device cpu``.
"""

from __future__ import annotations

import logging
import os
import platform
import random
import sys
from typing import Any

import torch

__all__ = [
    "environment_metadata",
    "gpu_metadata",
    "log_environment",
    "package_versions",
    "resolve_device",
    "seed_everything",
]


def resolve_device(requested: str, logger: logging.Logger | None = None) -> torch.device:
    """Turn a device string into a :class:`torch.device`, failing loudly.

    Args:
        requested: ``cuda``, ``cuda:N`` or ``cpu`` (case-insensitive).
        logger: Optional logger used to warn when the CPU is chosen.

    Returns:
        The resolved device.

    Raises:
        RuntimeError: if CUDA was requested and is not available, or if the
            requested GPU index does not exist.
    """
    value = str(requested).strip().lower()

    if value == "cpu":
        if logger is not None:
            logger.warning(
                "Running on the CPU because --device cpu was requested. "
                "Inference will be roughly 20-40x slower than on the RTX 3060; "
                "the numbers are still correct."
            )
        return torch.device("cpu")

    if not value.startswith("cuda"):
        raise RuntimeError(
            f"Unsupported device {requested!r}. Use 'cuda', 'cuda:N' or 'cpu'."
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but PyTorch cannot see a GPU.\n"
            "  1. Check the driver and the installed build with:\n"
            "       python scripts/check_gpu.py\n"
            "  2. If PyTorch is the CPU build, reinstall it from the CUDA index\n"
            "     (see README, step 2).\n"
            "  3. To run without a GPU, pass --device cpu."
        )

    index = 0
    if ":" in value:
        _, _, suffix = value.partition(":")
        try:
            index = int(suffix)
        except ValueError as exc:
            raise RuntimeError(f"{requested!r} is not a valid CUDA device string") from exc

    count = torch.cuda.device_count()
    if index < 0 or index >= count:
        raise RuntimeError(
            f"{requested!r} was requested but PyTorch sees {count} GPU(s)."
        )
    return torch.device(f"cuda:{index}")


def gpu_metadata() -> dict[str, Any]:
    """Describe the visible GPUs, or state that there are none."""
    if not torch.cuda.is_available():
        return {"available": False, "count": 0, "devices": []}
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "index": index,
                "name": props.name,
                "total_memory_gb": round(props.total_memory / 1024**3, 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "multi_processor_count": props.multi_processor_count,
            }
        )
    return {
        "available": True,
        "count": torch.cuda.device_count(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "devices": devices,
    }


#: The distributions that all install a ``cv2`` package. Exactly one of them is present in a
#: working environment, and which one decides whether ``cv2.quality`` exists, so the record has
#: to name it rather than guess at one of the four names.
OPENCV_DISTRIBUTIONS = (
    "opencv-contrib-python-headless",
    "opencv-contrib-python",
    "opencv-python-headless",
    "opencv-python",
)


def package_versions() -> dict[str, str]:
    """Return the versions of the packages that can change a number.

    OpenCV is recorded under ``opencv`` as ``"<version> (<distribution>)"``. The record used to
    name ``opencv-python`` only, so every Colab and Kaggle run - which install
    ``opencv-contrib-python-headless``, the build that carries ``cv2.quality`` - wrote "not
    installed" into its own metadata while the quality axis was measured with it. A record that
    is wrong about the environment is worse than no record, because it reads as a fact.
    """
    from importlib import metadata

    wanted = (
        "torch",
        "torchvision",
        "ultralytics",
        "numpy",
        "pillow",
        "pandas",
        "matplotlib",
        "huggingface-hub",
        "streamlit",
        "PyYAML",
    )
    versions: dict[str, str] = {}
    for name in wanted:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    versions["opencv"] = "not installed"
    for name in OPENCV_DISTRIBUTIONS:
        try:
            versions["opencv"] = f"{metadata.version(name)} ({name})"
            break
        except metadata.PackageNotFoundError:
            continue
    return versions


def environment_metadata() -> dict[str, Any]:
    """Everything needed to reproduce a run: platform, packages, GPU."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": package_versions(),
        "gpu": gpu_metadata(),
    }


def log_environment(logger: logging.Logger, device: torch.device | None = None) -> dict[str, Any]:
    """Log the environment and return the same information as a dictionary."""
    metadata = environment_metadata()
    packages = metadata["packages"]
    logger.info(
        "Python %s | torch %s | ultralytics %s | numpy %s",
        metadata["python"],
        packages.get("torch", "?"),
        packages.get("ultralytics", "?"),
        packages.get("numpy", "?"),
    )
    gpu = metadata["gpu"]
    if gpu["available"]:
        for entry in gpu["devices"]:
            logger.info(
                "GPU %d: %s, %.2f GB VRAM, compute capability %s",
                entry["index"],
                entry["name"],
                entry["total_memory_gb"],
                entry["compute_capability"],
            )
        logger.info("CUDA %s | cuDNN %s", gpu.get("cuda_version"), gpu.get("cudnn_version"))
    else:
        logger.warning("No CUDA GPU visible to PyTorch.")
    if device is not None:
        logger.info("Using device: %s", device)
    return metadata


#: CUDA's deterministic cuBLAS path needs a fixed workspace size, and it has to be set
#: before CUDA is initialised. ``:4096:8`` is the smaller of the two configurations
#: NVIDIA documents, chosen so a 6 GB card does not lose memory to it.
CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def enable_determinism(logger: logging.Logger | None = None, *, strict: bool = True) -> dict[str, Any]:
    """Ask PyTorch for reproducible kernels, and say what it granted.

    What this can guarantee and what it cannot, in the order a reader will hit it:

    * cuDNN convolutions become deterministic (``cudnn.deterministic = True``,
      ``benchmark = False``) and TF32 is switched off, which removes the two
      easiest sources of run-to-run drift on an Ampere card.
    * ``torch.use_deterministic_algorithms(True)`` makes an operation that has no
      deterministic implementation raise instead of quietly picking a fast one. If
      the installed build cannot satisfy some op, the strict request is downgraded
      to ``warn_only`` and the reason is logged, rather than the run dying on a
      kernel it never needed.
    * **What CUDA still does not guarantee.** A handful of ops have no
      deterministic CUDA implementation at all: ``torch.nn.functional.interpolate``
      with ``mode="bilinear"`` and ``align_corners=False`` (its backward pass),
      ``index_put_`` with accumulate, and some scatter/reduce paths. This project
      does not use the first (the U-Net upsamples with ``ConvTranspose2d``), and
      the run raises if one of them is ever reached. Atomically-accumulated
      reductions inside cuBLAS are deterministic once the workspace is fixed, but
      they are fixed only for a given GPU model, driver and CUDA build: the same
      seed on a different card is reproducible on that card, not bit-identical
      across cards.
    * Multi-worker data loading is deterministic because every worker is seeded
      from the run seed and the loader is given its own generator, so worker
      ordering cannot change which batches are drawn.

    Returns:
        A small dict recording what was requested and what the build reported,
        which the run summary keeps next to the numbers.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # TF32 is a lower-precision matmul path; it is fast and it is not bit-reproducible
    # across shapes, so it goes off in a run that claims determinism.
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except AttributeError:  # pragma: no cover - older torch builds
        pass
    state: dict[str, Any] = {
        "requested": "strict" if strict else "warn_only",
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "tf32": False,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic_algorithms": True,
        "warn_only": False,
    }
    try:
        torch.use_deterministic_algorithms(True, warn_only=not strict)
    except (RuntimeError, TypeError) as exc:  # pragma: no cover - build without the switch
        torch.use_deterministic_algorithms(True, warn_only=True)
        state["deterministic_algorithms"] = True
        state["warn_only"] = True
        state["downgraded_because"] = f"{type(exc).__name__}: {exc}"
        if logger is not None:
            logger.warning(
                "strict determinism is not available in this build (%s); continuing with "
                "warn_only, so an op without a deterministic kernel will warn instead of "
                "stopping the run. The run summary records this.",
                exc,
            )
    return state


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (including CUDA) for reproducibility.

    ``PYTHONHASHSEED`` is set for child processes; it cannot change the already
    running interpreter, which is why every script also calls this before
    building any dataset or model.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard requirement
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
