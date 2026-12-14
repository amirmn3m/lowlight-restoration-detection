"""A tiny synthetic LOL-shaped dataset, for smoke runs and tests.

Two things need image pairs without downloading 350 MB: the dry run that proves
Stage 2 works on a machine with no data, and the trainer tests, which must stay
fast. This module writes a directory tree in exactly the layout
``LOLPairDataset`` reads, with procedurally generated frames that have real
structure (smooth fields and blobs, not noise), so a convolution, an SSIM window
and a VGG16 feature map all have something to look at.

The frames are synthetic and the numbers from them mean nothing about
restoration quality. They exist to prove that the plumbing runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

__all__ = ["build_synthetic_lol"]


def _scene(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    """A smooth, structured RGB frame in ``[0, 1]``."""
    rows = np.linspace(0.0, 1.0, height)[:, None]
    columns = np.linspace(0.0, 1.0, width)[None, :]
    field = np.zeros((height, width), dtype=np.float32)
    for _ in range(4):
        frequency = rng.uniform(1.0, 5.0)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        angle = rng.uniform(0.0, np.pi)
        field += np.sin(
            frequency * (np.cos(angle) * columns + np.sin(angle) * rows) * np.pi + phase
        ).astype(np.float32)
    for _ in range(3):
        centre_x, centre_y = rng.uniform(0.2, 0.8, size=2)
        radius = rng.uniform(0.08, 0.22)
        blob = np.exp(
            -(((columns - centre_x) ** 2 + (rows - centre_y) ** 2) / (2 * radius**2))
        ).astype(np.float32)
        field += 2.0 * blob
    field = (field - field.min()) / max(field.max() - field.min(), 1e-6)

    tint = rng.uniform(0.6, 1.0, size=3).astype(np.float32)
    image = field[:, :, None] * tint[None, None, :]
    return np.clip(image, 0.0, 1.0)


def _write_pair(directory: Path, stem: str, high: np.ndarray, low: np.ndarray) -> None:
    for split, array in (("low", low), ("high", high)):
        target = directory / split / f"{stem}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(array * 255.0, 0, 255).astype(np.uint8)).save(target)


def build_synthetic_lol(
    root: Path,
    *,
    train_pairs: int = 8,
    val_pairs: int = 3,
    size: Sequence[int] = (96, 64),
    seed: int = 0,
) -> Path:
    """Write a miniature LOL tree: ``<root>/our485/{low,high}`` and ``eval15/...``.

    The bright frame is a smooth scene; the dark frame is that scene gamma-darkened
    with a little sensor noise, which is roughly the relation the real dataset
    has, so a network can actually learn something from it in a few epochs.

    Args:
        root: Directory to create, normally ``<data_root>/raw/lol/lol_dataset``.
        train_pairs: Pairs in ``our485``.
        val_pairs: Pairs in ``eval15``.
        size: ``(height, width)`` of every frame.
        seed: Base seed; each frame derives its own from it.

    Returns:
        ``root``.
    """
    height, width = int(size[0]), int(size[1])
    rng = np.random.default_rng(seed)
    # The two splits are numbered apart, the way the real release is: eval15's
    # file names are not 1..15, which is what keeps a test frame from sharing a
    # name with a training frame (the trainer refuses to run if one does).
    for split, count, offset in (("our485", train_pairs, 0), ("eval15", val_pairs, 900)):
        for index in range(count):
            high = _scene(rng, height, width)
            dark = np.power(high, 2.2) * 0.35
            noise = rng.normal(0.0, 0.01, size=dark.shape).astype(np.float32)
            low = np.clip(dark + noise, 0.0, 1.0)
            _write_pair(root / split, f"{offset + index + 1}", high.astype(np.float32), low)
    return root
