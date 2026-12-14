"""Deterministic image preprocessing applied before detection.

The proposal's question is whether restoring an image helps a detector. The
cheapest possible restoration is no model at all: brighten the image and see
whether the gap closes. This module holds those three settings so the evaluation
can answer that with one run instead of three scripts.

The variants are deliberately simple, deterministic and identical for every
image:

``none``
    The image exactly as it came out of ExDark. This is the reference.
``gamma``
    ``out = 255 * (in / 255) ** gamma`` applied through a 256-entry lookup table.
    ``gamma < 1`` brightens (it is the inverse of the usual display gamma), and
    the value comes from the configuration.
``clahe``
    Contrast-limited adaptive histogram equalisation on the L channel of CIELAB,
    with the clip limit and tile size from the configuration. Working on L rather
    than on each channel keeps the colours from shifting.

Nothing here trains, samples or randomises, so the same image always produces the
same pixels and two runs are comparable.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from src.config import PreprocessSpec

__all__ = ["apply_preprocessing", "describe", "validate_specs"]

_GAMMA_TABLE_SIZE = 256


def validate_specs(specs: Sequence[PreprocessSpec]) -> None:
    """Fail early on a configuration that would silently do nothing or explode.

    Args:
        specs: The preprocessing variants declared in the configuration.

    Raises:
        ValueError: on an unknown name, a non-positive gamma, a non-positive clip
            limit or a tile size outside 1..64.
    """
    if not specs:
        raise ValueError("no preprocessing variants configured; at least 'none' is required")
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate preprocessing names in the configuration: {names}")
    if "none" not in names:
        raise ValueError(f"the 'none' variant is required as the reference row, got {names}")
    for spec in specs:
        if spec.name not in {"none", "gamma", "clahe"}:
            raise ValueError(f"unknown preprocessing {spec.name!r}; use none, gamma or clahe")
        if spec.name == "gamma" and not (0.05 <= spec.gamma <= 5.0):
            raise ValueError(f"gamma must be in 0.05..5.0, got {spec.gamma}")
        if spec.name == "clahe":
            if spec.clahe_clip_limit <= 0:
                raise ValueError(f"clahe_clip_limit must be positive, got {spec.clahe_clip_limit}")
            if not (1 <= spec.clahe_tile_size <= 64):
                raise ValueError(f"clahe_tile_size must be in 1..64, got {spec.clahe_tile_size}")


def apply_preprocessing(image: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    """Return the preprocessed copy of a BGR image.

    Args:
        image: ``uint8`` BGR image as read by OpenCV.
        spec: Which variant to apply.

    Returns:
        A new image array; the input is never modified.

    Raises:
        ValueError: on an unknown variant name or a non-``uint8`` input.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"expected a uint8 image, got {image.dtype}")

    if spec.name == "none":
        return image.copy()

    if spec.name == "gamma":
        table = np.array(
            [((value / 255.0) ** spec.gamma) * 255.0 for value in range(_GAMMA_TABLE_SIZE)],
            dtype=np.float64,
        )
        table = np.clip(np.round(table), 0, 255).astype(np.uint8)
        return cv2.LUT(image, table)

    if spec.name == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=float(spec.clahe_clip_limit),
            tileGridSize=(int(spec.clahe_tile_size), int(spec.clahe_tile_size)),
        )
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)
        equalised = clahe.apply(lightness)
        return cv2.cvtColor(cv2.merge((equalised, channel_a, channel_b)), cv2.COLOR_LAB2BGR)

    raise ValueError(f"unknown preprocessing {spec.name!r}; use none, gamma or clahe")


def describe(spec: PreprocessSpec) -> str:
    """One-line description for logs, metadata and the results table."""
    if spec.name == "none":
        return "none"
    if spec.name == "gamma":
        return f"gamma({spec.gamma})"
    if spec.name == "clahe":
        return f"clahe(clip={spec.clahe_clip_limit}, tile={spec.clahe_tile_size})"
    return spec.name
