"""The three preprocessing variants have to be deterministic and honest."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import PreprocessSpec
from src.preprocess import apply_preprocessing, describe, validate_specs


def dark_image(value: int = 30) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(max(value - 10, 0), value + 10, size=(48, 64, 3), dtype=np.uint8)


def test_none_returns_an_unchanged_copy() -> None:
    image = dark_image()
    result = apply_preprocessing(image, PreprocessSpec(name="none"))
    assert np.array_equal(result, image)
    assert result is not image


def test_gamma_brightens_a_dark_image() -> None:
    image = dark_image()
    result = apply_preprocessing(image, PreprocessSpec(name="gamma", gamma=0.6))
    assert result.dtype == np.uint8
    assert result.shape == image.shape
    assert float(result.mean()) > float(image.mean())


def test_gamma_is_deterministic() -> None:
    image = dark_image()
    spec = PreprocessSpec(name="gamma", gamma=0.6)
    assert np.array_equal(apply_preprocessing(image, spec), apply_preprocessing(image, spec))


def test_clahe_runs_and_changes_the_image() -> None:
    image = dark_image()
    result = apply_preprocessing(
        image, PreprocessSpec(name="clahe", clahe_clip_limit=2.0, clahe_tile_size=8)
    )
    assert result.dtype == np.uint8
    assert result.shape == image.shape
    assert not np.array_equal(result, image)
    assert np.array_equal(
        result,
        apply_preprocessing(
            image, PreprocessSpec(name="clahe", clahe_clip_limit=2.0, clahe_tile_size=8)
        ),
    )


def test_unknown_variant_is_rejected() -> None:
    with pytest.raises(ValueError):
        apply_preprocessing(dark_image(), PreprocessSpec(name="sharpen"))


def test_non_uint8_input_is_rejected() -> None:
    with pytest.raises(ValueError):
        apply_preprocessing(np.zeros((8, 8, 3), dtype=np.float32), PreprocessSpec(name="none"))


def test_validation_requires_none_and_known_names() -> None:
    validate_specs([PreprocessSpec(name="none"), PreprocessSpec(name="gamma")])
    with pytest.raises(ValueError):
        validate_specs([PreprocessSpec(name="gamma")])
    with pytest.raises(ValueError):
        validate_specs([PreprocessSpec(name="none"), PreprocessSpec(name="blur")])
    with pytest.raises(ValueError):
        validate_specs([PreprocessSpec(name="none"), PreprocessSpec(name="gamma", gamma=0.0)])


def test_describe_is_readable() -> None:
    assert describe(PreprocessSpec(name="none")) == "none"
    assert describe(PreprocessSpec(name="gamma", gamma=0.6)) == "gamma(0.6)"
    assert "clahe" in describe(PreprocessSpec(name="clahe"))


def test_validation_refuses_a_clahe_setting_outside_its_range() -> None:
    """The CLAHE bounds, which nothing could test before.

    Inverting the ``if spec.name == "clahe"`` guard in :func:`validate_specs` left the whole
    suite green: the branch that checks the clip limit and the tile size was never entered by
    a test, so it could have been lost in any refactor without a failure. A clip limit of 0
    makes CLAHE a no-op, and a tile size outside 1..64 is refused by OpenCV itself, with a
    message that does not say which configuration key caused it.
    """
    validate_specs(
        [
            PreprocessSpec(name="none"),
            PreprocessSpec(name="clahe", clahe_clip_limit=2.0, clahe_tile_size=8),
        ]
    )
    with pytest.raises(ValueError, match="clahe_clip_limit"):
        validate_specs([PreprocessSpec(name="none"), PreprocessSpec(name="clahe", clahe_clip_limit=0.0)])
    with pytest.raises(ValueError, match="clahe_tile_size"):
        validate_specs([PreprocessSpec(name="none"), PreprocessSpec(name="clahe", clahe_tile_size=200)])
    with pytest.raises(ValueError, match="clahe_tile_size"):
        validate_specs([PreprocessSpec(name="none"), PreprocessSpec(name="clahe", clahe_tile_size=0)])
