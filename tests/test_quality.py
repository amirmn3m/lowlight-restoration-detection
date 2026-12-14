"""The primary quality axis has to be pinned to a number, not to a description.

BRISQUE is what the transfer coefficient is measured against, so three things are tested
here and nothing else:

* the pinned implementation and the pinned model files reproduce an exact score on a fixed
  frame, so a version bump that changes the number fails the suite instead of the paper;
* a frame that is visibly worse scores worse, which is the only ordering claim the axis has
  to support on its own;
* the second implementation orders the same frames the same way, and when it does not the
  disagreement is reported rather than resolved.

The model files are 568 KB of trained parameters and are not in the repository, so these
tests need the network once. They skip - loudly, naming the reason - rather than passing on a
score they could not compute.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.quality import (
    BRISQUE_MODEL,
    BRISQUE_RANGE,
    brisque,
    brisque_many,
    compare_orderings,
    luma,
)

ROOT = Path(__file__).resolve().parents[1]
FRAME_PATH = ROOT / "tests" / "fixtures" / "external_frame.png"

#: The exact scores the pinned implementation and the pinned model files produce on the
#: fixture, measured on 2026-12-13 with opencv-contrib-python 4.14.0.94. If either model file
#: or the OpenCV build changes, these fail - which is the point.
#:
#: How a reader re-derives them: take ``tests/fixtures/external_frame.png``, read it as RGB,
#: swap to BGR, halve the brightness in ``uint8`` for the second number (``darker`` below),
#: convert with ``src.quality.luma`` and score with ``cv2.quality.QualityBRISQUE_create`` on
#: the two pinned model files. Darkening the *greyscale* in float32 instead gives
#: 46.50420379638672 - the same frame, a different quantisation, two points away - which is
#: why ``darker`` works on the BGR frame and not on the grey one.
FIXTURE_SCORE = 24.360801696777344
DARKENED_SCORE = 44.29161071777344


def fixed_frame_bgr() -> np.ndarray:
    rgb = np.asarray(Image.open(FRAME_PATH).convert("RGB"))
    assert rgb.shape == (64, 96, 3)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def darker(frame: np.ndarray, factor: float = 0.5) -> np.ndarray:
    return np.clip(frame.astype(np.float32) * factor, 0.0, 255.0).astype(np.uint8)


def _require_models() -> None:
    """Skip, naming the reason, when the pinned model files or contrib are not available.

    The model files are downloaded once and cached, so an offline machine fails here rather
    than in the middle of a 2,563-frame pass. The skip says which of the two it was: a missing
    contrib wheel is a different problem from a missing download.
    """
    from src.external import ExternalWeightsError

    try:
        brisque(fixed_frame_bgr())
    except ModuleNotFoundError as error:
        pytest.skip(f"BRISQUE is not available here: {error}")
    except (ExternalWeightsError, OSError) as error:
        pytest.skip(f"the pinned BRISQUE model files could not be fetched: {error}")


def _assert_pinned(measured: float, expected: float, which: str) -> None:
    """Fail with what changed and what to do, not with a bare comparison.

    A bare assertion here gets loosened the first time a wheel moves, and a loosened
    known-value test is a description of whatever the build happens to return. The message
    names the two things that can move this number and says why it must not be edited away.
    """
    if measured == expected:
        return
    raise AssertionError(
        f"BRISQUE on {which} is {measured!r}, not the pinned {expected!r}. "
        "This number is the primary x-axis of the paper, so it moved for one of two reasons: "
        "the OpenCV build changed (pinned opencv-contrib-python 4.14.0.94 in both requirements "
        f"files), or one of the two model files changed ({BRISQUE_MODEL.filename} sha256 "
        f"{BRISQUE_MODEL.sha256[:12]}..., {BRISQUE_RANGE.filename} sha256 "
        f"{BRISQUE_RANGE.sha256[:12]}...). Every transfer coefficient measured on this axis "
        "moved with it. Decide which: pin the old build and model files, or re-measure and "
        "record the new values as a deliberate change in DEFECTS.md. Do not edit this constant "
        "to match the machine."
    )


def test_the_known_value_is_reproduced_exactly() -> None:
    """A version bump that moves this number must fail here, not in the paper."""
    _require_models()
    frame = fixed_frame_bgr()
    _assert_pinned(brisque(frame), FIXTURE_SCORE, "the fixture frame")
    _assert_pinned(brisque(darker(frame)), DARKENED_SCORE, "the fixture at half brightness")


def test_the_score_depends_on_where_the_rounding_happens() -> None:
    """Why a caller must hand in the frame the pipeline produced, not a float intermediate.

    The same darkening applied to the greyscale in float32 scores 46.50420379638672; applied
    to the BGR frame in uint8 it scores 44.29161071777344. Both are pinned, because both are
    the answer to a different question, and the difference is the reason `brisque` refuses
    anything that is not a uint8 frame.
    """
    _require_models()
    frame = fixed_frame_bgr()
    grey = luma(frame).astype(np.float32)
    _assert_pinned(float(_score_grey(grey * 0.5)), 46.50420379638672, "the fixture darkened in float")


def _score_grey(grey: np.ndarray) -> float:
    from src.quality import _scorer

    return float(_scorer().compute(grey)[0])


def test_a_worse_frame_scores_worse() -> None:
    _require_models()
    frame = fixed_frame_bgr()
    scores = brisque_many([frame, darker(frame, 0.5), darker(frame, 0.25)])
    assert scores[0] < scores[1] < scores[2], scores


def test_the_axis_is_computed_on_luma_and_the_conversion_is_the_reference_one() -> None:
    """Colour does not enter the axis, and the test says so in the only way it can."""
    _require_models()
    frame = fixed_frame_bgr()
    # A pure colour change with the same luma in every pixel: the score must not move.
    import cv2

    grey = luma(frame)
    tinted = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    assert brisque(tinted) == pytest.approx(brisque(frame), abs=1e-6)


def test_the_input_check_refuses_what_the_index_cannot_score() -> None:
    with pytest.raises(ValueError, match="BGR uint8 frame"):
        luma(fixed_frame_bgr().astype(np.float32))
    with pytest.raises(ValueError, match="below the 16 px"):
        luma(np.zeros((8, 40, 3), dtype=np.uint8))


def test_the_model_files_are_pinned_to_a_url_a_size_and_a_hash() -> None:
    for spec in (BRISQUE_MODEL, BRISQUE_RANGE):
        assert spec.url.startswith("https://")
        assert len(spec.sha256) == 64 and int(spec.sha256, 16) >= 0
        assert spec.byte_size > 0
        assert "/master/" not in spec.url and "/main/" not in spec.url


def test_the_second_implementation_orders_the_same_frames_the_same_way() -> None:
    """The axis has to be trustworthy on its own before a slope can be read off it."""
    _require_models()
    pytest.importorskip("piq")
    frame = fixed_frame_bgr()
    frames = [frame, darker(frame, 0.75), darker(frame, 0.5), darker(frame, 0.25)]
    result = compare_orderings(frames)
    assert result["n"] == 4
    assert result["rho"] == pytest.approx(1.0)
    assert result["agrees_in_sign"] is True
    assert "only the ordering is compared" in result["note"]
