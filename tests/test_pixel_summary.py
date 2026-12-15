"""The per-arm pixel summary: what each arm did, not just that it changed frames."""

from __future__ import annotations

import numpy as np
import pytest

from src.pixel_summary import (
    DEFAULT_DARK_CUT,
    DEFAULT_THRESHOLD,
    frame_shift,
    luma,
    measure_frames,
    summarise_shifts,
)


def _frame(value: int, shape: tuple[int, int] = (8, 8)) -> np.ndarray:
    """A flat BGR frame of one grey level."""
    return np.full((shape[0], shape[1], 3), value, dtype=np.uint8)


def test_luma_of_a_flat_grey_frame_is_that_grey() -> None:
    """Rec.709 weights sum to one, so a neutral frame's luminance is its level."""
    assert luma(_frame(64)).mean() == pytest.approx(64.0 / 255.0, abs=1e-6)


def test_a_frame_that_did_not_change_reports_no_shift_and_no_moved_pixels() -> None:
    """The identity case has to read as "this arm did nothing", not as a small effect."""
    result = frame_shift(_frame(40), _frame(40), image_id="a")
    assert result.shift == pytest.approx(0.0, abs=1e-7)
    assert result.moved == 0.0
    assert result.dark_shift == pytest.approx(0.0, abs=1e-7)


def test_a_uniform_lift_shows_up_as_a_shift_and_as_moved_pixels() -> None:
    """+51 levels is 0.2 of the range: brighter, and every pixel moved."""
    result = frame_shift(_frame(20), _frame(71), image_id="a")
    assert result.shift == pytest.approx(0.2, abs=1e-3)
    assert result.luma_before == pytest.approx(20 / 255.0, abs=1e-6)
    assert result.luma_after == pytest.approx(71 / 255.0, abs=1e-6)
    assert result.moved == 1.0
    assert result.dark_share == 1.0
    assert result.dark_shift == pytest.approx(0.2, abs=1e-3)


def test_a_change_below_the_threshold_is_not_counted_as_moved() -> None:
    """A couple of levels is re-encoding noise; counting it would make every arm look active."""
    result = frame_shift(_frame(20), _frame(22), image_id="a")
    assert 0.0 < result.shift < DEFAULT_THRESHOLD
    assert result.moved == 0.0


def test_the_dark_strata_are_only_the_dark_pixels() -> None:
    """An arm that brightens the dark half and leaves the rest alone must show it here."""
    source = np.zeros((4, 4, 3), dtype=np.uint8)
    source[:2] = 10  # dark rows
    source[2:] = 200  # bright rows
    restored = source.copy()
    restored[:2] = 90  # the dark rows are lifted, the bright ones are untouched
    result = frame_shift(source, restored, image_id="a")
    assert result.dark_share == pytest.approx(0.5)
    assert result.dark_shift == pytest.approx((90 - 10) / 255.0, abs=1e-3)
    assert result.dark_moved == 1.0
    # Over all pixels the effect is diluted, which is the reason the strata exist.
    assert result.shift == pytest.approx(0.5 * (80 / 255.0), abs=1e-3)
    assert result.moved == pytest.approx(0.5)


def test_a_frame_with_no_dark_pixels_reports_no_dark_statistic() -> None:
    """A split with no dark pixels must read as "not measured", never as zero."""
    result = frame_shift(_frame(200), _frame(210), image_id="a")
    assert result.dark_share == 0.0
    assert result.dark_shift is None
    assert result.dark_moved is None


def test_two_frames_of_different_sizes_are_refused() -> None:
    """Comparing two different crops would be a comparison of two pictures, not of one."""
    with pytest.raises(ValueError, match="same frame at the same size"):
        frame_shift(_frame(10), _frame(10, (4, 4)))


def test_the_summary_reports_spread_across_frames_not_pixels() -> None:
    """An arm that lifts one frame twice as far as another must show that in the sd."""
    shifts = [
        frame_shift(_frame(20), _frame(71), image_id="a"),  # +0.2
        frame_shift(_frame(20), _frame(122), image_id="b"),  # +0.4
    ]
    summary = summarise_shifts(shifts)
    assert summary["frames"] == 2
    assert summary["shift_mean"] == pytest.approx(0.3, abs=1e-3)
    assert summary["shift_sd"] == pytest.approx(0.1414, abs=1e-3)
    assert summary["shift_min"] == pytest.approx(0.2, abs=1e-3)
    assert summary["shift_max"] == pytest.approx(0.4, abs=1e-3)
    assert summary["frames_with_dark_pixels"] == 2


def test_a_split_with_no_dark_pixels_summarises_as_not_measured() -> None:
    """None all the way through, so a reader cannot read a zero as a measurement."""
    summary = summarise_shifts([frame_shift(_frame(200), _frame(210), image_id="a")])
    assert summary["dark_shift_mean"] is None
    assert summary["dark_moved_mean"] is None
    assert summary["frames_with_dark_pixels"] == 0


def test_an_empty_split_is_refused_rather_than_summarised_as_zero() -> None:
    with pytest.raises(ValueError, match="no frames to summarise"):
        summarise_shifts([])


def test_measure_frames_uses_the_transform_it_is_given() -> None:
    """The transform is the run's own pixel path; this only records what it did."""
    seen: list[int] = []

    def lift(frame: np.ndarray) -> np.ndarray:
        seen.append(int(frame.mean()))
        return np.clip(frame.astype(np.int16) + 25, 0, 255).astype(np.uint8)

    frames = [("a", _frame(10)), ("b", _frame(30))]
    shifts = measure_frames(lift, frames, threshold=0.02, dark_cut=DEFAULT_DARK_CUT)
    assert [item.image_id for item in shifts] == ["a", "b"]
    assert seen == [10, 30]
    assert all(item.shift > 0 for item in shifts)
