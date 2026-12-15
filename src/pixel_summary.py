"""What each restoration arm did to the pixels, measured per frame from its own output.

The Stage 3 row records how long an arm took and how many frames it changed, and nothing about
*how* it changed them. Two arms can both report "2,557 of 2,557 frames changed" while one lifts
the exposure by a stop and the other denoises in place, and a reader has no way to tell a real
treatment from a differently named one. This module turns restored frames into the four numbers
that separate them: the mean luminance shift, the share of pixels moved by more than a visible
threshold, and the same two restricted to the dark pixels the low-light work is about.

It reads nothing the run does not already have - the split's frames and the run's checkpoints -
so it can be run on a finished grid afterwards instead of inside it.

Everything here works on one frame at a time and in ``float32``; nothing is stored between
frames except the summary, so the cost is one forward pass per frame and the memory is one frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = [
    "DEFAULT_DARK_CUT",
    "DEFAULT_THRESHOLD",
    "FrameShift",
    "frame_shift",
    "luma",
    "measure_frames",
    "summarise_shifts",
]

#: A pixel has moved when its luminance changes by more than this. 0.05 is 12.75 of 255: above
#: JPEG re-encoding noise, which is a couple of levels, and below a visible exposure change.
DEFAULT_THRESHOLD: float = 0.05

#: "Dark" is the lowest quarter of the luminance range. ExDark's frames are low-light by
#: construction, so this is the band the restoration is supposed to act on; the same statistics
#: over all pixels would be dominated by the brighter parts of each frame.
DEFAULT_DARK_CUT: float = 0.25

#: Rec.709 weights on the linear RGB channels, applied to a BGR array.
_LUMA_WEIGHTS = np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)


def luma(frame: np.ndarray) -> np.ndarray:
    """Luminance in ``[0, 1]`` of a BGR ``uint8`` frame.

    Args:
        frame: ``(H, W, 3)`` BGR, as :func:`src.evaluate._read_image` returns it.

    Returns:
        ``(H, W)`` float32 luminance.
    """
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"a frame is (H, W, 3); got shape {array.shape}")
    if array.dtype != np.uint8:
        raise ValueError(f"a frame is uint8; got {array.dtype}")
    return (array.astype(np.float32) / 255.0) @ _LUMA_WEIGHTS


@dataclass(frozen=True)
class FrameShift:
    """What one arm did to one frame.

    Attributes:
        image_id: The frame's stem, so a reader can find it again.
        luma_before: Mean luminance of the source frame, 0..1.
        luma_after: Mean luminance of the restored frame, 0..1.
        shift: ``luma_after - luma_before``. Positive is brighter.
        moved: Share of all pixels whose luminance changed by more than the threshold.
        dark_share: Share of the source frame's pixels below the dark cut.
        dark_shift: Mean shift over those dark pixels, or ``None`` when the frame has none.
        dark_moved: Share of those dark pixels moved by more than the threshold.
    """

    image_id: str
    luma_before: float
    luma_after: float
    shift: float
    moved: float
    dark_share: float
    dark_shift: float | None
    dark_moved: float | None

    def as_row(self) -> dict[str, Any]:
        """The record as a flat row, for a CSV or a JSON summary."""
        return {
            "frame": self.image_id,
            "luma_before": self.luma_before,
            "luma_after": self.luma_after,
            "shift": self.shift,
            "moved": self.moved,
            "dark_share": self.dark_share,
            "dark_shift": self.dark_shift,
            "dark_moved": self.dark_moved,
        }


def frame_shift(
    before: np.ndarray,
    after: np.ndarray,
    *,
    image_id: str = "",
    threshold: float = DEFAULT_THRESHOLD,
    dark_cut: float = DEFAULT_DARK_CUT,
) -> FrameShift:
    """Compare a source frame with the same frame restored.

    Args:
        before: The source frame, BGR ``uint8``.
        after: The restored frame, BGR ``uint8``, the same shape as ``before``.
        image_id: Name recorded in the result.
        threshold: A pixel counts as moved when its luminance changes by more than this.
        dark_cut: Pixels of the source below this luminance form the dark strata.

    Returns:
        The frame's shift record.

    Raises:
        ValueError: when the two frames are not the same shape, which would compare two
            different crops rather than one frame before and after.
    """
    source = luma(before)
    restored = luma(after)
    if source.shape != restored.shape:
        raise ValueError(
            f"restored frame is {restored.shape} and the source is {source.shape}; the two must "
            "be the same frame at the same size"
        )
    delta = restored - source
    moved = float(np.count_nonzero(np.abs(delta) > threshold)) / float(delta.size)
    dark = source < dark_cut
    dark_count = int(np.count_nonzero(dark))
    return FrameShift(
        image_id=image_id,
        luma_before=float(source.mean()),
        luma_after=float(restored.mean()),
        shift=float(delta.mean()),
        moved=moved,
        dark_share=float(dark_count) / float(delta.size),
        dark_shift=float(delta[dark].mean()) if dark_count else None,
        dark_moved=(
            float(np.count_nonzero(np.abs(delta[dark]) > threshold)) / float(dark_count)
            if dark_count
            else None
        ),
    )


def summarise_shifts(shifts: Sequence[FrameShift]) -> dict[str, Any]:
    """Mean, spread and range of every field across a run's frames.

    The spread is the standard deviation across frames, not across pixels: the question is how
    consistently an arm treated the split, so a frame that was lifted twice as far as the rest
    has to show up in the sd rather than average away.

    Args:
        shifts: One record per frame.

    Returns:
        ``{"frames": n, "<field>_mean": ..., "<field>_sd": ..., "<field>_min": ...,
        "<field>_max": ...}`` for shift, moved, dark_shift and dark_moved. A field that no frame
        reported (a split with no dark pixels) is ``None`` throughout rather than zero.

    Raises:
        ValueError: when there are no frames to summarise, so an empty split is never reported as
            a row of zeros.
    """
    if not shifts:
        raise ValueError("no frames to summarise")
    summary: dict[str, Any] = {"frames": len(shifts)}
    for field in ("shift", "moved", "dark_shift", "dark_moved"):
        values = [getattr(item, field) for item in shifts]
        present = np.array([value for value in values if value is not None], dtype=np.float64)
        if present.size == 0:
            summary[f"{field}_mean"] = None
            summary[f"{field}_sd"] = None
            summary[f"{field}_min"] = None
            summary[f"{field}_max"] = None
            continue
        summary[f"{field}_mean"] = float(present.mean())
        summary[f"{field}_sd"] = float(present.std(ddof=1)) if present.size > 1 else 0.0
        summary[f"{field}_min"] = float(present.min())
        summary[f"{field}_max"] = float(present.max())
    summary["frames_with_dark_pixels"] = sum(1 for item in shifts if item.dark_shift is not None)
    return summary


def measure_frames(
    transform: Any,
    frames: Iterable[tuple[str, np.ndarray]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    dark_cut: float = DEFAULT_DARK_CUT,
) -> list[FrameShift]:
    """Restore every frame through ``transform`` and record what it did to it.

    The transform is whatever the run used - in practice a
    :class:`src.stage3.RestorerTransform` - so this measures the same pixel path the detector
    saw, not a second implementation of it.

    Args:
        transform: Callable taking one BGR ``uint8`` frame and returning the restored one.
        frames: ``(image_id, frame)`` pairs, in the order to process them.
        threshold: Passed to :func:`frame_shift`.
        dark_cut: Passed to :func:`frame_shift`.

    Returns:
        One record per frame, in the order given.
    """
    shifts: list[FrameShift] = []
    for image_id, frame in frames:
        restored = transform(frame)
        shifts.append(
            frame_shift(
                frame,
                restored,
                image_id=image_id,
                threshold=threshold,
                dark_cut=dark_cut,
            )
        )
    return shifts
