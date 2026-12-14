"""BRISQUE: the paper's primary quality axis, pinned to a reference implementation.

Why this one
------------
BRISQUE is the x-axis the transfer coefficient is measured on, so a reviewer will ask which
implementation produced it. "The authors' trained model, run through OpenCV's
``cv2.quality.QualityBRISQUE``" is an answer; "a reimplementation inside some library" is a
question. So this module calls the reference implementation and nothing else:

* ``opencv-contrib-python``, pinned in both requirements files. ``cv2.quality`` lives in the
  contrib distribution, not in ``opencv-python-headless``; the two pin the same version, so
  the ``cv2`` they install is the same build with the extra module present.
* the two model files from the ``opencv_contrib`` repository, downloaded at run time into the
  same cache the external weights use, and verified by byte size and sha256 before use.
  Never committed: they are 568 KB of trained parameters, and a repository is not where a
  model file belongs.

The score is computed on **luma**
---------------------------------
The reference model is trained on greyscale images, so the frame is converted with
``cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)`` before scoring. That is the reference recipe and
it is what a reviewer expects, and it has a consequence the paper has to state: a restorer's
**colour cast does not enter the primary axis**. For the in-house families, which are trained
on RGB pairs, that is a small omission. For the external arms it is a large one - Zero-DCE and
Retinexformer are exactly the methods that shift colour while brightening - so a row where
BRISQUE improves and the detector does not may be saying something about colour that this
axis cannot see. That belongs in the limitations, not in a footnote.

A second implementation, for the ordering only
----------------------------------------------
``piq.brisque`` computes the same index from its own weights. The two will not agree on the
absolute scale, and they are not supposed to: what matters is whether they **order** the
frames the same way, because the transfer coefficient reads a slope off that ordering. When
they disagree, the disagreement is a property of the metric and is reported as such; neither
implementation is treated as the correct one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.external import fetch_weights, weights_cache_dir

__all__ = [
    "BRISQUE_MODEL",
    "BRISQUE_RANGE",
    "ModelFile",
    "brisque",
    "brisque_many",
    "compare_orderings",
    "piq_brisque",
]


@dataclass(frozen=True)
class ModelFile:
    """One downloaded model file, with the facts needed to trust it.

    The fields are the ones :func:`src.external.fetch_weights` reads, so the download and its
    verification are the same code that guards the external weights rather than a second
    implementation of the same idea.
    """

    filename: str
    url: str
    byte_size: int
    sha256: str
    source: str


#: The trained SVR model and its feature ranges, from ``opencv_contrib`` 4.x
#: (``modules/quality/samples``). Read and hashed on 2026-12-13.
BRISQUE_MODEL = ModelFile(
    filename="brisque_model_live.yml",
    url=(
        "https://raw.githubusercontent.com/opencv/opencv_contrib/4.x/modules/quality/"
        "samples/brisque_model_live.yml"
    ),
    byte_size=567_815,
    sha256="4c44c7eec9e5139830c0bb0e4a044c9cd351ba5bbc9e3798beca3243e2782ff4",
    source="opencv_contrib 4.x, modules/quality/samples/brisque_model_live.yml",
)

BRISQUE_RANGE = ModelFile(
    filename="brisque_range_live.yml",
    url=(
        "https://raw.githubusercontent.com/opencv/opencv_contrib/4.x/modules/quality/"
        "samples/brisque_range_live.yml"
    ),
    byte_size=1_356,
    sha256="a18427f4f7ad087524bd0d63389649a3899b51ca6d44a4d5f8d8171f1f914a9c",
    source="opencv_contrib 4.x, modules/quality/samples/brisque_range_live.yml",
)

#: The frame size below which the index is not defined: BRISQUE computes MSCN statistics on
#: blocks, and a frame smaller than this produces a score that means nothing.
MIN_SIDE = 16


def _quality_module() -> Any:
    """``cv2.quality``, with a message that says which package provides it."""
    try:
        import cv2
    except ModuleNotFoundError as error:  # pragma: no cover - opencv is a hard dependency
        raise ModuleNotFoundError(f"BRISQUE needs opencv: {error}") from error
    if not hasattr(cv2, "quality"):
        raise ModuleNotFoundError(
            "this cv2 has no `quality` module, so it is opencv-python or "
            "opencv-python-headless rather than opencv-contrib-python. Both requirements "
            "files pin opencv-contrib-python; install it before measuring the quality axis."
        )
    return cv2


def _scorer(cache_dir: Path | str | None = None) -> Any:
    """The pinned BRISQUE scorer, built once per process.

    Parsing a 568 KB YAML of support vectors per frame would dominate the cost of a 2,563
    frame pass, so the object is cached.
    """
    global _SCORER
    if _SCORER is None:
        cv2 = _quality_module()
        directory = Path(cache_dir) if cache_dir is not None else weights_cache_dir()
        model = fetch_weights(BRISQUE_MODEL, directory)
        ranges = fetch_weights(BRISQUE_RANGE, directory)
        _SCORER = cv2.quality.QualityBRISQUE_create(str(model), str(ranges))
    return _SCORER


_SCORER: Any = None


def luma(frame: np.ndarray) -> np.ndarray:
    """The greyscale frame BRISQUE is computed on, from a BGR ``uint8`` frame.

    **This function is the one conversion.** The test, the production path and anything else
    that scores a frame call it, so there is no second opinion about coefficients to drift.

    BGR, because that is what the detector path carries; a caller holding RGB must swap the
    channels first. The coefficients are OpenCV's ``COLOR_BGR2GRAY``, which are the BT.601
    luma weights and are bit-identical to what PIL's ``convert("L")`` produces on the same
    image (checked: zero difference over the fixture, and scoring the same grey as ``uint8``
    or as ``float32`` returns the same number to the last digit). Getting the channel order
    wrong moves the score by a point or two and raises nothing, which is why the known-value
    test pins the exact number this function produces.
    """
    cv2 = _quality_module()
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"BRISQUE takes a BGR uint8 frame, got {frame.dtype} with shape {frame.shape}"
        )
    height, width = frame.shape[:2]
    if min(height, width) < MIN_SIDE:
        raise ValueError(
            f"a {height}x{width} frame is below the {MIN_SIDE} px a side BRISQUE needs"
        )
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def brisque(frame: np.ndarray, *, cache_dir: Path | str | None = None) -> float:
    """The BRISQUE score of one BGR ``uint8`` frame. Lower is better.

    Pass the frame exactly as the pipeline produced it. The index is computed from MSCN
    statistics over the pixel grid and it is sensitive to sub-level quantisation: the fixture
    frame darkened in float32 on its greyscale scores 46.50420379638672, and the same frame
    darkened in BGR ``uint8`` - the way a restorer's output actually arrives - scores
    44.29161071777344. Two and a bit points, from where the rounding happens. A caller holding
    a float intermediate must round it to the ``uint8`` frame the detector would have seen,
    not hand the float in.

    Args:
        frame: The frame, BGR ``uint8``, as the detector path carries it.
        cache_dir: Where the model files are cached; defaults to the weights cache.

    Returns:
        The score. It is not comparable across implementations, only within this one.
    """
    return float(_scorer(cache_dir).compute(luma(frame))[0])


def brisque_many(
    frames: Sequence[np.ndarray], *, cache_dir: Path | str | None = None
) -> np.ndarray:
    """BRISQUE for a sequence of frames, in order."""
    scorer = _scorer(cache_dir)
    return np.asarray(
        [float(scorer.compute(luma(frame))[0]) for frame in frames], dtype=np.float64
    )


def piq_brisque(frame: np.ndarray) -> float:
    """BRISQUE from ``piq``, for the ordering comparison only.

    ``piq`` downloads its own SVM weights on first use, into the torch hub cache, so this
    number depends on a file this project does not pin. That is exactly why it is used to
    check the *ordering* and never quoted as a score.

    Args:
        frame: The frame, BGR ``uint8``.

    Returns:
        ``piq``'s score for the luma of that frame.

    Raises:
        ModuleNotFoundError: when ``piq`` is not installed.
    """
    try:
        import piq
        import torch
    except ModuleNotFoundError as error:  # pragma: no cover - pinned in requirements
        raise ModuleNotFoundError(f"the ordering cross-check needs piq: {error}") from error
    grey = luma(frame).astype(np.float32) / 255.0
    tensor = torch.from_numpy(grey)[None, None].repeat(1, 3, 1, 1)
    with torch.no_grad():
        return float(piq.brisque(tensor, data_range=1.0))


def compare_orderings(
    frames: Sequence[np.ndarray], *, cache_dir: Path | str | None = None
) -> dict[str, Any]:
    """Do the reference implementation and ``piq`` order these frames the same way?

    The transfer coefficient reads a slope off the ordering of frames by quality, so an
    ordering the two implementations disagree about is a fact about the axis, not a tie to be
    broken. Both orderings are reported with the Spearman between them and its n; when the
    two disagree in sign, ``agrees_in_sign`` is False and the report has to say so rather than
    quoting the reference implementation's slope as if it were the metric's.

    Args:
        frames: BGR ``uint8`` frames.
        cache_dir: Where the reference model files are cached.

    Returns:
        ``{n, reference, piq, rho, p_value, agrees_in_sign, note}`` where ``reference`` and
        ``piq`` are the two score arrays in frame order.
    """
    from src.stats import spearman

    reference = brisque_many(frames, cache_dir=cache_dir)
    other = np.asarray([piq_brisque(frame) for frame in frames], dtype=np.float64)
    correlation = spearman(reference, other)
    rho = correlation.get("rho")
    return {
        "n": int(len(frames)),
        "reference": reference,
        "piq": other,
        "rho": rho,
        "p_value": correlation.get("p_value"),
        "agrees_in_sign": bool(rho is not None and rho > 0),
        "note": (
            "the two implementations do not share a scale, so only the ordering is compared; "
            "a negative or weak rho means the primary axis orders frames differently depending "
            "on which implementation is asked, and any slope read off it carries that"
        ),
    }
