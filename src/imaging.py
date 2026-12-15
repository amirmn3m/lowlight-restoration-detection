"""One place that decodes an image from a path, and one error that names the file.

Why this module exists. A truncated or corrupt image used to fail wherever it
happened to be read, with the decoder's own exception and no path in it: a smoke
tree with one truncated file ran ``scripts/make_data_card.py`` and died on the first
read with a traceback ending in ``OSError: Truncated File Read`` and nothing to say
which of 7,363 images it was. The fix has to be in one place, because the callers
are many - the paired loader, the data card, the dataset verification, the Stage 3
geometry scan, the preflight, the Streamlit viewer, the external-arm adapter - and
patching one of them leaves the others just as blind.

Two entry points, because the callers want two different things:

* :func:`open_image` decodes the pixels and returns a PIL image. It calls
  ``load()`` before returning, which is the point: PIL reads the header at
  ``open`` and the pixel data later, so a truncated file opens fine and only fails
  when something finally touches the pixels, which may be several frames further
  into a loop and in a different function. Loading here moves the failure to the
  line that names the file.
* :func:`image_size` reads the dimensions, which is all a caller that is checking
  geometry needs, and raises the same error type so a caller that catches one
  catches both.
* :func:`read_bgr` is the OpenCV path: bytes in, BGR array out, and a ``None`` from
  ``imdecode`` turned into the same named error rather than a downstream crash on
  ``None.shape``.

Every error message carries the path, the file's size and, when the decoder says so,
the fact that the file is truncated - which is the sentence that tells a reader
whether to re-download the dataset or look at the disk.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

__all__ = ["ImageDecodeError", "image_size", "image_size_or_none", "open_image", "read_bgr"]


class ImageDecodeError(RuntimeError):
    """An image could not be decoded. The message names the file and the reason."""


def _describe(path: Path, exc: BaseException) -> str:
    """The message: the path, its size, the decoder's reason and what to do about it."""
    try:
        size = path.stat().st_size
    except OSError:
        size = None
    where = f"the image at {path}"
    if size is not None:
        where += f" ({size:,} bytes)"
    detail = f"{type(exc).__name__}: {exc}"
    hint = ""
    text = str(exc).lower()
    if "truncated" in text:
        hint = (
            ". The file is truncated: it ends before the image data does, which is what a"
            " download that was cut off, or a copy that was interrupted, leaves behind"
        )
    elif "cannot identify image file" in text or "unrecognized" in text:
        hint = ". The bytes are not an image this decoder recognises, or the file is empty"
    return f"cannot decode {where}: {detail}{hint}"


def open_image(path: str | Path, *, mode: str | None = None) -> Image.Image:
    """Open and fully decode one image, or raise :class:`ImageDecodeError` naming it.

    Args:
        path: The image file.
        mode: A PIL mode to convert to, usually ``"RGB"``. The conversion happens
            here so a file that decodes but cannot be converted fails with its path
            in the message too.

    Returns:
        A loaded PIL image. It is still a context manager, so ``with open_image(...)``
        works where ``with Image.open(...)`` used to.

    Raises:
        ImageDecodeError: when the file cannot be opened, decoded or converted.
    """
    path = Path(path)
    try:
        image = Image.open(path)
    except Exception as exc:  # noqa: BLE001 - every failure here is "cannot decode"
        raise ImageDecodeError(_describe(path, exc)) from exc
    try:
        # The pixels, not just the header: a truncated file opens happily and only
        # fails here, and this is where the path is in hand.
        image.load()
        if mode is not None and image.mode != mode:
            image = image.convert(mode)
            image.load()
    except Exception as exc:  # noqa: BLE001 - same reason
        raise ImageDecodeError(_describe(path, exc)) from exc
    return image


def image_size(path: str | Path) -> tuple[int, int]:
    """``(width, height)`` from the header, or :class:`ImageDecodeError` naming the file.

    Header only, because the callers that want a size scan the whole dataset and do
    not need the pixels.
    """
    path = Path(path)
    try:
        with Image.open(path) as handle:
            return int(handle.width), int(handle.height)
    except Exception as exc:  # noqa: BLE001 - every failure here is "cannot decode"
        raise ImageDecodeError(_describe(path, exc)) from exc


def image_size_or_none(path: str | Path) -> tuple[int, int] | None:
    """``(width, height)``, or ``None`` when the file will not open.

    For the callers that scan a whole dataset and report the files they could not read
    elsewhere: the preflight and the data verifier both want a size where there is one and a
    ``None`` where there is not, and each used to carry its own six-line copy of this wrapper.
    """
    try:
        return image_size(path)
    except ImageDecodeError:
        return None


def read_bgr(path: str | Path) -> np.ndarray:
    """Decode one image to a BGR ``uint8`` array, or raise naming the file.

    Through the file's bytes rather than ``cv2.imread``: ``imread`` takes the path
    through the C library's narrow-character call, so on Windows a path holding any
    non-ASCII character is simply not found. ``np.fromfile`` takes it through
    Python's own file handling, which is Unicode everywhere, and ``imdecode`` is the
    decoder ``imread`` calls once it has the bytes.

    ``imdecode`` returns ``None`` instead of raising, which is how a corrupt frame
    became a crash on ``None.shape`` three functions later. It is an error here.
    """
    import cv2  # noqa: PLC0415 - keeps the import out of stages that never decode

    path = Path(path)
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise ImageDecodeError(_describe(path, exc)) from exc
    if encoded.size == 0:
        raise ImageDecodeError(
            f"cannot decode the image at {path}: the file is empty (0 bytes)"
        )
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ImageDecodeError(
            f"cannot decode the image at {path} ({encoded.size:,} bytes): OpenCV's decoder"
            " returned nothing, so the bytes are not a complete image of a format it reads"
        )
    return image
