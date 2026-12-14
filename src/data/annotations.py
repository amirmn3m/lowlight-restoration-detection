"""The vocabulary shared by every ExDark annotation reader.

Both annotation sources - the authors' ``ExDark_Annno`` text files and the
mirror's COCO JSON - describe the same two things: an image with a size, and
boxes in absolute pixels. Keeping those two record types here means a reader
can be added without the converter caring where the boxes came from, and
without the two readers importing each other.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Annotation", "ConversionError", "ImageRecord"]


class ConversionError(RuntimeError):
    """Raised when the annotations cannot be converted without losing data."""


@dataclass(frozen=True)
class ImageRecord:
    """One image, with the size its annotation file claims.

    ``size_known`` is false when the source carries no image size at all (the
    authors' files do not), which tells the converter to take the size from the
    image itself rather than treating the declared size as a disagreement.
    """

    file_name: str
    width: int
    height: int
    image_id: int
    size_known: bool = True


@dataclass(frozen=True)
class Annotation:
    """One box, still in absolute ``x, y, w, h`` pixel coordinates."""

    file_name: str
    category: str
    bbox: tuple[float, float, float, float]
