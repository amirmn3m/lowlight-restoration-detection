"""Read the ExDark authors' own annotation release (``ExDark_Annno``).

The authors ship one text file per image, in a folder named after the image's
own class, in the format of Piotr's Computer Vision Matlab Toolbox (``bbGt``)::

    % bbGt version=3
    Bus 48 118 485 184 0 0 0 0 0 0 0
    People 302 200 43 128 0 0 0 0 0 0 0

The first line is a header. Every other line is one object: the class name, then
``l t w h`` in pixels from the left and top, then seven columns the authors mark
as unused (occlusion and orientation). Boxes are ``left, top, width, height``,
the same convention as the COCO files the mirror ships, so the rest of the
conversion is unchanged.

Three things are loud here rather than silent, because each of them is a way to
lose boxes without noticing:

* an image with no annotation file at all stops the load. The authors ship one
  file per image, so a missing file means the image would convert to an empty
  label and its boxes would vanish from the dataset;
* annotation files are matched to images by stem, case-insensitively, because
  the archive contains ``2015_00391.jpg.txt`` for the image ``2015_00391.JPG``
  and an exact-name match silently drops its seven boxes;
* a malformed line stops the load instead of being skipped.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from src.constants import IGNORED_FILENAMES, IMAGE_EXTENSIONS
from src.data.annotations import Annotation, ConversionError, ImageRecord

__all__ = [
    "SourceComparison",
    "annotation_stem",
    "compare_sources",
    "index_annotation_files",
    "load_official_annotations",
    "parse_annotation_file",
    "parse_annotation_lines",
]

#: Suffix the authors append to the image name to name the annotation file.
ANNOTATION_SUFFIX = ".txt"

#: Columns of the ``bbGt`` line that this project reads: class, left, top, w, h.
_BOX_COLUMNS = 5


def annotation_stem(path: Path) -> str:
    """The image stem an annotation file describes, lower-cased.

    ``ExDark_Annno/Bus/2015_02161.jpg.txt`` becomes ``2015_02161``, and
    ``ExDark_Annno/Bicycle/2015_00391.jpg.txt`` becomes ``2015_00391``, which is
    what the image ``2015_00391.JPG`` also becomes. Extension case never matters.
    """
    name = path.name
    if name.lower().endswith(ANNOTATION_SUFFIX):
        name = name[: -len(ANNOTATION_SUFFIX)]
    return Path(name).stem.lower()


def parse_annotation_lines(lines: Iterable[str], where: str) -> list[tuple[str, float, float, float, float]]:
    """Parse the body of one annotation file into ``(class, l, t, w, h)`` rows.

    Args:
        lines: The file's lines, header included.
        where: Name used in error messages.

    Raises:
        ConversionError: on a line with too few columns or a non-numeric box.
    """
    rows: list[tuple[str, float, float, float, float]] = []
    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue  # blank line or the bbGt header
        fields = stripped.split()
        if len(fields) < _BOX_COLUMNS:
            raise ConversionError(
                f"{where}:{line_number}: expected at least {_BOX_COLUMNS} columns "
                f"(class l t w h), got {len(fields)}: {stripped!r}"
            )
        try:
            left, top, width, height = (float(value) for value in fields[1:_BOX_COLUMNS])
        except ValueError as exc:
            raise ConversionError(
                f"{where}:{line_number}: box coordinates are not numbers: {stripped!r}"
            ) from exc
        rows.append((fields[0], left, top, width, height))
    return rows


def parse_annotation_file(path: Path) -> list[tuple[str, float, float, float, float]]:
    """Read and parse one annotation file."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ConversionError(f"could not read annotation file {path}: {exc}") from exc
    return parse_annotation_lines(text.splitlines(), str(path))


def index_annotation_files(annotations_dir: Path) -> tuple[dict[str, Path], list[Path]]:
    """Map image stem -> annotation file below ``annotations_dir``.

    Args:
        annotations_dir: The extracted ``ExDark_Annno`` folder.

    Returns:
        ``(index, unmatched)`` where ``unmatched`` lists ``*.txt`` files that are
        not annotation files (the archive also carries ``imageclasslist.txt`` at
        its top level), so the caller can report them instead of counting them
        as data.

    Raises:
        ConversionError: when the directory is missing, holds no annotation file,
            or two files claim the same stem.
    """
    if not annotations_dir.is_dir():
        raise ConversionError(
            f"the authors' annotation folder is not there: {annotations_dir}\n"
            "Run scripts/download_data.py to fetch it, or point data.exdark at a copy."
        )

    index: dict[str, Path] = {}
    unmatched: list[Path] = []
    for path in sorted(annotations_dir.rglob(f"*{ANNOTATION_SUFFIX}")):
        if not path.is_file() or path.name in IGNORED_FILENAMES or path.name.startswith("._"):
            continue
        if path.parent == annotations_dir:
            # The archive also carries ``imageclasslist.txt`` next to the class
            # folders. The authors' annotations always sit inside a class folder,
            # so a text file at the top level is not one of them.
            unmatched.append(path)
            continue
        stem = annotation_stem(path)
        if not stem:
            unmatched.append(path)
            continue
        previous = index.get(stem)
        if previous is not None and previous != path:
            raise ConversionError(
                f"{path} and {previous} both describe the image stem {stem!r}; "
                "one of them would be ignored, so the conversion stops instead"
            )
        index[stem] = path

    if not index:
        raise ConversionError(f"no annotation files found below {annotations_dir}")
    return index, unmatched


def load_official_annotations(
    annotations_dir: Path,
    images_dir: Path,
    logger: logging.Logger | None = None,
) -> tuple[dict[str, ImageRecord], dict[str, list[Annotation]], dict[int, str]]:
    """Load the authors' annotations, keyed by the image file names on disk.

    The image dimensions are left unknown (``size_known=False``) on purpose: the
    authors' files carry boxes but no image size, and the pixels are the only
    trustworthy source for it, so the converter reads it from the image itself.

    Args:
        annotations_dir: The extracted ``ExDark_Annno`` folder.
        images_dir: Folder holding the ExDark images.
        logger: Optional logger for the report line.

    Returns:
        ``(images, annotations, categories)`` in the same shape
        :func:`src.data.exdark_to_yolo.load_coco_annotations` returns, so the
        converter does not care which source it was given.

    Raises:
        ConversionError: when the annotation index is unusable, an image has no
            annotation file, an annotation file names an image that is not on
            disk, or a class name is empty.
    """
    if not images_dir.is_dir():
        raise ConversionError(f"ExDark images not found at {images_dir}")

    index, unmatched = index_annotation_files(annotations_dir)

    images_on_disk: dict[str, Path] = {}
    for path in sorted(images_dir.iterdir()):
        if path.is_file() and path.name not in IGNORED_FILENAMES and path.suffix.lower() in IMAGE_EXTENSIONS:
            images_on_disk[path.stem.lower()] = path

    if not images_on_disk:
        raise ConversionError(f"no images found in {images_dir}")

    missing = sorted(stem for stem in images_on_disk if stem not in index)
    if missing:
        preview = ", ".join(missing[:5])
        raise ConversionError(
            f"{len(missing)} image(s) in {images_dir} have no annotation file in "
            f"{annotations_dir}: {preview}"
            + (" ..." if len(missing) > 5 else "")
            + "\nThe authors ship one file per image, so this means the annotations "
            "and the images do not belong together, and every one of these images "
            "would silently convert to an empty label."
        )

    orphaned = sorted(stem for stem in index if stem not in images_on_disk)
    if orphaned:
        preview = ", ".join(orphaned[:5])
        raise ConversionError(
            f"{len(orphaned)} annotation file(s) describe images that are not in "
            f"{images_dir}: {preview}" + (" ..." if len(orphaned) > 5 else "")
        )

    images: dict[str, ImageRecord] = {}
    annotations: dict[str, list[Annotation]] = {}
    class_names: list[str] = []

    for stem, image_path in sorted(images_on_disk.items(), key=lambda item: item[1].name):
        file_name = image_path.name
        images[file_name] = ImageRecord(
            file_name=file_name,
            width=0,
            height=0,
            image_id=len(images),
            size_known=False,
        )
        rows = parse_annotation_file(index[stem])
        boxes: list[Annotation] = []
        for class_name, left, top, width, height in rows:
            name = class_name.strip()
            if not name:
                raise ConversionError(f"{index[stem]}: a box has an empty class name")
            if name not in class_names:
                class_names.append(name)
            boxes.append(
                Annotation(file_name=file_name, category=name, bbox=(left, top, width, height))
            )
        annotations[file_name] = boxes

    categories = {number: name for number, name in enumerate(sorted(class_names))}

    if logger is not None:
        total = sum(len(boxes) for boxes in annotations.values())
        logger.info(
            "official annotations: %d images, %d boxes, %d classes from %s",
            len(images),
            total,
            len(categories),
            annotations_dir,
        )
        if unmatched:
            logger.info(
                "%d text file(s) below %s are not annotations and were ignored: %s",
                len(unmatched),
                annotations_dir,
                [path.name for path in unmatched[:5]],
            )
    return images, annotations, categories


@dataclass(frozen=True)
class SourceComparison:
    """How two annotation sources differ, image by image."""

    images_official: int
    images_mirror: int
    boxes_official: int
    boxes_mirror: int
    images_only_in_official: tuple[str, ...]
    images_only_in_mirror: tuple[str, ...]
    images_with_different_box_counts: tuple[tuple[str, int, int], ...]

    @property
    def agrees(self) -> bool:
        """True when the two sources carry exactly the same boxes."""
        return not (
            self.images_only_in_official
            or self.images_only_in_mirror
            or self.images_with_different_box_counts
        )

    def summary(self) -> str:
        """One line for a log or a verification check."""
        if self.agrees:
            return (
                f"the two sources agree: {self.boxes_official} boxes over "
                f"{self.images_official} images"
            )
        parts = [
            f"official {self.boxes_official} boxes over {self.images_official} images, "
            f"mirror {self.boxes_mirror} over {self.images_mirror}"
        ]
        if self.images_with_different_box_counts:
            preview = ", ".join(
                f"{name} ({official} vs {mirror})"
                for name, official, mirror in self.images_with_different_box_counts[:5]
            )
            parts.append(
                f"{len(self.images_with_different_box_counts)} image(s) with a different "
                f"box count: {preview}"
            )
        if self.images_only_in_official:
            parts.append(f"only in official: {list(self.images_only_in_official[:5])}")
        if self.images_only_in_mirror:
            parts.append(f"only in mirror: {list(self.images_only_in_mirror[:5])}")
        return "; ".join(parts)


def _key(file_name: str) -> str:
    return Path(file_name).stem.lower()


def compare_sources(
    official: tuple[dict[str, ImageRecord], dict[str, list[Annotation]], dict[int, str]],
    mirror: tuple[dict[str, ImageRecord], dict[str, list[Annotation]], dict[int, str]],
) -> SourceComparison:
    """Compare the authors' annotations with another source, per image.

    Only counts are compared here, not coordinates: this answers "which images
    carry a different number of boxes", which is the failure a mirror can
    introduce without any coordinate being wrong.
    """
    official_images, official_boxes, _ = official
    mirror_images, mirror_boxes, _ = mirror

    official_by_stem = {_key(name): name for name in official_images}
    mirror_by_stem = {_key(name): name for name in mirror_images}

    only_official = tuple(sorted(set(official_by_stem) - set(mirror_by_stem)))
    only_mirror = tuple(sorted(set(mirror_by_stem) - set(official_by_stem)))

    different: list[tuple[str, int, int]] = []
    for stem in sorted(set(official_by_stem) & set(mirror_by_stem)):
        official_name = official_by_stem[stem]
        mirror_name = mirror_by_stem[stem]
        left = len(official_boxes.get(official_name, []))
        right = len(mirror_boxes.get(mirror_name, []))
        if left != right:
            different.append((official_name, left, right))

    return SourceComparison(
        images_official=len(official_images),
        images_mirror=len(mirror_images),
        boxes_official=sum(len(boxes) for boxes in official_boxes.values()),
        boxes_mirror=sum(len(boxes) for boxes in mirror_boxes.values()),
        images_only_in_official=only_official,
        images_only_in_mirror=only_mirror,
        images_with_different_box_counts=tuple(different),
    )
