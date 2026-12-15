"""ExDark annotations -> YOLO labels.

YOLO wants one text file per image with normalised ``class cx cy w h``. This
module owns that conversion, the official split, and the derived dataset in COCO
label space that the Stage 1 baseline is scored on.

Boxes are read from the authors' own release (``ExDark_Annno``, one text file
per image, :mod:`src.data.exdark_official`) by default. The Hugging Face mirror's
COCO JSON is kept as a fallback for a machine that does not have the official
archive, and the conversion report always records which of the two was used,
because the two are not interchangeable in one respect: the mirror drops the
seven boxes of ``2015_00391``.

Things that are deliberately loud rather than silent:

* a box with no area after clipping is dropped and counted;
* an image listed in the split file but missing on disk stops the conversion;
* an image with no annotation file stops it (the authors ship one per image);
* two images sharing a stem (which would collide into one label file) stop it;
* an image whose annotation header disagrees with the pixels is converted from
  the pixels, and the disagreement is counted and logged.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import shutil
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

from src.config import Config
from src.constants import COCO80_NAMES, EXDARK_TO_COCO_ID, IMAGE_EXTENSIONS, LIGHTING_TYPES
from src.data.annotations import Annotation, ConversionError, ImageRecord
from src.data.exclusions import split_membership
from src.data.exdark_official import load_official_annotations
from src.logging_utils import write_json
from src.visualize import draw_yolo_boxes, read_yolo_label, yolo_to_pixels

__all__ = [
    "Annotation",
    "ConversionError",
    "ImageRecord",
    "build_coco_space_dataset",
    "convert_exdark_to_yolo",
    "count_boxes_per_class",
    "label_lines",
    "load_classlist",
    "load_coco_annotations",
    "load_exdark_annotations",
    "annotation_source_path",
    "normalise_box",
    "write_data_yaml",
    "write_visual_samples",
]

SPLITS = ("train", "val", "test")


def load_coco_annotations(
    paths: Sequence[Path],
) -> tuple[dict[str, ImageRecord], dict[str, list[Annotation]], dict[int, str]]:
    """Read one or more COCO files and index them by image file name.

    Args:
        paths: COCO JSON files (the mirror splits its annotations in two).

    Returns:
        ``(images, annotations, categories)`` where ``images`` maps file name to
        :class:`ImageRecord`, ``annotations`` maps file name to its boxes and
        ``categories`` maps category id to the stored category name.

    Raises:
        ConversionError: on a missing file, a malformed document, a category id
            with no name, or the same file name appearing with two image sizes.
    """
    images: dict[str, ImageRecord] = {}
    annotations: dict[str, list[Annotation]] = {}
    categories: dict[int, str] = {}

    for path in paths:
        if not path.is_file():
            raise ConversionError(
                f"annotation file not found: {path}\n"
                "Run scripts/download_data.py first, or point paths.data_root at the data."
            )
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConversionError(f"{path} is not valid JSON: {exc}") from exc

        for category in document.get("categories", []):
            categories[int(category["id"])] = str(category["name"])

        by_id: dict[int, str] = {}
        for entry in document.get("images", []):
            record = ImageRecord(
                file_name=str(entry["file_name"]),
                width=int(entry["width"]),
                height=int(entry["height"]),
                image_id=int(entry["id"]),
            )
            previous = images.get(record.file_name)
            if previous is not None and (previous.width, previous.height) != (record.width, record.height):
                raise ConversionError(
                    f"{record.file_name} appears twice with different sizes "
                    f"({previous.width}x{previous.height} and {record.width}x{record.height})"
                )
            images[record.file_name] = record
            by_id[record.image_id] = record.file_name
            annotations.setdefault(record.file_name, [])

        for entry in document.get("annotations", []):
            file_name = by_id.get(int(entry["image_id"]))
            if file_name is None:
                raise ConversionError(
                    f"{path}: annotation {entry.get('id')} refers to image id "
                    f"{entry['image_id']}, which is not listed in 'images'"
                )
            category_id = int(entry["category_id"])
            if category_id not in categories:
                raise ConversionError(
                    f"{path}: annotation {entry.get('id')} uses category id {category_id}, "
                    "which has no entry in 'categories'"
                )
            x, y, w, h = (float(value) for value in entry["bbox"])
            annotations[file_name].append(
                Annotation(file_name=file_name, category=categories[category_id], bbox=(x, y, w, h))
            )

    if not images:
        raise ConversionError(f"no images listed in {[str(path) for path in paths]}")
    return images, annotations, categories


#: Where the annotations may come from. ``auto`` prefers the authors' own
#: release and falls back to the mirror's COCO files, saying so in the log and in
#: the conversion report.
ANNOTATION_SOURCES: tuple[str, ...] = ("auto", "official", "mirror")


def annotation_source_path(cfg: Config) -> Path:
    """The folder the authors' annotation release is expected in."""
    return cfg.paths.exdark_raw / cfg.data.exdark.official_annotations_subdir


def load_exdark_annotations(
    cfg: Config,
    logger: logging.Logger,
) -> tuple[
    dict[str, ImageRecord],
    dict[str, list[Annotation]],
    dict[int, str],
    str,
    str,
]:
    """Load ExDark boxes from the configured source.

    Args:
        cfg: Effective configuration.
        logger: Logger; the chosen source is always logged.

    Returns:
        ``(images, annotations, categories, source, detail)`` where ``source`` is
        ``"official"`` or ``"mirror"`` and ``detail`` names the path used.

    Raises:
        ConversionError: when the configured source is unknown, when it is
            ``official`` and the folder is missing, or when the files it finds
            cannot be read.
    """
    exdark = cfg.data.exdark
    raw_root = cfg.paths.exdark_raw
    images_dir = raw_root / exdark.images_subdir
    wanted = str(exdark.annotations_source).strip().lower()
    if wanted not in ANNOTATION_SOURCES:
        raise ConversionError(
            f"data.exdark.annotations_source is {exdark.annotations_source!r}; "
            f"expected one of {list(ANNOTATION_SOURCES)}"
        )

    official_dir = annotation_source_path(cfg)
    have_official = official_dir.is_dir()

    if wanted == "official" and not have_official:
        raise ConversionError(
            f"data.exdark.annotations_source is 'official' but {official_dir} is missing.\n"
            "Run scripts/download_data.py to fetch the authors' archive, or set "
            "data.exdark.annotations_source=mirror to use the mirror's COCO files."
        )

    if have_official and wanted in ("auto", "official"):
        records, annotations, categories = load_official_annotations(official_dir, images_dir, logger)
        logger.info("annotations: the authors' own release at %s", official_dir)
        return records, annotations, categories, "official", str(official_dir)

    if wanted == "auto":
        logger.warning(
            "the authors' annotations are not at %s, so the mirror's COCO files are used "
            "instead. The mirror is missing the 7 boxes of image 2015_00391; "
            "run scripts/download_data.py to fetch the official archive.",
            official_dir,
        )

    paths = [raw_root / name for name in exdark.annotation_files.values()]
    records, annotations, categories = load_coco_annotations(paths)
    logger.info("annotations: the mirror's COCO files %s", [str(path) for path in paths])
    return records, annotations, categories, "mirror", str(raw_root)


def load_classlist(path: Path, split_map: Mapping[int, str]) -> dict[str, str]:
    """Read ``imageclasslist.txt`` and return file name -> split name.

    The file has a header line and five whitespace-separated columns:
    image name, class, lighting type, indoor/outdoor, and the experiment split
    (1 = training, 2 = validation, 3 = testing).

    Args:
        path: The class list file.
        split_map: Mapping from the split column value to a split name.

    Raises:
        ConversionError: if the file is missing, malformed, has an unknown split
            value, or lists the same image twice.
    """
    if not path.is_file():
        raise ConversionError(
            f"split list not found: {path}\n"
            "Run scripts/download_data.py, which fetches it from the ExDark repository."
        )

    normalised_map = {int(key): str(value) for key, value in split_map.items()}
    result: dict[str, str] = {}
    problems: list[str] = []

    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        if line_number == 1 and not fields[-1].isdigit():
            continue  # header row
        if len(fields) != 5:
            problems.append(f"line {line_number}: expected 5 columns, got {len(fields)}")
            continue
        file_name, _class, _light, _inout, split_value = fields
        if not split_value.isdigit() or int(split_value) not in normalised_map:
            problems.append(f"line {line_number}: unknown split value {split_value!r}")
            continue
        if file_name in result:
            problems.append(f"line {line_number}: {file_name} listed twice")
            continue
        result[file_name] = normalised_map[int(split_value)]

    if problems:
        preview = "\n  ".join(problems[:10])
        raise ConversionError(f"{path} is malformed:\n  {preview}")
    if not result:
        raise ConversionError(f"{path} contains no image rows")
    return result


def load_lighting(path: Path) -> dict[str, str]:
    """Read the lighting column of ``imageclasslist.txt``.

    The authors label every image with one of ten lighting conditions. The
    converter only needs the split, but those labels are the dataset's own
    description of what makes an image hard, so they are read here and reported
    instead of being thrown away.

    Args:
        path: The class list file.

    Returns:
        File name -> lighting name.

    Raises:
        ConversionError: when a row carries a lighting value outside 1..10.
    """
    if not path.is_file():
        raise ConversionError(f"split list not found: {path}")
    result: dict[str, str] = {}
    problems: list[str] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        if line_number == 1 and not fields[-1].isdigit():
            continue
        if len(fields) != 5:
            continue
        file_name, _class, light = fields[0], fields[1], fields[2]
        if not light.isdigit() or not (1 <= int(light) <= len(LIGHTING_TYPES)):
            problems.append(f"line {line_number}: lighting value {light!r} is not in 1..{len(LIGHTING_TYPES)}")
            continue
        result[file_name] = LIGHTING_TYPES[int(light) - 1]
    if problems:
        raise ConversionError(f"{path} has an unexpected lighting column:\n  " + "\n  ".join(problems[:10]))
    return result


def normalise_box(
    x: float,
    y: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
    clip: bool = True,
) -> tuple[float, float, float, float] | None:
    """Convert an absolute COCO box to a normalised YOLO ``cx cy w h``.

    Args:
        x: Left edge in pixels.
        y: Top edge in pixels.
        width: Box width in pixels.
        height: Box height in pixels.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        clip: Clip the box to the image before normalising. Without clipping a
            box that sticks out produces coordinates outside ``[0, 1]``, which
            YOLO would silently accept and train on.

    Returns:
        ``(cx, cy, w, h)`` in ``[0, 1]``, or ``None`` when the box has no area
        left (for example a box entirely outside the image).
    """
    x1, y1, x2, y2 = x, y, x + width, y + height
    if clip:
        x1 = min(max(x1, 0.0), float(image_width))
        x2 = min(max(x2, 0.0), float(image_width))
        y1 = min(max(y1, 0.0), float(image_height))
        y2 = min(max(y2, 0.0), float(image_height))

    box_width = x2 - x1
    box_height = y2 - y1
    if box_width <= 0.0 or box_height <= 0.0:
        return None

    return (
        (x1 + x2) / 2.0 / image_width,
        (y1 + y2) / 2.0 / image_height,
        box_width / image_width,
        box_height / image_height,
    )


def label_lines(
    annotations: Iterable[Annotation],
    record: ImageRecord,
    name_to_id: Mapping[str, int],
    clip: bool = True,
) -> tuple[list[str], dict[str, int]]:
    """Turn the boxes of one image into YOLO label lines.

    Returns:
        ``(lines, stats)`` with ``stats`` counting ``boxes``, ``clipped`` (boxes
        that stuck out of the image), ``dropped`` (boxes with no area) and
        ``unknown_class``.

    Raises:
        ConversionError: if a category name is not one of the ExDark classes.
    """
    lines: list[str] = []
    stats = {"boxes": 0, "clipped": 0, "dropped": 0, "unknown_class": 0}

    for annotation in annotations:
        key = annotation.category.strip().lower()
        class_id = name_to_id.get(key)
        if class_id is None:
            stats["unknown_class"] += 1
            raise ConversionError(
                f"{annotation.file_name}: category {annotation.category!r} is not one of "
                f"the configured classes {sorted(name_to_id)}"
            )

        x, y, w, h = annotation.bbox
        if clip and (
            x < 0
            or y < 0
            or x + w > record.width + 1e-6
            or y + h > record.height + 1e-6
        ):
            stats["clipped"] += 1

        box = normalise_box(x, y, w, h, record.width, record.height, clip=clip)
        if box is None:
            stats["dropped"] += 1
            continue

        cx, cy, bw, bh = box
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        stats["boxes"] += 1

    return lines, stats


def _index_images(directory: Path) -> dict[str, Path]:
    """Map lower-cased file name -> path, so a case difference cannot hide an image."""
    index: dict[str, Path] = {}
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            index[path.name.lower()] = path
    return index


def _materialise(source: Path, destination: Path, mode: str) -> str:
    """Hard-link or copy an image, returning which happened."""
    if destination.exists():
        if destination.stat().st_size == source.stat().st_size:
            return "existing"
        raise ConversionError(
            f"{destination} already exists with a different size; delete the converted "
            "dataset and convert again"
        )
    if mode == "hardlink":
        try:
            os.link(source, destination)
            return "hardlink"
        except OSError:
            shutil.copy2(source, destination)
            return "copy"
    shutil.copy2(source, destination)
    return "copy"


def write_data_yaml(path: Path, root: Path, class_names: Sequence[str], splits: Sequence[str]) -> Path:
    """Write an Ultralytics ``data.yaml`` with absolute paths.

    Absolute paths are written because Ultralytics resolves relative dataset
    paths in ways that depend on the working directory, which is exactly the kind
    of silent difference that ruins a comparison.
    """
    document: dict[str, object] = {"path": str(root)}
    for split in splits:
        document[split] = f"images/{split}"
    document["nc"] = len(class_names)
    document["names"] = list(class_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# generated by src/data/exdark_to_yolo.py - do not edit by hand\n"
        + yaml.safe_dump(document, sort_keys=False),
        encoding="utf-8",
    )
    return path


def count_boxes_per_class(labels_dir: Path, n_classes: int) -> list[int]:
    """Count annotated boxes per class over every label file in a directory."""
    counts = [0] * n_classes
    if not labels_dir.is_dir():
        return counts
    for label_path in labels_dir.glob("*.txt"):
        for class_id, *_ in read_yolo_label(label_path):
            counts[class_id] += 1
    return counts


def conversion_report(root: Path) -> dict[str, Any]:
    """The report ``convert_exdark_to_yolo`` wrote beside a tree, or ``{}`` when it has none.

    The counts in it - boxes per class and split, clipped, dropped for having no area - are
    taken from the authors' annotations at conversion time, so they are the authoritative
    record of what the conversion did. A tree converted by an older converter, or a tree whose
    labels were edited afterwards, has no such report or a stale one; callers fall back to
    counting the tree itself and say which of the two they used.
    """
    path = Path(root) / "conversion_report.json"
    if not path.is_file():
        return {}
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return stored if isinstance(stored, dict) else {}


def label_anomalies(labels_dir: Path, allowed: Iterable[int], *, examples: int = 5) -> dict[str, Any]:
    """Count the annotations in a YOLO tree that a run will not use as written.

    Three shapes, all silent before this existed:

    * a class id the split does not score. ``build_ground_truth`` keeps only the classes
      the split scores, so such a line is dropped: the annotation vanishes from the ground
      truth and the only symptom is a lower instance count in a table nobody checks against
      the label files.
    * the same box written twice. Both copies stay, so the instance count is inflated and
      the second copy can never be matched, which quietly costs recall.
    * a coordinate that is not a number. ``float()`` accepts ``nan`` and ``inf``, and every
      comparison with a nan is false, so such a box passes the clip, the range check and the
      duplicate check and enters the ground truth as an object no detection can ever match.
      ``build_ground_truth`` leaves these out; the count here is what names the files.
    * a box with no extent, a width or height of zero or less. The converter drops those
      from the authors' annotations and counts them in ``dropped_boxes``; one that is in the
      tree now was written after conversion, and it can never be matched either.

    Neither is refused and neither is fixed here: a stray label should not stop a run, and
    deduping would change the ground truth in the other direction. The count is what makes
    the problem visible, so it is reported wherever the split is described.

    Args:
        labels_dir: Directory of ``.txt`` label files, one image per file.
        allowed: The class ids this tree's labels are written in and the split scores. The
            converted ExDark tree uses ExDark ids 0..11; the COCO-space tree uses the twelve
            COCO ids those map to, so a range check would be wrong for one of them.
        examples: How many offending ``file:line`` references to name.

    Returns:
        ``{"out_of_range": int, "duplicate": int, "non_finite": int, "degenerate": int,
        "files": [str, ...]}``,
        where ``files`` names the first few offenders as ``name:line`` (or ``name`` for a
        duplicate).
    """
    out_of_range = 0
    duplicate = 0
    non_finite = 0
    degenerate = 0
    files: list[str] = []
    out_of_range_files: list[str] = []
    duplicate_files: list[str] = []
    non_finite_files: list[str] = []
    degenerate_files: list[str] = []
    if not labels_dir.is_dir():
        return {
            "out_of_range": 0,
            "duplicate": 0,
            "non_finite": 0,
            "degenerate": 0,
            "files": files,
            "out_of_range_files": out_of_range_files,
            "duplicate_files": duplicate_files,
            "non_finite_files": non_finite_files,
            "degenerate_files": degenerate_files,
        }
    allowed_ids = {int(value) for value in allowed}
    for label_path in sorted(labels_dir.glob("*.txt")):
        seen: set[tuple[int, float, float, float, float]] = set()
        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            parts = line.split()
            if not parts:
                continue
            try:
                class_id = int(parts[0])
                box = tuple(float(value) for value in parts[1:5])
            except (IndexError, ValueError):
                # A malformed line is a different defect with its own readers; this function
                # counts only the shapes that stay silent once the line parses.
                continue
            if not all(math.isfinite(value) for value in (class_id, *box)):
                non_finite += 1
                if len(non_finite_files) < examples:
                    non_finite_files.append(f"{label_path.name}:{line_number}")
                if len(files) < examples:
                    files.append(f"{label_path.name}:{line_number}")
                continue
            if class_id not in allowed_ids:
                out_of_range += 1
                if len(out_of_range_files) < examples:
                    out_of_range_files.append(f"{label_path.name}:{line_number}")
                if len(files) < examples:
                    files.append(f"{label_path.name}:{line_number}")
                continue
            if box[2] <= 0 or box[3] <= 0:
                degenerate += 1
                if len(degenerate_files) < examples:
                    degenerate_files.append(f"{label_path.name}:{line_number}")
                if len(files) < examples:
                    files.append(f"{label_path.name}:{line_number}")
                continue
            key = (class_id, *box)
            if key in seen:
                duplicate += 1
                if len(duplicate_files) < examples:
                    duplicate_files.append(f"{label_path.name}:{line_number}")
                if len(files) < examples:
                    files.append(f"{label_path.name}:{line_number}")
            seen.add(key)
    return {
        "out_of_range": out_of_range,
        "duplicate": duplicate,
        "non_finite": non_finite,
        "degenerate": degenerate,
        "files": files,
        "out_of_range_files": out_of_range_files,
        "duplicate_files": duplicate_files,
        "non_finite_files": non_finite_files,
        "degenerate_files": degenerate_files,
    }


def convert_exdark_to_yolo(
    cfg: Config,
    logger: logging.Logger,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Convert ExDark into a YOLO dataset split according to the official list.

    Args:
        cfg: Effective configuration.
        logger: Logger.
        force: Rebuild even when a complete dataset is already present.

    Returns:
        The conversion report, also written to
        ``<dataset>/conversion_report.json``.

    Raises:
        ConversionError: when an image is missing, two images share a stem, or a
            category is not a configured ExDark class.
    """
    raw_root = cfg.paths.exdark_raw
    out_root = cfg.paths.exdark_yolo
    exdark = cfg.data.exdark
    class_names = cfg.data.classes
    name_to_id = {name: index for index, name in enumerate(class_names)}

    report_path = out_root / "conversion_report.json"
    if report_path.is_file() and not force:
        logger.info("YOLO dataset already converted at %s; skipping (use --force to rebuild)", out_root)
        return json.loads(report_path.read_text(encoding="utf-8"))

    images_dir = raw_root / exdark.images_subdir
    if not images_dir.is_dir():
        raise ConversionError(
            f"ExDark images not found at {images_dir}\nRun scripts/download_data.py first."
        )

    records, annotations, categories, annotation_source, annotation_source_detail = (
        load_exdark_annotations(cfg, logger)
    )
    classlist, excluded = split_membership(
        raw_root / exdark.classlist_filename,
        cfg.data.split_map,
        cfg.project_root,
        exdark.exclusions_file,
    )
    if excluded:
        logger.info(
            "excluded %d frame(s) from their split: they duplicate a frame in another split "
            "(configs/exdark_excluded_images.json, DEFECTS.md D56)",
            len(excluded),
        )
    lighting = load_lighting(raw_root / exdark.classlist_filename)

    unknown_categories = sorted(
        {name for name in categories.values() if name.strip().lower() not in name_to_id}
    )
    if unknown_categories:
        raise ConversionError(
            f"the annotation files use categories that are not configured ExDark classes: "
            f"{unknown_categories}. Update data.classes in configs/stage1.yaml."
        )

    image_index = _index_images(images_dir)
    missing = sorted(name for name in classlist if name.lower() not in image_index)
    if missing:
        raise ConversionError(
            f"{len(missing)} image(s) from the split list are missing on disk, for example "
            f"{missing[:5]}. Expected them under {images_dir}."
        )

    # The frames the exclusion list took out of a split are in the official list, so they
    # are not "unlisted": counting them here reported the ten deliberate exclusions as ten
    # annotation files with no split, right after the line that said they were excluded.
    dropped = {exclusion.image for exclusion in excluded}
    unlisted = sorted(name for name in records if name not in classlist and name not in dropped)
    if unlisted:
        logger.warning(
            "%d annotated image(s) are not in the official split list and are ignored, "
            "for example %s",
            len(unlisted),
            unlisted[:5],
        )

    for split in SPLITS:
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    stems: dict[str, str] = {}
    stats_total = {"boxes": 0, "clipped": 0, "dropped": 0}
    per_split_images = {split: 0 for split in SPLITS}
    per_split_boxes = {split: 0 for split in SPLITS}
    per_class_boxes = {split: [0] * len(class_names) for split in SPLITS}
    without_boxes: list[str] = []
    image_modes: dict[str, int] = {}
    size_corrected = 0
    lighting_per_split: dict[str, dict[str, int]] = {split: {} for split in SPLITS}

    for file_name, split in tqdm(sorted(classlist.items()), desc="convert ExDark", unit="img"):
        record = records.get(file_name)
        if record is None:
            raise ConversionError(
                f"{file_name} is in the split list but has no entry in the annotation files"
            )
        stem = Path(file_name).stem
        if stem in stems:
            raise ConversionError(
                f"{file_name} and {stems[stem]} share the stem {stem!r}, so they would write "
                "the same label file. Rename one image or drop it from the split."
            )
        stems[stem] = file_name

        source = image_index[file_name.lower()]
        with Image.open(source) as probe:
            real_width, real_height = probe.size
        if not record.size_known:
            # The authors' files carry boxes but no image size, so the pixels are
            # the only source for it. No warning: nothing disagrees.
            record = dataclasses.replace(record, width=real_width, height=real_height, size_known=True)
        elif (real_width, real_height) != (record.width, record.height):
            # The json header can disagree with the file (one ExDark image carries
            # an EXIF rotation and a swapped width/height). The pixels are the truth
            # for both the detector and the annotations, so normalise by them.
            size_corrected += 1
            logger.warning(
                "%s: annotations declare %dx%d but the file is %dx%d; using the file",
                file_name,
                record.width,
                record.height,
                real_width,
                real_height,
            )
            record = dataclasses.replace(
                record, width=real_width, height=real_height, size_known=True
            )

        lines, stats = label_lines(annotations.get(file_name, []), record, name_to_id, cfg.conversion.clip_boxes)
        for key in stats_total:
            stats_total[key] += stats[key]

        label_path = out_root / "labels" / split / f"{stem}.txt"
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        mode = _materialise(source, out_root / "images" / split / file_name, cfg.conversion.image_mode)
        image_modes[mode] = image_modes.get(mode, 0) + 1

        per_split_images[split] += 1
        condition = lighting.get(file_name)
        if condition is not None:
            lighting_per_split[split][condition] = lighting_per_split[split].get(condition, 0) + 1
        per_split_boxes[split] += stats["boxes"]
        if not lines:
            without_boxes.append(file_name)
        for line in lines:
            per_class_boxes[split][int(line.split()[0])] += 1

    # A frame that left its split since the last conversion is still on disk: prune it here, so
    # that running this again is a complete answer to a tree older than the exclusion list.
    for split in SPLITS:
        _prune_stale_frames(
            out_root / "images" / split,
            out_root / "labels" / split,
            {Path(name).stem for name, name_split in classlist.items() if name_split == split},
            logger,
        )

    data_yaml = write_data_yaml(out_root / "data.yaml", out_root, class_names, SPLITS)
    write_json(out_root / "class_map.json", {str(index): name for index, name in enumerate(class_names)})

    report = {
        "source": str(raw_root),
        "annotation_source": annotation_source,
        "annotation_source_detail": annotation_source_detail,
        "destination": str(out_root),
        "data_yaml": str(data_yaml),
        "classes": list(class_names),
        "images_per_split": per_split_images,
        "boxes_per_split": per_split_boxes,
        "boxes_per_class": {split: dict(zip(class_names, counts)) for split, counts in per_class_boxes.items()},
        "boxes_total": stats_total["boxes"],
        "clipped_boxes": stats_total["clipped"],
        "size_corrected_images": size_corrected,
        "lighting_per_split": lighting_per_split,
        "dropped_boxes": stats_total["dropped"],
        "images_without_boxes": without_boxes,
        "image_modes": image_modes,
        "images_ignored_not_in_split_list": unlisted,
    }
    write_json(report_path, report)

    logger.info(
        "converted %d images / %d boxes into %s",
        sum(per_split_images.values()),
        stats_total["boxes"],
        out_root,
    )
    for split in SPLITS:
        logger.info(
            "  %-5s %5d images %6d boxes", split, per_split_images[split], per_split_boxes[split]
        )
    if stats_total["clipped"]:
        logger.warning("%d box(es) stuck out of the image and were clipped", stats_total["clipped"])
    if stats_total["dropped"]:
        logger.warning("%d box(es) had no area after clipping and were dropped", stats_total["dropped"])
    if without_boxes:
        logger.warning(
            "%d image(s) have no annotated box and are kept as background images: %s",
            len(without_boxes),
            without_boxes[:5],
        )
    return report


def _prune_stale_frames(
    images_dir: Path, labels_dir: Path, stems: set[str], logger: logging.Logger
) -> list[str]:
    """Remove frames and labels the membership no longer holds.

    A conversion rebuilds a derived tree, and a frame that has left its split since the last
    one - the case the exclusions create - is still on disk afterwards: its image is skipped
    as already present and its label is simply not rewritten, so the tree keeps describing a
    membership that no longer exists and every reader of it scores a frame that was
    deliberately dropped. Pruning is what makes "convert again" a complete answer to a stale
    tree, and the count is logged rather than done in silence.
    """
    removed: list[str] = []
    for directory, suffixes in ((images_dir, IMAGE_EXTENSIONS), (labels_dir, (".txt",))):
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in suffixes and path.stem not in stems:
                path.unlink()
                removed.append(path.name)
    if removed:
        logger.info(
            "removed %d file(s) that are no longer members of their split: %s",
            len(removed),
            removed[:5],
        )
    return removed


def build_coco_space_dataset(
    cfg: Config,
    logger: logging.Logger,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Build the same ExDark images with labels remapped into COCO-80 space.

    A COCO-pretrained detector predicts COCO class indices, so scoring it on
    ExDark means writing the ground truth with COCO indices. Predictions of the
    other COCO classes then have no ground truth and are ignored, exactly as the
    protocol requires, instead of being counted as false positives.

    Returns:
        A report with the ground-truth instance count per class and split.

    Raises:
        ConversionError: when the 12-class dataset has not been built yet.
    """
    yolo_root = cfg.paths.exdark_yolo
    out_root = cfg.paths.exdark_coco
    report_path = out_root / "coco_space_report.json"

    if report_path.is_file() and not force:
        logger.info("COCO-space dataset already present at %s; skipping", out_root)
        return json.loads(report_path.read_text(encoding="utf-8"))

    if not (yolo_root / "data.yaml").is_file():
        raise ConversionError(
            f"the 12-class YOLO dataset is missing at {yolo_root}\n"
            "Run scripts/convert_labels.py first."
        )

    class_names = cfg.data.classes
    coco_ids = [EXDARK_TO_COCO_ID[name] for name in class_names]

    per_split_instances: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        source_labels = yolo_root / "labels" / split
        if not source_labels.is_dir():
            raise ConversionError(f"split {split!r} missing under {source_labels}")
        target_labels = out_root / "labels" / split
        target_images = out_root / "images" / split
        target_labels.mkdir(parents=True, exist_ok=True)
        target_images.mkdir(parents=True, exist_ok=True)

        counts = {name: 0 for name in class_names}
        for label_path in tqdm(sorted(source_labels.glob("*.txt")), desc=f"remap {split}", unit="file"):
            remapped: list[str] = []
            for class_id, cx, cy, w, h in read_yolo_label(label_path):
                if class_id >= len(class_names):
                    raise ConversionError(
                        f"{label_path}: class id {class_id} is outside the {len(class_names)} "
                        "configured classes"
                    )
                counts[class_names[class_id]] += 1
                remapped.append(f"{coco_ids[class_id]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            (target_labels / label_path.name).write_text(
                "\n".join(remapped) + ("\n" if remapped else ""), encoding="utf-8"
            )
        per_split_instances[split] = counts

        for image_path in sorted((yolo_root / "images" / split).iterdir()):
            if image_path.is_file():
                _materialise(image_path, target_images / image_path.name, cfg.conversion.image_mode)
        _prune_stale_frames(
            target_images, target_labels, {path.stem for path in source_labels.glob("*.txt")}, logger
        )

    data_yaml = write_data_yaml(out_root / "data.yaml", out_root, COCO80_NAMES, SPLITS)
    report = {
        "source": str(yolo_root),
        "destination": str(out_root),
        "data_yaml": str(data_yaml),
        "label_space": "COCO-80",
        "exdark_to_coco_id": dict(zip(class_names, coco_ids)),
        "instances_per_split": per_split_instances,
        "total_instances": {split: sum(counts.values()) for split, counts in per_split_instances.items()},
    }
    write_json(report_path, report)
    logger.info(
        "COCO-space dataset ready at %s (%s instances)",
        out_root,
        report["total_instances"],
    )
    return report


def write_visual_samples(
    cfg: Config,
    logger: logging.Logger,
    out_dir: Path,
    *,
    count: int | None = None,
    seed: int | None = None,
) -> list[Path]:
    """Draw the converted labels on a few images so label quality is checkable by eye.

    Args:
        cfg: Effective configuration.
        logger: Logger.
        out_dir: Directory for the annotated PNGs.
        count: How many images; defaults to ``conversion.sample_count``.
        seed: Sampling seed; defaults to ``conversion.sample_seed``.

    Returns:
        The written image paths (empty when the dataset is missing).
    """
    yolo_root = cfg.paths.exdark_yolo
    images_dir = yolo_root / "images" / "test"
    labels_dir = yolo_root / "labels" / "test"
    if not images_dir.is_dir():
        logger.warning("no converted test split at %s; skipping visual samples", images_dir)
        return []

    wanted = cfg.conversion.sample_count if count is None else count
    rng = np.random.default_rng(cfg.conversion.sample_seed if seed is None else seed)
    candidates = sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if not candidates:
        logger.warning("no images in %s; skipping visual samples", images_dir)
        return []

    chosen = rng.choice(len(candidates), size=min(wanted, len(candidates)), replace=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for index in sorted(int(value) for value in chosen):
        image_path = candidates[index]
        with Image.open(image_path) as image:
            boxes = read_yolo_label(labels_dir / f"{image_path.stem}.txt")
            pixel_boxes = yolo_to_pixels(boxes, image.width, image.height)
            annotated = draw_yolo_boxes(image, pixel_boxes, cfg.data.classes)
        target = out_dir / f"{image_path.stem}_boxes.png"
        annotated.save(target)
        written.append(target)

    logger.info("wrote %d annotated sample image(s) to %s", len(written), out_dir)
    return written
