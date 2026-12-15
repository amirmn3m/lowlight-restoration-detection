"""Integrity checks for the downloaded data and the converted labels.

Verification answers one question: is what is on disk the dataset the thesis
claims to use? It compares counts against the official ExDark totals, checks
that every image has its pair, and checks that the converted labels still carry
every box. A failure stops the pipeline; a warning is something to know about
but not a reason to stop.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

from src.config import Config
from src.imaging import ImageDecodeError, image_size, open_image
from src.paths import resolve_recorded_path
from src.constants import (
    IMAGE_EXTENSIONS,
    IGNORED_FILENAMES,
    MIRROR_SHORT_BOXES,
    MIRROR_SHORT_IMAGE,
    MIRROR_TOTAL_BOXES,
    OFFICIAL_CLASS_IMAGE_COUNTS,
    OFFICIAL_SPLIT_IMAGES,
    OFFICIAL_TOTAL_BOXES,
    OFFICIAL_TOTAL_IMAGES,
)
from src.data.duplicates import DUPLICATE_THRESHOLD, scan_duplicates
from src.data.exdark_official import compare_sources, load_official_annotations
from src.data.exclusions import ExclusionError, count_splits, split_membership
from src.data.exdark_to_yolo import (
    SPLITS,
    ConversionError,
    annotation_source_path,
    label_anomalies,
    load_coco_annotations,
    load_exdark_annotations,
    normalise_box,
)
from src.visualize import read_yolo_label

__all__ = [
    "Check",
    "VerificationError",
    "raise_for_errors",
    "summarize",
    "verify_all",
    "verify_converted",
    "verify_duplicates",
    "verify_exdark",
    "verify_labels_against_official",
    "verify_lol",
]


@dataclass(frozen=True)
class Check:
    """One verification result."""

    name: str
    ok: bool
    detail: str
    severity: str = "error"

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "severity": self.severity, "detail": self.detail}


class VerificationError(RuntimeError):
    """Raised when verification finds a problem that makes the data unusable."""


def _check(name: str, ok: bool, detail: str, severity: str = "error") -> Check:
    return Check(name=name, ok=bool(ok), detail=detail, severity=severity)


def _addresses(recorded: Path, root: Path) -> bool:
    """Whether a recorded path names ``root`` after both are resolved.

    Resolved on both sides, so a Windows path written with one case and read back with
    another, a trailing separator, or a short 8.3 name compares equal to the tree it
    names.
    """
    try:
        return recorded.resolve() == root.resolve()
    except OSError:
        return False


def _image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return [
        path
        for path in sorted(directory.iterdir())
        if path.is_file()
        and path.name not in IGNORED_FILENAMES
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def _image_size(path: Path) -> tuple[int, int] | None:
    """Width and height from the image file itself, or None when it cannot be read.

    The authors' annotation files carry boxes but no image size, so any check that
    needs the dimensions has to take them from the pixels. Reading the header only,
    never the pixels, keeps this cheap enough to run over the whole dataset.
    """
    try:
        return image_size(path)
    except ImageDecodeError:
        return None


def verify_lol(cfg: Config, logger: logging.Logger) -> list[Check]:
    """Check that LOL holds one dark frame per bright frame in each split."""
    root = cfg.paths.lol_root
    checks: list[Check] = [
        _check("lol.root", root.is_dir(), f"{root} {'found' if root.is_dir() else 'missing'}")
    ]
    if not root.is_dir():
        return checks

    for split, expected in cfg.data.lol.expected_pairs.items():
        low_dir = root / split / "low"
        high_dir = root / split / "high"
        low = {path.stem: path for path in _image_files(low_dir)}
        high = {path.stem: path for path in _image_files(high_dir)}

        checks.append(
            _check(
                f"lol.{split}.low_count",
                len(low) == expected,
                f"{len(low)} dark frames (expected {expected})",
            )
        )
        checks.append(
            _check(
                f"lol.{split}.high_count",
                len(high) == expected,
                f"{len(high)} bright frames (expected {expected})",
            )
        )

        only_low = sorted(set(low) - set(high))
        only_high = sorted(set(high) - set(low))
        checks.append(
            _check(
                f"lol.{split}.pairs",
                not only_low and not only_high,
                f"{len(set(low) & set(high))} matched by filename"
                + (f"; dark only: {only_low[:5]}" if only_low else "")
                + (f"; bright only: {only_high[:5]}" if only_high else ""),
            )
        )

        mismatched: list[str] = []
        unreadable: list[str] = []
        opened = 0
        for stem in sorted(set(low) & set(high))[:25]:
            opened += 1
            try:
                with open_image(low[stem]) as low_image, open_image(high[stem]) as high_image:
                    if low_image.size != high_image.size:
                        mismatched.append(f"{stem}: {low_image.size} vs {high_image.size}")
            except (OSError, ImageDecodeError) as exc:
                # The message already names the file and says whether it is truncated;
                # the stem is kept in front so the pair is identifiable at a glance.
                unreadable.append(f"{stem}: {exc}")
        detail = (
            f"{opened} pairs opened; {len(mismatched)} size mismatch(es), "
            f"{len(unreadable)} unreadable"
        )
        # The paths, not only the counts: a check that says "1 unreadable" sends the
        # reader looking through 485 pairs, and the message already names the file and
        # says whether it is truncated.
        if mismatched or unreadable:
            detail += "; " + "; ".join((mismatched + unreadable)[:3])
        checks.append(
            _check(
                f"lol.{split}.readable",
                not mismatched and not unreadable,
                detail,
            )
        )

    return checks


def verify_exdark(cfg: Config, logger: logging.Logger, check_official_totals: bool = True) -> list[Check]:
    """Check the ExDark download against the official totals and split.

    Args:
        cfg: Effective configuration.
        logger: Logger.
        check_official_totals: Compare counts with the published ExDark numbers.
            Turn this off only for a deliberately partial copy (for example a
            smoke-test subset); the run metadata records the choice.
    """
    exdark = cfg.data.exdark
    raw_root = cfg.paths.exdark_raw
    images_dir = raw_root / exdark.images_subdir
    checks: list[Check] = []

    images = _image_files(images_dir)
    checks.append(
        _check(
            "exdark.images_dir",
            images_dir.is_dir(),
            f"{images_dir} {'found' if images_dir.is_dir() else 'missing'}",
        )
    )
    if not images:
        return checks

    extensions: dict[str, int] = {}
    for path in images:
        extensions[path.suffix.lower()] = extensions.get(path.suffix.lower(), 0) + 1
    checks.append(
        _check("exdark.image_extensions", True, f"{extensions}", severity="info")
    )

    if check_official_totals:
        checks.append(
            _check(
                "exdark.image_count",
                len(images) == OFFICIAL_TOTAL_IMAGES,
                f"{len(images)} images (official {OFFICIAL_TOTAL_IMAGES})",
            )
        )
    else:
        checks.append(
            _check(
                "exdark.image_count",
                True,
                f"{len(images)} images; official-total check disabled for this run",
                severity="warning",
            )
        )

    try:
        records, annotations, categories, source, source_detail = load_exdark_annotations(cfg, logger)
    except ConversionError as exc:
        checks.append(_check("exdark.annotations", False, str(exc)))
        return checks

    checks.append(
        _check(
            "exdark.annotation_source",
            source == "official",
            f"{source}: {source_detail}"
            + ("" if source == "official" else " (the authors' own release is preferred)")
            ,
            severity="info" if source == "official" else "warning",
        )
    )

    total_boxes = sum(len(boxes) for boxes in annotations.values())
    checks.append(
        _check(
            "exdark.annotation_files",
            True,
            f"{len(records)} images, {total_boxes} boxes, {len(categories)} categories "
            f"from the {source} source",
            severity="info",
        )
    )
    expected_boxes = OFFICIAL_TOTAL_BOXES if source == "official" else MIRROR_TOTAL_BOXES
    if check_official_totals:
        checks.append(
            _check(
                "exdark.box_count",
                total_boxes == expected_boxes,
                f"{total_boxes} boxes (expected {expected_boxes} from the {source} source)",
            )
        )
    if source == "mirror":
        checks.append(
            _check(
                "exdark.mirror_shortfall",
                total_boxes == OFFICIAL_TOTAL_BOXES,
                f"the mirror carries {MIRROR_TOTAL_BOXES} boxes against the authors' "
                f"{OFFICIAL_TOTAL_BOXES}; {MIRROR_SHORT_BOXES} boxes are missing on image "
                f"{MIRROR_SHORT_IMAGE}, so this run's labels are short by those boxes",
                severity="warning",
            )
        )

    unknown = sorted(
        {name for name in categories.values() if name.strip().lower() not in cfg.data.coco_class_map}
    )
    checks.append(
        _check(
            "exdark.categories",
            not unknown,
            "all categories map to an ExDark class"
            if not unknown
            else f"categories not in the class map: {unknown}",
        )
    )

    # The authors' files carry boxes but no image size, so for that source the
    # dimensions have to come from the pixels. Comparing against the record's own
    # width and height there means comparing against 0, which reported every box in
    # the dataset as out of bounds: a warning that fires on all 23,710 boxes is
    # worse than no warning, because it reads as a data defect.
    by_name = {path.name.lower(): path for path in images}
    zero_area = 0
    out_of_bounds = 0
    unchecked = 0
    for file_name, boxes in annotations.items():
        record = records[file_name]
        width, height = float(record.width), float(record.height)
        if not record.size_known:
            path = by_name.get(file_name.lower())
            size = _image_size(path) if path is not None else None
            if size is None:
                unchecked += len(boxes)
                continue
            width, height = float(size[0]), float(size[1])
        for box in boxes:
            x, y, w, h = box.bbox
            if w <= 0 or h <= 0:
                zero_area += 1
            elif x < 0 or y < 0 or x + w > width + 1e-6 or y + h > height + 1e-6:
                out_of_bounds += 1
    checks.append(_check("exdark.box_area", zero_area == 0, f"{zero_area} box(es) with no area"))
    bounds_detail = f"{out_of_bounds} box(es) extend past the image edge; the converter clips them"
    if unchecked:
        bounds_detail += f" ({unchecked} box(es) not checked: their image could not be read)"
    checks.append(
        _check(
            "exdark.box_bounds",
            out_of_bounds == 0,
            bounds_detail,
            severity="warning",
        )
    )

    # The json declares a width and height per image. If either disagrees with the
    # file on disk, every box in that image is misplaced, silently.
    size_mismatches: list[str] = []
    missing_images: list[str] = []
    undeclared = 0
    for file_name, record in records.items():
        if not record.size_known:
            # The authors' files carry boxes but no image size, so there is
            # nothing to compare and the converter reads the size from the file.
            undeclared += 1
            continue
        path = by_name.get(file_name.lower())
        if path is None:
            missing_images.append(file_name)
            continue
        try:
            width, height = image_size(path)
        except ImageDecodeError as exc:  # reported, never fatal here
            size_mismatches.append(f"{file_name}: {exc}")
            continue
        if (width, height) != (record.width, record.height):
            size_mismatches.append(
                f"{file_name}: json says {record.width}x{record.height}, file is {width}x{height}"
            )
    checks.append(
        _check(
            "exdark.image_sizes",
            True,
            f"{len(records) - undeclared} annotated image(s) checked against their files; "
            f"{len(size_mismatches)} disagree"
            + (f"; {undeclared} carry no declared size" if undeclared else ""),
            severity="warning" if size_mismatches else "info",
        )
    )
    if size_mismatches:
        checks.append(
            _check(
                "exdark.image_sizes_detail",
                True,
                "the converter normalises these by the file size, not the header: "
                + "; ".join(size_mismatches[:5]),
                severity="warning",
            )
        )
    if missing_images:
        checks.append(
            _check(
                "exdark.annotated_images_missing",
                False,
                f"{len(missing_images)} annotated image(s) are not on disk: {missing_images[:5]}",
            )
        )

    without_boxes = sorted(name for name in records if not annotations.get(name))
    checks.append(
        _check(
            "exdark.images_without_boxes",
            True,
            f"{len(without_boxes)} image(s) carry no box in the annotation files: {without_boxes[:5]}",
            severity="warning" if without_boxes else "info",
        )
    )

    try:
        classlist, excluded = split_membership(
            raw_root / exdark.classlist_filename,
            cfg.data.split_map,
            cfg.project_root,
            exdark.exclusions_file,
        )
    except (ConversionError, ExclusionError) as exc:
        checks.append(_check("exdark.classlist", False, str(exc)))
        return checks
    if excluded:
        # The split sizes and the per-class counts below count the membership a training
        # run sees, so the frames taken out of a split are subtracted before they are
        # compared with the published numbers.
        checks.append(
            _check(
                "exdark.excluded_duplicates",
                True,
                f"{len(excluded)} frame(s) left their split as duplicates of a frame in "
                "another split (configs/exdark_excluded_images.json)",
                severity="info",
            )
        )

    # Counted by the function the baseline check also reads, so the two cannot disagree
    # about how many frames a run on this split measures.
    per_split = count_splits(classlist)
    per_class_images: dict[str, int] = {name: 0 for name in cfg.data.classes}
    class_of: dict[str, str] = {}
    for line in (raw_root / exdark.classlist_filename).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 5 or not fields[4].isdigit():
            continue
        class_of[fields[0]] = cfg.data.classes[int(fields[1]) - 1] if fields[1].isdigit() else ""
    for file_name in classlist:
        name = class_of.get(file_name)
        if name in per_class_images:
            per_class_images[name] += 1

    # The published totals are the classlist's own counts. The membership a run sees is
    # those totals minus the frames the exclusion list takes out of a split, so that is
    # what the checks below compare against.
    expected_split = dict(OFFICIAL_SPLIT_IMAGES)
    expected_classes = dict(OFFICIAL_CLASS_IMAGE_COUNTS)
    for exclusion in excluded:
        expected_split[exclusion.split] -= 1
        name = class_of.get(exclusion.image)
        if name in expected_classes:
            expected_classes[name] -= 1

    if check_official_totals:
        checks.append(
            _check(
                "exdark.split_sizes",
                per_split == expected_split,
                f"{per_split} (official {dict(OFFICIAL_SPLIT_IMAGES)}, minus "
                f"{len(excluded)} duplicate(s): {expected_split})",
            )
        )
        mismatched_classes = {
            name: (per_class_images[name], count)
            for name, count in expected_classes.items()
            if per_class_images.get(name) != count
        }
        checks.append(
            _check(
                "exdark.class_sizes",
                not mismatched_classes,
                "per-class image counts match the official numbers"
                if not mismatched_classes
                else f"per-class mismatches (found, official): {mismatched_classes}",
            )
        )

    on_disk = {path.name.lower() for path in images}
    missing_images = sorted(name for name in classlist if name.lower() not in on_disk)
    checks.append(
        _check(
            "exdark.classlist_images_present",
            not missing_images,
            f"{len(missing_images)} listed image(s) missing on disk: {missing_images[:5]}",
        )
    )
    # Frames the exclusion list took out of a split are still in the official list, so they
    # are not unlisted. Counting them here turned the ten deliberate exclusions into a
    # warning that read as ten annotation files with no split.
    dropped = {exclusion.image for exclusion in excluded}
    unlisted = sorted(name for name in records if name not in classlist and name not in dropped)
    checks.append(
        _check(
            "exdark.annotations_in_split_list",
            not unlisted,
            f"{len(unlisted)} annotated image(s) are not in the split list: {unlisted[:5]}",
            severity="warning" if unlisted else "info",
        )
    )

    boxes_per_class: dict[str, int] = {name: 0 for name in cfg.data.classes}
    for boxes in annotations.values():
        for box in boxes:
            key = box.category.strip().lower()
            if key in boxes_per_class:
                boxes_per_class[key] += 1
    logger.info("ExDark boxes per class: %s", boxes_per_class)

    official_dir = annotation_source_path(cfg)
    if official_dir.is_dir():
        try:
            official = load_official_annotations(official_dir, images_dir)
            mirror = load_coco_annotations([raw_root / name for name in exdark.annotation_files.values()])
        except ConversionError as exc:
            checks.append(
                _check(
                    "exdark.sources_agree",
                    True,
                    f"could not compare the two sources: {exc}",
                    severity="warning",
                )
            )
        else:
            comparison = compare_sources(official, mirror)
            checks.append(
                _check(
                    "exdark.sources_agree",
                    comparison.agrees,
                    comparison.summary(),
                    severity="info" if comparison.agrees else "warning",
                )
            )

    return checks


def verify_labels_against_official(cfg: Config, logger: logging.Logger) -> list[Check]:
    """Check every converted label against the authors' own annotation file.

    This is the check that makes the label conversion auditable rather than
    merely plausible: it re-derives every box from the authors' file, normalises
    it exactly the way the converter does, and compares the result with the line
    that was written. A box that the conversion lost, moved or relabelled shows
    up here, and so does an image whose label file holds a different number of
    boxes than the authors annotated.

    Returns:
        One check when the authors' annotations are available, otherwise one
        warning saying the comparison could not be made.
    """
    official_dir = annotation_source_path(cfg)
    if not official_dir.is_dir():
        return [
            _check(
                "yolo.official_boxes",
                True,
                f"the authors' annotations are not at {official_dir}, so the converted labels "
                "were not compared with them",
                severity="warning",
            )
        ]

    images_dir = cfg.paths.exdark_raw / cfg.data.exdark.images_subdir
    try:
        records, annotations, _ = load_official_annotations(official_dir, images_dir)
    except ConversionError as exc:
        return [_check("yolo.official_boxes", False, f"could not read the authors' annotations: {exc}")]

    by_stem = {Path(name).stem.lower(): name for name in records}
    name_to_id = {name: index for index, name in enumerate(cfg.data.classes)}
    root = cfg.paths.exdark_yolo

    compared = 0
    wrong: list[str] = []
    count_differences: list[str] = []
    unlabelled: list[str] = []

    for split in SPLITS:
        labels_dir = root / "labels" / split
        images_split = root / "images" / split
        if not labels_dir.is_dir():
            continue
        for label_path in sorted(labels_dir.glob("*.txt")):
            official_name = by_stem.get(label_path.stem.lower())
            if official_name is None:
                unlabelled.append(label_path.name)
                continue
            image_path = images_split / official_name
            if not image_path.is_file():
                unlabelled.append(f"{label_path.name} (no image {official_name})")
                continue
            try:
                width, height = image_size(image_path)
            except ImageDecodeError as exc:
                unlabelled.append(f"{label_path.name} ({exc})")
                continue

            expected: list[tuple[int, tuple[float, float, float, float]]] = []
            for annotation in annotations[official_name]:
                class_id = name_to_id.get(annotation.category.strip().lower())
                if class_id is None:
                    wrong.append(f"{label_path.name}: class {annotation.category!r} is not configured")
                    continue
                box = normalise_box(*annotation.bbox, width, height, clip=cfg.conversion.clip_boxes)
                if box is None:
                    continue  # the converter drops a box with no area, and counts it
                expected.append((class_id, box))

            try:
                actual = read_yolo_label(label_path)
            except ValueError as exc:
                wrong.append(f"{label_path.name}: {exc}")
                continue

            if len(actual) != len(expected):
                count_differences.append(
                    f"{label_path.name}: {len(actual)} label(s) for {len(expected)} official box(es)"
                )
                continue

            for (class_id, box), (written_class, cx, cy, bw, bh) in zip(expected, actual):
                compared += 1
                deviation = max(
                    abs(cx - box[0]), abs(cy - box[1]), abs(bw - box[2]), abs(bh - box[3])
                )
                if written_class != class_id or deviation > 2e-6:
                    wrong.append(
                        f"{label_path.name}: class {written_class} at ({cx:.6f}, {cy:.6f}, "
                        f"{bw:.6f}, {bh:.6f}) against class {class_id} at "
                        f"({box[0]:.6f}, {box[1]:.6f}, {box[2]:.6f}, {box[3]:.6f})"
                    )

    checks = [
        _check(
            "yolo.official_boxes",
            not wrong and not count_differences and not unlabelled,
            f"{compared} box(es) re-derived from the authors' files and compared with the "
            f"written labels; {len(wrong)} differ, {len(count_differences)} image(s) with a "
            f"different box count, {len(unlabelled)} image(s) with no official counterpart"
            + (f": {wrong[:3]}" if wrong else "")
            + (f": {count_differences[:3]}" if count_differences else "")
            + (f": {unlabelled[:3]}" if unlabelled else ""),
        )
    ]
    logger.info("compared %d label(s) against the authors' annotation files", compared)
    return checks


def verify_converted(cfg: Config, logger: logging.Logger) -> list[Check]:
    """Check the converted YOLO dataset against the source annotations."""
    root = cfg.paths.exdark_yolo
    checks: list[Check] = []
    if not root.is_dir():
        # The README verifies the download before converting it, so a missing
        # converted tree is the expected state at that point, not a failure.
        return [
            _check(
                "yolo.converted",
                True,
                f"{root} does not exist yet; run scripts/convert_labels.py, then verify again",
                severity="warning",
            )
        ]
    data_yaml = root / "data.yaml"
    checks.append(_check("yolo.data_yaml", data_yaml.is_file(), f"{data_yaml}"))

    if data_yaml.is_file():
        document = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        names = document.get("names")
        checks.append(
            _check(
                "yolo.names",
                list(names or []) == list(cfg.data.classes),
                f"{len(names or [])} names in data.yaml",
            )
        )
        checks.append(
            _check(
                "yolo.nc",
                int(document.get("nc", -1)) == len(cfg.data.classes),
                f"nc={document.get('nc')} (expected {len(cfg.data.classes)})",
            )
        )
        # data.yaml addresses the dataset by absolute path, which is right for the machine
        # that converted it and stale on any other. A tree converted on Windows and restored
        # on Colab passed every other check here - the names, the counts, the boxes - and then
        # failed inside Ultralytics with a dataset it could not find, so the address is checked
        # too. A relative record is resolved against the tree being verified, so one written
        # that way still passes.
        recorded = document.get("path")
        recorded_tree = resolve_recorded_path(recorded, root) if recorded else None
        addresses_tree = (
            recorded_tree is not None
            and recorded_tree.is_absolute()
            and _addresses(recorded_tree, root)
        )
        if addresses_tree:
            detail = f"data.yaml addresses this tree ({recorded})"
        elif recorded_tree is not None and not recorded_tree.is_absolute():
            detail = (
                f"data.yaml records path={recorded}, an absolute path from another machine, "
                f"so this tree at {root} is not what it addresses; re-run "
                "scripts/convert_labels.py here"
            )
        else:
            detail = f"data.yaml records path={recorded}, which is not {root}"
        checks.append(_check("yolo.data_yaml_path", addresses_tree, detail))

    total_boxes = 0
    for split in SPLITS:
        images_dir = root / "images" / split
        labels_dir = root / "labels" / split
        images = _image_files(images_dir)
        labels = sorted(labels_dir.glob("*.txt")) if labels_dir.is_dir() else []
        checks.append(
            _check(
                f"yolo.{split}.images",
                len(images) > 0,
                f"{len(images)} images in {images_dir}",
            )
        )
        checks.append(
            _check(
                f"yolo.{split}.label_files",
                len(labels) == len(images),
                f"{len(labels)} label files for {len(images)} images",
            )
        )

        bad_values: list[str] = []
        bad_classes: list[str] = []
        split_boxes = 0
        for label_path in labels:
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5:
                    bad_values.append(f"{label_path.name}:{line_number} has {len(fields)} fields")
                    continue
                class_id = int(fields[0])
                values = [float(value) for value in fields[1:]]
                split_boxes += 1
                if class_id < 0 or class_id >= len(cfg.data.classes):
                    bad_classes.append(f"{label_path.name}:{line_number} class {class_id}")
                if not all(math.isfinite(value) for value in values):
                    # ``nan < -1e-6`` and ``nan > 1 + 1e-6`` are both false, so a nan
                    # coordinate passed this check and reached the ground truth as an object
                    # nothing can match. It is the one value here that is not a number at all.
                    bad_values.append(f"{label_path.name}:{line_number} not a number")
                elif any(value < -1e-6 or value > 1 + 1e-6 for value in values):
                    bad_values.append(f"{label_path.name}:{line_number} outside [0, 1]")
        total_boxes += split_boxes
        checks.append(
            _check(
                f"yolo.{split}.values",
                not bad_values,
                f"{len(bad_values)} malformed or out-of-range line(s): {bad_values[:3]}",
            )
        )
        checks.append(
            _check(
                f"yolo.{split}.classes",
                not bad_classes,
                f"{len(bad_classes)} line(s) with an unknown class: {bad_classes[:3]}",
            )
        )
        checks.append(
            _check(f"yolo.{split}.boxes", True, f"{split_boxes} boxes", severity="info")
        )
        # A repeated box is counted twice in every number built from this split, and nothing
        # else in the pipeline says so: the second copy can never be matched, so recall is
        # quietly lower than it should be. Reported, never refused and never deduped.
        repeated = label_anomalies(labels_dir, range(len(cfg.data.classes)))
        checks.append(
            _check(
                f"yolo.{split}.duplicate_boxes",
                True,
                f"{repeated['duplicate']} repeated box(es), {repeated['out_of_range']} "
                f"out-of-range class id(s) and {repeated['non_finite']} box(es) with a "
                f"coordinate that is not a number, {repeated['degenerate']} box(es) with no "
                f"extent: {repeated['files'][:3]}",
                severity=(
                    "warning"
                    if (
                        repeated["duplicate"]
                        or repeated["out_of_range"]
                        or repeated["non_finite"]
                        or repeated["degenerate"]
                    )
                    else "info"
                ),
            )
        )

    report_path = root / "conversion_report.json"
    if report_path.is_file():
        import json

        report = json.loads(report_path.read_text(encoding="utf-8"))
        expected = int(report.get("boxes_total", -1))
        checks.append(
            _check(
                "yolo.boxes_match_source",
                total_boxes == expected,
                f"{total_boxes} boxes in the labels, {expected} in the conversion report",
            )
        )
        # What the conversion itself discarded. A box with no area after clipping leaves no
        # line behind, so this report is the only place its absence is recorded; it is the
        # same defect class as an unknown class id, and it is counted rather than refused.
        dropped = int(report.get("dropped_boxes") or 0)
        clipped = int(report.get("clipped_boxes") or 0)
        checks.append(
            _check(
                "yolo.conversion_anomalies",
                True,
                f"{dropped} box(es) dropped for having no area and {clipped} clipped to the "
                "frame by the conversion",
                severity="warning" if (dropped or clipped) else "info",
            )
        )
    else:
        checks.append(
            _check("yolo.conversion_report", False, f"{report_path} missing", severity="warning")
        )

    checks.extend(verify_labels_against_official(cfg, logger))
    logger.info("converted dataset: %d boxes over %s", total_boxes, list(SPLITS))
    return checks


def summarize(checks: Iterable[Check]) -> dict[str, Any]:
    """Turn a list of checks into a report dictionary."""
    items = list(checks)
    errors = [check for check in items if not check.ok and check.severity == "error"]
    warnings = [check for check in items if not check.ok and check.severity == "warning"]
    return {
        "passed": not errors,
        "errors": len(errors),
        "warnings": len(warnings),
        "checks": [check.as_dict() for check in items],
    }


def raise_for_errors(checks: Sequence[Check]) -> None:
    """Raise :class:`VerificationError` listing every failed check."""
    failed = [check for check in checks if not check.ok and check.severity == "error"]
    if not failed:
        return
    lines = "\n".join(f"  - {check.name}: {check.detail}" for check in failed)
    raise VerificationError(f"{len(failed)} verification check(s) failed:\n{lines}")


def verify_duplicates(
    cfg: Config,
    logger: logging.Logger,
    *,
    threshold: int = DUPLICATE_THRESHOLD,
) -> list[Check]:
    """Report images that are the same picture under two names, and which splits they touch.

    A split is only held out if nothing in it is also in training, and the name-level
    checks above cannot see that: ExDark ships the same photo twice under different
    file names, and seven of those pairs cross a split boundary. The check hashes every
    converted image, confirms each near-hash candidate on pixels
    (:func:`src.data.duplicates.scan_duplicates`) and reports the pairs with the
    threshold and the correlation it used, as a warning rather than an error: a
    duplicate is a property of the dataset, not a reason a run cannot proceed, but the
    count and the pairs have to reach the report rather than sit in a script nobody runs.
    """
    root = cfg.paths.exdark_yolo
    images: list[Path] = []
    splits: dict[str, str] = {}
    for split in SPLITS:
        for path in _image_files(root / "images" / split):
            images.append(path)
            splits[path.name] = split
    if len(images) < 2:
        return [
            _check(
                "exdark.duplicates",
                True,
                f"{len(images)} image(s) under {root / 'images'}; nothing to compare",
                severity="info",
            )
        ]
    scan = scan_duplicates(images, splits, threshold=threshold, logger=logger)
    return [
        _check(
            "exdark.duplicates",
            not scan.crossing,
            scan.describe(),
            severity="warning",
        )
    ]


def verify_all(
    cfg: Config,
    logger: logging.Logger,
    *,
    check_official_totals: bool = True,
    include_converted: bool = True,
) -> dict[str, Any]:
    """Run every applicable check and return one report."""
    checks: list[Check] = []
    checks.extend(verify_lol(cfg, logger))
    checks.extend(verify_exdark(cfg, logger, check_official_totals=check_official_totals))
    if include_converted:
        checks.extend(verify_converted(cfg, logger))
        checks.extend(verify_duplicates(cfg, logger))
    return summarize(checks)
