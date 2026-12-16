"""Stage 1 baseline: a frozen COCO-pretrained detector on raw ExDark.

This is protocol A of the proposal: no training, no fine-tuning, no threshold
tuning. A detector trained on COCO is applied to the untouched ExDark test images,
and its boxes are scored against the ExDark ground truth after mapping the twelve
ExDark classes into COCO label space.

Why the mapping is done on the ground truth rather than on the predictions: a COCO
detector predicts one of eighty classes, so the only honest way to score it on
twelve ExDark classes is to write the ground truth with COCO indices. Boxes the
detector assigns to any other COCO class then have no ground truth to match and
are ignored, which is exactly what "ignore non-ExDark COCO predictions" means.

Each run answers three questions in one pass over the data:

* **How good is it, with a preprocessing variant or without?** Every configured
  variant (``none``, ``gamma``, ``clahe``) is evaluated for every model, so the
  first table says whether simply brightening the image already closes the gap.
* **How sure is that number?** A bootstrap over images, inside this run, gives a
  percentile confidence interval for mAP@0.5 and mAP@0.5:0.95.
* **Where does it fail?** mAP is also reported per brightness bin and per object
  size bin, so a weak class can be traced to dark images or to small objects.

The mAP itself is computed by :mod:`src.metrics` from the per-image match records,
which is what makes the interval and the strata possible. On the unprocessed
images the run also calls Ultralytics' own ``model.val`` and records the
difference; a gap larger than ``evaluation.cross_check_tolerance`` is reported as
a warning and a large one fails the run, because a disagreement there would mean
the two are not scoring the same task.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")  # headless: figures are files, never windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import Config, ModelSpec, PreprocessSpec  # noqa: E402
from src.constants import (  # noqa: E402
    COCO80_NAMES,
    EXDARK_CLASSES,
    EXDARK_TO_COCO,
    EXDARK_TO_COCO_ID,
    check_coco_names,
)
from src.external import detector_weights_digest, verified_detector_weights  # noqa: E402
from src.crosscheck import (  # noqa: E402
    multi_label_nms,
    per_class_difference,
    score_with_ultralytics,
    ultralytics_per_class,
)
from src.data.exdark_to_yolo import (  # noqa: E402
    build_coco_space_dataset,
    conversion_report,
    count_boxes_per_class,
    label_anomalies,
)
from src.logging_utils import log_mapping, write_frame_csv, write_json, write_text  # noqa: E402
from src.metrics import (  # noqa: E402
    COCO_IOU_THRESHOLDS,
    ImageRecord,
    MatchResult,
    percentile_of_replicates,
    confidence_curves,
    confusion_matrix,
    dataset_map,
    precision_recall_at_best_f1,
    match_predictions,
    score_dataset,
    stratified_scores,
)
from src.plots import (  # noqa: E402
    apply_style,
    plot_confidence_curves,
    plot_pipeline_diagram,
    plot_confusion_matrices,
    plot_map_by_brightness,
    plot_map_by_variant,
    save_figure,
)
from src.preprocess import apply_preprocessing, describe, validate_specs  # noqa: E402
from src.provenance import record_provenance  # noqa: E402
from src.runtime import log_environment, resolve_device, seed_everything  # noqa: E402

__all__ = [
    "ClassResult",
    "GroundTruthIndex",
    "RESULT_COLUMNS",
    "results_frame",
    "strata_frame",
    "VariantResult",
    "evaluate_baseline",
    "score_records",
    "write_results",
]

#: Column order of ``results.csv``: one row per class, then one overall row. Stage 3
#: imports this so a restored row cannot drift from a baseline row's layout.
RESULT_COLUMNS: tuple[str, ...] = (
    "model",
    "role",
    "preprocessing",
    "level",
    "class",
    "coco_class",
    "coco_id",
    "instances",
    "precision",
    "precision_low",
    "precision_high",
    "recall",
    "recall_low",
    "recall_high",
    "ap50",
    "ap50_low",
    "ap50_high",
    "ap50_95",
    "ap50_95_low",
    "ap50_95_high",
    "parameters",
    "gflops",
    "images",
    "inference_ms",
    "preprocess_ms",
    "postprocess_ms",
    # The geometry each row was measured at. These are in the CSV, not only in row.json,
    # because Stage 4 reads results.csv: without them every row reads as "native" and the
    # guard that refuses to mix geometries cannot fire.
    "working_size",
    "frames_downscaled",
    "frames_kept_at_size",
    "largest_source_area_px",
    "network_input_imgsz",
)

#: Predictions kept per image when the configuration does not say. The configured
#: value is used for the run and for the cross-check, so the two stay comparable.
MAX_DETECTIONS = 300


@dataclass
class ClassResult:
    """Detection quality for one ExDark class, with its bootstrap interval."""

    exdark_class: str
    coco_class: str
    coco_id: int
    instances: int
    ap50: float
    ap50_95: float
    precision: float = float("nan")
    recall: float = float("nan")
    ap50_low: float = float("nan")
    ap50_high: float = float("nan")
    ap50_95_low: float = float("nan")
    ap50_95_high: float = float("nan")
    precision_low: float = float("nan")
    precision_high: float = float("nan")
    recall_low: float = float("nan")
    recall_high: float = float("nan")

    def as_row(self, model: str, role: str, preprocessing: str) -> dict[str, Any]:
        return {
            "model": model,
            "role": role,
            "preprocessing": preprocessing,
            "class": self.exdark_class,
            "coco_class": self.coco_class,
            "coco_id": self.coco_id,
            "instances": self.instances,
            "precision": round(self.precision, 5),
            "precision_low": round(self.precision_low, 5),
            "precision_high": round(self.precision_high, 5),
            "recall": round(self.recall, 5),
            "recall_low": round(self.recall_low, 5),
            "recall_high": round(self.recall_high, 5),
            "ap50": round(self.ap50, 5),
            "ap50_low": round(self.ap50_low, 5),
            "ap50_high": round(self.ap50_high, 5),
            "ap50_95": round(self.ap50_95, 5),
            "ap50_95_low": round(self.ap50_95_low, 5),
            "ap50_95_high": round(self.ap50_95_high, 5),
        }


@dataclass
class VariantResult:
    """One row of the baseline table: a model on one preprocessing variant."""

    model: str
    role: str
    weights: str
    preprocessing: str
    parameters: int | None
    gflops: float | None
    images: int
    instances: int
    map50: float
    map50_95: float
    map50_low: float = float("nan")
    map50_high: float = float("nan")
    map50_95_low: float = float("nan")
    map50_95_high: float = float("nan")
    #: The detector's weights by digest: the published file's sha256 when the checkpoint is
    #: pinned, a hash of the loaded tensors otherwise, and which of the two it is. A row is
    #: half measurement and half instrument, and the Stage 1 rows are the baseline every
    #: restored delta is measured against, so the instrument is recorded there too - not only
    #: on the Stage 3 rows that were fixed first. Empty when no detector was recorded.
    weights_sha256: str = ""
    weights_digest_source: str = ""
    classes: list[ClassResult] = field(default_factory=list)
    strata: dict[str, list[dict[str, float]]] = field(default_factory=dict)
    speed: dict[str, float] = field(default_factory=dict)
    cross_check: dict[str, Any] | None = None
    head: dict[str, Any] | None = None
    figures: dict[str, str] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "role": self.role,
            "preprocessing": self.preprocessing,
            "level": "overall",
            "class": "ALL",
            "coco_class": "all",
            "coco_id": -1,
            "instances": self.instances,
            "ap50": round(self.map50, 5),
            "ap50_low": round(self.map50_low, 5),
            "ap50_high": round(self.map50_high, 5),
            "ap50_95": round(self.map50_95, 5),
            "ap50_95_low": round(self.map50_95_low, 5),
            "ap50_95_high": round(self.map50_95_high, 5),
            "parameters": self.parameters,
            "gflops": self.gflops,
            "images": self.images,
            "inference_ms": round(self.speed.get("inference", float("nan")), 3),
            "preprocess_ms": round(self.speed.get("preprocess", float("nan")), 3),
            "postprocess_ms": round(self.speed.get("postprocess", float("nan")), 3),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "role": self.role,
            "weights": self.weights,
            "weights_sha256": self.weights_sha256,
            "weights_digest_source": self.weights_digest_source,
            "preprocessing": self.preprocessing,
            "parameters": self.parameters,
            "gflops": self.gflops,
            "images": self.images,
            "instances": self.instances,
            "map50": round(self.map50, 5),
            "map50_95": round(self.map50_95, 5),
            "map50_ci": [round(self.map50_low, 5), round(self.map50_high, 5)],
            "map50_95_ci": [round(self.map50_95_low, 5), round(self.map50_95_high, 5)],
            "speed": {key: round(value, 3) for key, value in self.speed.items()},
            "per_class": [entry.as_row(self.model, self.role, self.preprocessing) for entry in self.classes],
            "strata": self.strata,
            "cross_check": self.cross_check,
            "head": self.head,
            "figures": self.figures,
        }


@dataclass
class GroundTruthIndex:
    """Everything read from disk once and reused by every variant.

    Attributes:
        image_paths: Test images, in a fixed order.
        boxes: Per image, ``(N, 4)`` pixel boxes.
        classes: Per image, ``(N,)`` class ids in COCO space.
        brightness: Per image, mean luminance in 0..1.
        image_area: Per image, pixel area.
    """

    image_paths: list[Path]
    boxes: list[np.ndarray]
    classes: list[np.ndarray]
    brightness: np.ndarray
    image_area: np.ndarray
    #: Annotations the split holds but a run will not use as written; see
    #: :func:`src.data.exdark_to_yolo.label_anomalies`. Empty for a clean tree.
    anomalies: dict[str, Any] = field(default_factory=dict)

    @property
    def instances(self) -> int:
        return int(sum(len(boxes) for boxes in self.boxes))


def _read_image(path: Path) -> np.ndarray:
    """Read a BGR image, failing loudly instead of returning ``None``.

    Decoded from the file's bytes rather than through ``cv2.imread``, because OpenCV
    opens the file with the C library's narrow-character call: on Windows that goes
    through the ANSI code page, so a path holding any non-ASCII character is not
    found and ``imread`` returns ``None``. An account named in Arabic, or a folder
    named in another script, is an ordinary Windows path and not an exotic one, and
    every frame of Stage 1 and Stage 3 is read here, so that failure would stop a run
    on its first image with a message blaming the dataset. ``np.fromfile`` takes the
    path through Python's own file handling, which is Unicode on every platform, and
    ``imdecode`` is the decoder ``imread`` calls once it has the bytes.

    IGNORE_ORIENTATION: OpenCV otherwise rotates a photo by its EXIF tag while
    the annotations are written in the stored pixel frame. One ExDark image has
    such a tag, and rotating only the pixels puts every box in it on the wrong
    object.
    """
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise RuntimeError(f"could not read image {path}") from exc
    # An empty file is not a decodable frame, and imdecode raises on an empty array
    # rather than returning None, so it is refused here with the same message.
    image = (
        None
        if encoded.size == 0
        else cv2.imdecode(encoded, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    )
    if image is None:
        raise RuntimeError(f"could not read image {path}")
    return image


def unify_frame(frame: np.ndarray, working_size: int) -> tuple[np.ndarray, float]:
    """Downscale a frame so its long side is at most ``working_size``; never crop, never upscale.

    Why one size: the restorers were being run at whatever the frame happened to be, and a
    table that mixes frames restored at 4320 px with frames restored at 640 px compares
    restorations made at different scales. One documented working size for every frame, in
    every arm, removes that.

    Why downscale and not crop: a crop changes which objects are in the frame, so the ground
    truth would no longer describe the picture. A resize changes only the scale, and the boxes
    are scaled with it.

    Args:
        frame: BGR uint8 frame as read from disk.
        working_size: Longest side the frame may keep, in pixels. ``0`` or less means native.

    Returns:
        The frame (the same object when nothing had to change) and the factor that was
        applied, ``1.0`` when the frame was left alone. A frame smaller than
        ``working_size`` is **not** upscaled: the detector's own letterbox handles small
        frames identically for every arm, and inventing pixels before restoration would be a
        different experiment.
    """
    height, width = frame.shape[:2]
    longest = max(height, width)
    if working_size <= 0 or longest <= working_size:
        return frame, 1.0
    factor = float(working_size) / float(longest)
    # INTER_AREA is the correct filter for shrinking: it averages over the source region
    # instead of sampling a grid, which is what makes a downscaled frame comparable to the
    # same frame letterboxed by the detector.
    resized = cv2.resize(
        frame,
        (max(int(round(width * factor)), 1), max(int(round(height * factor)), 1)),
        interpolation=cv2.INTER_AREA,
    )
    return resized, factor


def _mean_luminance(image: np.ndarray) -> float:
    """Mean luminance of a BGR image in 0..1, computed the same way as the data card."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(grey.mean()) / 255.0


def converted_membership(cfg: Config, split: str) -> set[str]:
    """The stems of the frames in the converted COCO-space tree for one split.

    The empty set when the tree is not there at all, which is the state before the first
    conversion: a caller comparing it with the official membership then sees every member
    missing, and that is the honest reading of an absent tree.
    """
    images_dir = Path(cfg.paths.exdark_coco) / "images" / split
    if not images_dir.is_dir():
        return set()
    return {path.stem for path in images_dir.iterdir() if path.is_file()}


def membership_difference(cfg: Config, split: str, stems: set[str]) -> dict[str, Any] | None:
    """How a converted tree differs from the split's membership, or ``None`` when unknowable.

    The membership is the official split list minus the committed exclusions, re-derived from
    the raw download because nothing downstream re-reads it. A tree converted before an exclusion
    was added still holds the dropped frame, and a run that scores it reports a number the
    exclusion exists to keep out.

    Args:
        cfg: Effective configuration.
        split: ``train``, ``val`` or ``test``.
        stems: The stems of the frames the tree holds.

    Returns:
        ``{"extra", "missing", "expected", "present", "matches"}``, or ``None`` when the raw
        ExDark split list is not on disk and the membership cannot be re-derived (a fixture
        state: a real machine has it after ``scripts/download_data.py``).
    """
    from src.data.exclusions import split_membership

    raw = Path(cfg.paths.exdark_raw)
    classlist = raw / cfg.data.exdark.classlist_filename
    if not classlist.is_file():
        return None
    membership, _ = split_membership(
        classlist,
        cfg.data.split_map,
        cfg.project_root,
        cfg.data.exdark.exclusions_file,
    )
    expected = {Path(name).stem for name, name_split in membership.items() if name_split == split}
    extra = sorted(stems - expected)
    missing = sorted(expected - stems)
    return {
        "extra": extra,
        "missing": missing,
        "expected": len(expected),
        "present": len(stems),
        "matches": not extra and not missing,
    }


def _assert_membership(cfg: Config, split: str, stems: set[str], logger: logging.Logger) -> None:
    """Refuse a converted tree whose frames are not the split's membership.

    The tree under ``paths.exdark_coco`` is derived: ``scripts/convert_labels.py`` applies the
    committed exclusions once, and nothing downstream re-reads the official split list. An
    exclusion added after that conversion leaves the dropped frame in the tree, and evaluation
    would score it - which is the duplicate the exclusion exists to keep out of the results.
    The membership is therefore re-derived here, from the official list and the exclusion file,
    and compared with what is on disk.

    A tree converted without the raw ExDark download beside it cannot be checked this way. That
    is a fixture state, not a run state: on a real machine ``scripts/download_data.py`` puts the
    split list there, so the check is live. A raw root that exists but has lost its split list is
    a broken tree and raises.

    Raises:
        RuntimeError: when the raw root exists without its split list, or when the tree holds a
            frame the membership does not, or is missing one it does.
    """
    raw = Path(cfg.paths.exdark_raw)
    classlist = raw / cfg.data.exdark.classlist_filename
    if not classlist.is_file() and raw.is_dir():
        raise RuntimeError(
            f"the ExDark split list is missing ({classlist}), so this run cannot show that "
            f"the {split} tree holds the frames the official split minus the committed "
            "exclusions names. Fetch the data again with scripts/download_data.py."
        )
    difference = membership_difference(cfg, split, stems)
    if difference is None:
        logger.warning(
            "no raw ExDark tree at %s, so the %s tree's membership was not re-derived from the "
            "official split list and the exclusions; the converted tree is trusted as it stands",
            raw,
            split,
        )
        return
    if not difference["matches"]:
        extra, missing = difference["extra"], difference["missing"]
        raise RuntimeError(
            f"the converted {split} tree is not the split's membership: {len(extra)} frame(s) in "
            f"the tree are not members (for example {extra[:3]}) and {len(missing)} member(s) are "
            f"missing from it (for example {missing[:3]}). The tree was converted before the "
            "exclusion list changed, or from another download. Re-run scripts/convert_labels.py, "
            "then verify with scripts/verify_data.py."
        )
    logger.info(
        "%s tree holds exactly the %d frames the official split and the exclusions name",
        split,
        difference["expected"],
    )


def build_ground_truth(cfg: Config, logger: logging.Logger) -> GroundTruthIndex:
    """Read the test split's labels, image sizes and brightness once.

    Args:
        cfg: Effective configuration.
        logger: Logger.

    Returns:
        The index shared by every model and variant.
    """
    split = cfg.baseline.split
    images_dir = cfg.paths.exdark_coco / "images" / split
    labels_dir = cfg.paths.exdark_coco / "labels" / split
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise RuntimeError(
            f"the COCO-space {split} split is missing ({images_dir}); "
            "run scripts/convert_labels.py first"
        )
    by_stem = {path.stem: path for path in sorted(images_dir.iterdir()) if path.is_file()}
    _assert_membership(cfg, str(split), set(by_stem), logger)
    allowed = set(EXDARK_TO_COCO_ID.values())

    paths: list[Path] = []
    boxes: list[np.ndarray] = []
    classes: list[np.ndarray] = []
    brightness: list[float] = []
    areas: list[float] = []
    clipped_boxes = 0
    worst_overshoot = 0.0
    non_finite_boxes = 0
    degenerate_boxes = 0
    unlabelled: list[str] = []

    for label_path in sorted(labels_dir.glob("*.txt")):
        image_path = by_stem.get(label_path.stem)
        if image_path is None:
            raise RuntimeError(f"label file {label_path.name} has no image in {images_dir}")
        image = _read_image(image_path)
        height, width = image.shape[:2]
        rows = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        values = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 5), dtype=np.float64)
        if len(values):
            # ``float()`` accepts nan and inf, and every comparison with a nan is false, so a
            # box with a nan coordinate passed the clip below untouched and entered the ground
            # truth as an object no detection can ever match - a silent recall loss with no
            # count anywhere. It cannot be scored as written, so it is counted and left out.
            finite = np.isfinite(values).all(axis=1)
            non_finite_boxes += int((~finite).sum())
            values = values[finite]
        if len(values):
            # A width or height of zero or less has no area to match, which is why the
            # converter drops such boxes from the authors' annotations and counts them in
            # ``dropped_boxes``. One that is here now was written after the conversion.
            extent = values[:, 3:5]
            has_extent = (extent[:, 0] > 0) & (extent[:, 1] > 0)
            degenerate_boxes += int((~has_extent).sum())
            values = values[has_extent]
        if len(values):
            class_ids = values[:, 0].astype(np.int64)
            centres = values[:, 1:3] * np.array([width, height])
            sizes = values[:, 3:5] * np.array([width, height])
            corners = np.concatenate([centres - sizes / 2.0, centres + sizes / 2.0], axis=1)
            # A box that runs past the frame is clipped below: that is the YOLO convention and
            # the alternative is refusing a dataset that is otherwise fine. Clipping it
            # silently is what must not happen - an annotation wholly outside the frame becomes
            # a sliver no detector can match and quietly costs recall - so the count and the
            # largest overshoot are reported once per split.
            overshoot = np.concatenate(
                [
                    np.maximum(-corners[:, [0, 1]], 0.0),
                    np.maximum(corners[:, [2, 3]] - np.array([width, height], dtype=np.float64), 0.0),
                ],
                axis=1,
            )
            if overshoot.size:
                per_box = overshoot.max(axis=1)
                clipped_boxes += int((per_box > 1.0).sum())
                worst_overshoot = max(worst_overshoot, float(per_box.max()))
            corners[:, [0, 2]] = np.clip(corners[:, [0, 2]], 0, width)
            corners[:, [1, 3]] = np.clip(corners[:, [1, 3]], 0, height)
            keep = np.isin(class_ids, list(allowed))
            corners = corners[keep]
            class_ids = class_ids[keep]
        else:
            corners = np.zeros((0, 4), dtype=np.float64)
            class_ids = np.zeros(0, dtype=np.int64)
        paths.append(image_path)
        boxes.append(corners)
        classes.append(class_ids)
        brightness.append(_mean_luminance(image))
        areas.append(float(width * height))

    # Which clip count is authoritative, decided once so the next reader does not have to work
    # it out. The conversion's own report wins when the tree has one: those counts were taken
    # from the authors' annotations at conversion time, before any label file existed. The
    # count taken above is then a cross-check (a mismatch means the tree was edited after it
    # was converted) and the only count for a tree that has no report beside it.
    report = conversion_report(Path(cfg.paths.exdark_yolo))
    if report:
        if clipped_boxes and clipped_boxes != int(report.get("clipped_boxes") or 0):
            logger.warning(
                "the labels hold %d box(es) outside their frame but the conversion recorded "
                "%d: the tree was edited after it was converted, so the conversion report no "
                "longer describes these labels",
                clipped_boxes,
                int(report.get("clipped_boxes") or 0),
            )
    elif clipped_boxes:
        logger.warning(
            "%d annotated box(es) extend past their frame by more than one pixel and were "
            "clipped to it (largest overshoot %.1f px). A box wholly outside its image "
            "becomes a sliver nothing can detect, so the labels are worth checking: "
            "python scripts/verify_data.py",
            clipped_boxes,
            worst_overshoot,
        )
    # An image with no label file is not in the ground truth at all, because the frames are
    # walked from the label files. The conversion writes one for every frame, so a frame that
    # is here without one was deleted or never copied - and the run then measures fewer frames
    # than the split holds while ``subset`` stays false, so the images column is the only sign.
    # The membership check above cannot see it: the image itself is a member.
    labelled = {path.stem for path in labels_dir.glob("*.txt")}
    unlabelled = sorted(stem for stem in by_stem if stem not in labelled)
    if unlabelled:
        logger.warning(
            "%d image(s) in the %s tree have no label file and are not measured at all, so this "
            "run's numbers cover %d frame(s) rather than the split (%s). The converter writes a "
            "label file for every frame, so a missing one was deleted or never copied: python "
            "scripts/verify_data.py",
            len(unlabelled),
            split,
            len(by_stem) - len(unlabelled),
            ", ".join(sorted(unlabelled)[:3]),
        )
    if not paths:
        raise RuntimeError(f"no labelled images found in {labels_dir}")
    anomalies = label_anomalies(labels_dir, sorted(set(EXDARK_TO_COCO_ID.values())))
    if report:
        anomalies["clipped_boxes"] = int(report.get("clipped_boxes") or 0)
        anomalies["dropped_boxes"] = int(report.get("dropped_boxes") or 0)
        anomalies["clip_source"] = "conversion_report"
        logger.info(
            "conversion report: %d box(es) clipped to their frame and %d dropped for having "
            "no area (authoritative; the labels themselves show %d clipped now)",
            anomalies["clipped_boxes"],
            anomalies["dropped_boxes"],
            clipped_boxes,
        )
    else:
        anomalies["clipped_boxes"] = clipped_boxes
        anomalies["clip_source"] = "measured at ground-truth build (no conversion report)"
    anomalies["missing_label_files"] = len(unlabelled)
    anomalies["missing_label_examples"] = sorted(unlabelled)[:5]
    anomalies["non_finite"] = max(int(anomalies.get("non_finite") or 0), non_finite_boxes)
    anomalies["degenerate"] = max(int(anomalies.get("degenerate") or 0), degenerate_boxes)
    if degenerate_boxes:
        logger.warning(
            "%d annotated box(es) have a width or height of zero or less and are left out of "
            "the ground truth: a box with no extent can never be matched, and the converter "
            "drops such boxes from the authors' annotations, so this tree was edited after it "
            "was converted (%s): python scripts/verify_data.py",
            degenerate_boxes,
            ", ".join(anomalies.get("degenerate_files") or []) or "no file named",
        )
    if non_finite_boxes:
        logger.warning(
            "%d annotated box(es) carry a coordinate that is not a number (nan or inf) and are "
            "left out of the ground truth: as written they can never be matched, so keeping "
            "them would cost recall with nothing in the report saying why (%s). Re-run "
            "scripts/convert_labels.py from the authors' annotations: python "
            "scripts/verify_data.py",
            non_finite_boxes,
            ", ".join(anomalies.get("non_finite_files") or []) or "no file named",
        )
    if anomalies["out_of_range"]:
        logger.warning(
            "%d annotated box(es) carry a class id outside the twelve ExDark classes and "
            "are not in the ground truth at all (%s). A conversion that shifted the ids would "
            "look like this; check the labels before the numbers mean anything: "
            "python scripts/verify_data.py",
            anomalies["out_of_range"],
            ", ".join(anomalies["out_of_range_files"][:5]) or "no file named",
        )
    if anomalies["duplicate"]:
        logger.warning(
            "%d annotation(s) repeat a box already written in the same file and are counted "
            "twice (%s): the instance count is inflated and the second copy can never be "
            "matched, so recall is quietly lower than it should be",
            anomalies["duplicate"],
            ", ".join(anomalies["duplicate_files"][:5]) or "no file named",
        )
    logger.info(
        "ground truth: %d images, %d annotated objects, mean luminance %.3f",
        len(paths),
        int(sum(len(item) for item in boxes)),
        float(np.mean(brightness)),
    )
    return GroundTruthIndex(
        image_paths=paths,
        boxes=boxes,
        classes=classes,
        brightness=np.asarray(brightness, dtype=np.float64),
        image_area=np.asarray(areas, dtype=np.float64),
        anomalies=anomalies,
    )


def _model_size(model: Any, imgsz: int) -> tuple[int | None, float | None]:
    """Return ``(parameters, gflops at ``imgsz``)`` for a loaded detector."""
    parameters: int | None = None
    gflops: float | None = None
    try:
        parameters = int(sum(parameter.numel() for parameter in model.model.parameters()))
    except Exception:  # noqa: BLE001 - reported as unknown rather than guessed
        parameters = None
    try:
        from ultralytics.utils.torch_utils import get_flops

        gflops = float(get_flops(model.model, imgsz))
    except Exception:  # noqa: BLE001 - optional, never a reason to fail a run
        gflops = None
    return parameters, gflops


def _load_model(weights: str) -> Any:
    """Load a detector, with a clear error when Ultralytics is unavailable.

    Two things happen before the file is handed to Ultralytics, both about the same fact: a
    ``.pt`` file is a pickle, and a bare name is not a source. ``ULTRALYTICS_SAFE_LOAD`` makes
    its loader read the checkpoint as data, and it is read when the package is imported, so it
    is set first. A pinned name is then resolved to a file whose size and sha256 are the
    published ones (src.external.DETECTOR_WEIGHTS), because Ultralytics prefers a file of that
    name in the working directory over its own download.
    """
    os.environ.setdefault("ULTRALYTICS_SAFE_LOAD", "1")
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        raise RuntimeError(
            "ultralytics is not installed. Activate the project virtual environment "
            "and run 'pip install -r requirements.txt'."
        ) from exc
    verified = verified_detector_weights(weights)
    return YOLO(str(verified) if verified is not None else weights)


def _predict_records(
    model: Any,
    cfg: Config,
    gt: GroundTruthIndex,
    spec: PreprocessSpec,
    device: str,
    logger: logging.Logger,
    *,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
    label: str | None = None,
    observer: Callable[[str, np.ndarray, np.ndarray], None] | None = None,
    working_size: int = 0,
    geometry: dict[str, float] | None = None,
) -> tuple[list[ImageRecord], dict[str, float]]:
    """Run one variant over every test image and keep the per-image predictions.

    Args:
        model: Loaded detector.
        cfg: Effective configuration.
        gt: Ground-truth index.
        spec: Preprocessing variant to apply before detection.
        device: Torch device string.
        logger: Logger.
        transform: How to turn a raw BGR frame into the frame the detector sees.
            When given it replaces ``spec`` entirely, which is how Stage 3 feeds a
            restored frame through this same loop instead of a copy of it.
        label: Name used in the progress line, when ``transform`` is what prepares
            the frame and ``spec`` would misdescribe it.
        observer: Called with ``(image id, raw frame, frame the detector sees)`` for
            every image, when a caller needs a per-image measurement of the
            transformation itself - Stage 3 computes BRISQUE on both frames this way,
            inside the row that owns the restored frame. ``None`` leaves the Stage 1
            and baseline paths exactly as they were.
        working_size: Longest side a frame may keep before it is preprocessed or restored;
            see :func:`unify_frame`. The ground-truth boxes are scaled by the same factor, so
            predictions and labels stay in one coordinate frame. ``0`` means native, which is
            what every Stage 1 and baseline call keeps.
        geometry: Filled in with ``{"frames_downscaled", "largest_source_area_px"}`` when given,
            so the row that owns these frames can record how many were resized and from how
            large. A count that only lived in a log line would not reach the table.

    Returns:
        The per-image records and the average per-image timings.
    """
    allowed = np.asarray(sorted(EXDARK_TO_COCO_ID.values()), dtype=np.int64)
    records: list[ImageRecord] = []
    timings: dict[str, list[float]] = {"preprocess": [], "inference": [], "postprocess": []}
    batch = max(int(cfg.baseline.batch), 1)
    total = len(gt.image_paths)
    started = time.perf_counter()

    for start in range(0, total, batch):
        chunk = range(start, min(start + batch, total))
        scales: dict[int, float] = {}
        if transform is None:
            images = []
            for index in chunk:
                raw, scales[index] = unify_frame(_read_image(gt.image_paths[index]), working_size)
                images.append(apply_preprocessing(raw, spec))
        elif observer is None:
            images = []
            for index in chunk:
                raw, scales[index] = unify_frame(_read_image(gt.image_paths[index]), working_size)
                images.append(transform(raw))
        else:
            images = []
            for index in chunk:
                raw, scales[index] = unify_frame(_read_image(gt.image_paths[index]), working_size)
                restored = transform(raw)
                # The stem, not the file name: the record built below is keyed by
                # ``gt.image_paths[index].stem``, and a quality file keyed by
                # "000001.jpg" would describe no record at all - it would raise in
                # ``image_level_transfer`` as a file from another run, which is the right
                # refusal for the wrong reason. Same key, asserted in the tests.
                observer(Path(gt.image_paths[index]).stem, raw, restored)
                images.append(restored)
        predictions = model.predict(
            source=images,
            imgsz=cfg.baseline.imgsz,
            conf=cfg.baseline.conf,
            iou=cfg.baseline.iou,
            device=device,
            max_det=int(getattr(cfg.baseline, "max_det", MAX_DETECTIONS)),
            verbose=False,
        )
        if len(predictions) != len(images):
            raise RuntimeError(
                f"the detector returned {len(predictions)} results for {len(images)} images"
            )
        if geometry is not None:
            for index in chunk:
                factor = scales.get(index, 1.0)
                if factor != 1.0:
                    geometry["frames_downscaled"] = geometry.get("frames_downscaled", 0.0) + 1.0
                # The area, not a side: the ground-truth index keeps the area exactly, and a
                # side derived from it would be the geometric mean of two different numbers.
                area = float(gt.image_area[index])
                geometry["largest_source_area_px"] = max(
                    geometry.get("largest_source_area_px", 0.0), area
                )
        for index, result in zip(chunk, predictions):
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                pred_boxes = np.zeros((0, 4), dtype=np.float64)
                pred_classes = np.zeros(0, dtype=np.int64)
                pred_scores = np.zeros(0, dtype=np.float64)
            else:
                pred_boxes = boxes.xyxy.detach().cpu().numpy().astype(np.float64)
                pred_classes = boxes.cls.detach().cpu().numpy().astype(np.int64)
                pred_scores = boxes.conf.detach().cpu().numpy().astype(np.float64)
                keep = np.isin(pred_classes, allowed)
                pred_boxes = pred_boxes[keep]
                pred_classes = pred_classes[keep]
                pred_scores = pred_scores[keep]
            records.append(
                ImageRecord(
                    image_id=gt.image_paths[index].stem,
                    # Scaled by the same factor as the frame, so a box and the picture it
                    # describes stay in one coordinate frame. A record whose boxes were left
                    # at native size while the frame shrank would score every prediction
                    # against the wrong region, and the numbers would look plausible.
                    gt_boxes=gt.boxes[index] * scales.get(index, 1.0),
                    gt_classes=gt.classes[index],
                    pred_boxes=pred_boxes,
                    pred_classes=pred_classes,
                    pred_scores=pred_scores,
                    brightness=float(gt.brightness[index]),
                    image_area=float(gt.image_area[index]) * scales.get(index, 1.0) ** 2,
                )
            )
        for key, value in dict(getattr(predictions[0], "speed", {}) or {}).items():
            if key in timings:
                timings[key].append(float(value))
        if start % (batch * 20) == 0:
            logger.info(
                "%s: %d/%d images (%.1f s)",
                label or describe(spec),
                min(start + batch, total),
                total,
                time.perf_counter() - started,
            )

    speed = {key: float(np.mean(values)) if values else float("nan") for key, values in timings.items()}
    speed["wall_seconds"] = round(time.perf_counter() - started, 1)
    return records, speed


def _row_means(samples: np.ndarray, columns: Sequence[int]) -> np.ndarray:
    """Mean of each bootstrap row over ``columns``, skipping values that are not finite.

    A resample can draw an image set in which a class has no object at all. That class has
    no AP in that draw, so it is left out of that row's mean instead of being scored zero.
    """
    rows = samples.shape[0]
    if not columns:
        return np.full(rows, np.nan)
    block = samples[:, list(columns)]
    finite = np.isfinite(block)
    counts = finite.sum(axis=1)
    totals = np.where(finite, block, 0.0).sum(axis=1)
    return np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)


def _bootstrap(
    match: MatchResult,
    cfg: Config,
    logger: logging.Logger,
) -> dict[str, np.ndarray]:
    """Bootstrap mAP over images.

    Args:
        match: Per-image match records.
        cfg: Effective configuration (iteration count, confidence, seed).
        logger: Logger.

    Returns:
        A dictionary of ``(iterations, classes)`` arrays: ``ap50``, ``ap50_95``,
        ``precision`` and ``recall``. The annotation said ``tuple`` while the function
        returned this dictionary, so a reader of the signature would have unpacked it
        into two names and got the two keys instead.
    """
    evaluation = cfg.evaluation
    iterations = max(int(evaluation.bootstrap_iterations), 1)
    rng = np.random.default_rng(int(evaluation.bootstrap_seed))
    n_images = match.n_images
    shape = (iterations, len(match.classes))
    samples = {
        "ap50": np.zeros(shape, dtype=np.float64),
        "ap50_95": np.zeros(shape, dtype=np.float64),
        "precision": np.zeros(shape, dtype=np.float64),
        "recall": np.zeros(shape, dtype=np.float64),
    }
    for iteration in range(iterations):
        sample = rng.integers(0, n_images, size=n_images)
        weights = np.bincount(sample, minlength=n_images).astype(np.float64)
        scores = score_dataset(match, weights=weights)
        for position, cls in enumerate(match.classes):
            samples["ap50"][iteration, position], samples["ap50_95"][iteration, position] = scores[cls]
            precision, recall, _ = precision_recall_at_best_f1(match, cls, 0, weights)
            samples["precision"][iteration, position] = precision
            samples["recall"][iteration, position] = recall
    logger.info("bootstrap: %d resamples over %d images", iterations, n_images)
    return samples


def _bootstrap_strata(
    match: MatchResult,
    cfg: Config,
    logger: logging.Logger,
) -> dict[str, list[dict[str, float]]]:
    """Bootstrap the per-bin mAP, so the bar chart carries real error bars.

    Args:
        match: Per-image match records.
        cfg: Effective configuration.
        logger: Logger.

    Returns:
        ``{"brightness": rows, "size": rows}``, each row carrying ``map50_low``
        and ``map50_high`` from the percentile interval.
    """
    evaluation = cfg.evaluation
    iterations = max(int(evaluation.strata_bootstrap_iterations), 1)
    confidence = float(evaluation.bootstrap_confidence)
    rng = np.random.default_rng(int(evaluation.bootstrap_seed) + 1)
    n_images = match.n_images
    result: dict[str, list[dict[str, float]]] = {}
    for kind, bins in (
        ("brightness", evaluation.brightness_bins),
        ("size", evaluation.size_bins),
    ):
        rows = stratified_scores(match, kind, bins)
        samples = [np.full(iterations, np.nan, dtype=np.float64) for _ in rows]
        for iteration in range(iterations):
            sample = rng.integers(0, n_images, size=n_images)
            weights = np.bincount(sample, minlength=n_images).astype(np.float64)
            for index, row in enumerate(stratified_scores(match, kind, bins, weights=weights)):
                samples[index][iteration] = row["map50"]
        for row, values in zip(rows, samples):
            low, high = percentile_of_replicates(values, confidence)
            row["map50_low"] = low
            row["map50_high"] = high
            # How many resamples could not score this bin at all, so a thin interval
            # says so instead of looking like a precise one.
            row["resamples"] = int(iterations)
            row["empty_resamples"] = int(np.count_nonzero(~np.isfinite(values)))
            if row["empty_resamples"]:
                logger.info(
                    "%s bin %.2f-%.2f: %d of %d resamples emptied it; interval from %d",
                    kind,
                    row["lower"],
                    row["upper"],
                    row["empty_resamples"],
                    iterations,
                    iterations - row["empty_resamples"],
                )
        result[kind] = rows
    logger.info("strata bootstrap: %d resamples per bin", iterations)
    return result


#: Widest gap the end-to-end cross-check may show. The metric check compares two scorers on the
#: same detections and is held to ``evaluation.cross_check_tolerance`` (0.005); this one runs
#: Ultralytics' own loader and validator over the labels on disk, so it also carries loader and
#: NMS-convention differences. Beyond this the two are not measuring the same task at all.
END_TO_END_TOLERANCE = 0.10


def _cross_check(
    model: Any,
    cfg: Config,
    data_yaml: Path,
    device: str,
    logger: logging.Logger,
    run_dir: Path,
    records: Sequence[ImageRecord],
    own_per_class: dict[str, float],
    own_map50: float,
    own_map50_95: float,
) -> dict[str, Any]:
    """Compare this run's mAP with Ultralytics', holding the detections fixed.

    One number from ``model.val`` cannot say which of three things moved: the
    metric, the loader, or the NMS convention. So the comparison is made twice.

    * **Metric check.** The run's own detections are re-scored with Ultralytics'
      matcher and AP code (:func:`src.crosscheck.score_with_ultralytics`).
      Detections held fixed, so a difference is a difference in the metric. This
      is the check the verdict rests on.
    * **End-to-end check.** ``model.val`` runs with its ``multi_label`` NMS
      pinned to the single-label convention ``model.predict`` uses, so the labels
      on disk, the data yaml and the image loader are still exercised without
      that convention's offset (about 0.024 mAP@0.5 on ExDark at conf 0.001).

    Both numbers, the settings behind them and the per-class breakdown are
    recorded, so a later disagreement can be localised instead of investigated.

    What the two do not check is the ground truth. Both sides score the same
    ``ImageRecord`` objects, so a box convention read wrong or a class mapped to the
    wrong COCO index passes both and passes them identically: they agree because they
    are looking at the same labels. The labels are validated elsewhere, by
    :func:`src.data.verify.verify_labels_against_official` and by comparing the parsed
    boxes with another copy of the same annotations; see :mod:`src.crosscheck`.

    Returns:
        The ``cross_check`` block written into ``results.json``.
    """
    tolerance = float(cfg.evaluation.cross_check_tolerance)
    max_det = int(getattr(cfg.baseline, "max_det", MAX_DETECTIONS))
    classes = list(EXDARK_TO_COCO_ID.values())

    metric = score_with_ultralytics(records, classes, COCO_IOU_THRESHOLDS)
    metric_difference = abs(metric["map50"] - own_map50)
    metric_difference_95 = abs(metric["map50_95"] - own_map50_95)
    logger.info(
        "cross-check (metric, same detections): own mAP@0.5 %.5f vs Ultralytics' metric "
        "%.5f (difference %.6f, tolerance %.3f)",
        own_map50,
        metric["map50"],
        metric_difference,
        tolerance,
    )
    if metric_difference > tolerance or metric_difference_95 > tolerance:
        # The configured tolerance is the limit, not a warning level. Warning up to 0.10 and
        # failing only beyond it put the loosest gate on the most load-bearing number in the
        # project: these are the baseline rows every delta is measured against, while a restored
        # row's own cross-check failed at the configured 0.005. Same detections, same matcher,
        # so a gap here is the metric, and the metric is what the thesis quotes.
        raise RuntimeError(
            f"this run's own mAP disagrees with Ultralytics' metric on the very same "
            f"detections by {metric_difference:.6f} (mAP@0.5, own {own_map50:.4f} against "
            f"{metric['map50']:.4f}) and {metric_difference_95:.6f} (mAP@0.5:0.95), above the "
            f"{tolerance:.3f} tolerance. The metric itself is wrong; fix it before trusting any "
            "number in this run."
        )

    with multi_label_nms() as nms_patched:
        if nms_patched:
            logger.info(
                "cross-check (end to end): Ultralytics' validator runs with "
                "multi_label=False for this pass, the same single-label NMS that "
                "model.predict uses; a stock model.val would read higher"
            )
        else:
            logger.warning(
                "cross-check (end to end): the validator's multi_label NMS could not be "
                "pinned, so the end-to-end number uses Ultralytics' default convention "
                "and is not comparable to this run's mAP"
            )
        results = model.val(
            data=str(data_yaml),
            split=cfg.baseline.split,
            imgsz=cfg.baseline.imgsz,
            conf=cfg.baseline.conf,
            iou=cfg.baseline.iou,
            batch=cfg.baseline.batch,
            device=device,
            workers=cfg.num_workers,
            plots=False,
            verbose=False,
            max_det=max_det,
            project=str(run_dir / "ultralytics"),
            name="cross_check",
            exist_ok=True,
        )
    evaluator_map50 = float(results.box.map50)
    evaluator_map50_95 = float(results.box.map)
    difference = abs(evaluator_map50 - own_map50)
    logger.info(
        "cross-check (end to end): own mAP@0.5 %.5f vs Ultralytics %.5f "
        "(difference %.5f, tolerance %.3f)",
        own_map50,
        evaluator_map50,
        difference,
        tolerance,
    )
    if nms_patched and difference > END_TO_END_TOLERANCE:
        # The end-to-end comparison is allowed a wider limit than the metric check, and the
        # reason is the comparison, not the tolerance: it runs Ultralytics' own loader and
        # validator over the labels on disk, so it carries differences the metric check cannot
        # see. A gap above this limit is not a loader difference either, and the number is
        # worthless.
        raise RuntimeError(
            f"the run's own mAP@0.5 ({own_map50:.4f}) disagrees with Ultralytics "
            f"({evaluator_map50:.4f}) by {difference:.4f}, above the {END_TO_END_TOLERANCE:.2f} "
            "end-to-end limit. The two are not scoring the same task; fix the evaluation "
            "before trusting any number in this run."
        )
    if nms_patched and difference > tolerance:
        logger.warning(
            "own mAP@0.5 differs from Ultralytics by %.4f, above the %.3f tolerance, "
            "with the same NMS convention on both sides; check the loader and the "
            "image transform",
            difference,
            tolerance,
        )

    reference = ultralytics_per_class(results)
    return {
        "ultralytics_map50": round(evaluator_map50, 5),
        "ultralytics_map50_95": round(evaluator_map50_95, 5),
        "own_map50": round(own_map50, 5),
        "own_map50_95": round(own_map50_95, 5),
        "difference": round(difference, 5),
        "difference_95": round(abs(evaluator_map50_95 - own_map50_95), 5),
        "tolerance": tolerance,
        "within_tolerance": (difference <= tolerance) if nms_patched else None,
        "metric_check": {
            "map50": round(metric["map50"], 5),
            "map50_95": round(metric["map50_95"], 5),
            "difference": round(metric_difference, 6),
            "difference_95": round(metric_difference_95, 6),
            "within_tolerance": metric_difference <= tolerance,
            "classes_scored": metric["classes_scored"],
            "per_class": {
                name: {
                    "coco_id": EXDARK_TO_COCO_ID[name],
                    "own_ap50": round(own_per_class.get(name, float("nan")), 5),
                    "ultralytics_ap50": round(metric["per_class"][EXDARK_TO_COCO_ID[name]][0], 5),
                    "difference": round(
                        metric["per_class"][EXDARK_TO_COCO_ID[name]][0]
                        - own_per_class.get(name, float("nan")),
                        6,
                    ),
                }
                for name in EXDARK_CLASSES
                if EXDARK_TO_COCO_ID[name] in metric["per_class"]
            },
        },
        "settings": {
            "conf": float(cfg.baseline.conf),
            "iou": float(cfg.baseline.iou),
            "max_det": max_det,
            "imgsz": int(cfg.baseline.imgsz),
            "multi_label_predict": False,
            "multi_label_ultralytics": False if nms_patched else True,
            "nms_patched": nms_patched,
        },
        "ultralytics_per_class": reference["per_class"],
        "ultralytics_ap_class_index": reference["classes_scored"],
        "per_class_difference": per_class_difference(own_per_class, reference["per_class"]),
    }


def score_records(
    records: Sequence[ImageRecord],
    *,
    spec: ModelSpec,
    label: str,
    stem: str,
    model: Any,
    cfg: Config,
    gt: GroundTruthIndex,
    logger: logging.Logger,
    run_dir: Path,
    speed: dict[str, float] | None = None,
) -> VariantResult:
    """Match, bootstrap and stratify predictions that were already collected.

    This is the half of :func:`_score_variant` that never touches the detector:
    matching, mAP, the bootstrap interval, the strata, the per-class AP and the
    figures. It is a separate function so that Stage 3 can collect predictions in
    resumable chunks and still have them scored by this exact code - which is what
    makes a row measured on restored frames comparable to a row measured on raw
    ones, rather than merely similar.

    Args:
        records: One :class:`ImageRecord` per image, in a fixed order.
        spec: The detector's configured name, role and weights, for the row.
        label: The value of the ``preprocessing`` column: what was done to the
            frame before detection (``none``, ``gamma(0.6)``, ``ae(seed=0)``).
        stem: Prefix for this row's figure files.
        model: The loaded detector, read for its parameter and FLOP counts.
        cfg: Effective configuration.
        gt: The ground-truth index the records were built from.
        logger: Logger.
        run_dir: Run directory; figures go into its ``figures/`` subdirectory.
        speed: Per-image detector timings, when the caller measured them.

    Returns:
        The row: mAP with its interval, per-class AP, strata, speed and figures.
    """
    speed = dict(speed or {})
    match = match_predictions(
        records,
        list(EXDARK_TO_COCO_ID.values()),
        COCO_IOU_THRESHOLDS,
        size_bins=cfg.evaluation.size_bins,
        brightness_bins=cfg.evaluation.brightness_bins,
    )
    point = score_dataset(match)
    # The two numbers a table quotes, over the classes with ground truth. A class nobody
    # annotated has no AP, and averaging its zero in reported a different quantity from the
    # mAP COCO and Ultralytics report (and from the one the cross-check compares against).
    map50 = dataset_map(point, match, 0)
    map50_95 = dataset_map(point, match, 1)
    samples = _bootstrap(match, cfg, logger)
    confidence = float(cfg.evaluation.bootstrap_confidence)

    classes: list[ClassResult] = []
    for position, name in enumerate(EXDARK_CLASSES):
        coco_id = EXDARK_TO_COCO_ID[name]
        ap50_low, ap50_high = percentile_of_replicates(samples["ap50"][:, position], confidence)
        ap95_low, ap95_high = percentile_of_replicates(samples["ap50_95"][:, position], confidence)
        precision_low, precision_high = percentile_of_replicates(samples["precision"][:, position], confidence)
        recall_low, recall_high = percentile_of_replicates(samples["recall"][:, position], confidence)
        ap50, ap50_95 = point[coco_id]
        precision, recall, _ = precision_recall_at_best_f1(match, coco_id, 0)
        classes.append(
            ClassResult(
                exdark_class=name,
                coco_class=EXDARK_TO_COCO[name],
                coco_id=coco_id,
                instances=match.n_ground_truth[coco_id],
                ap50=ap50,
                ap50_95=ap50_95,
                precision=precision,
                recall=recall,
                ap50_low=ap50_low,
                ap50_high=ap50_high,
                ap50_95_low=ap95_low,
                ap50_95_high=ap95_high,
                precision_low=precision_low,
                precision_high=precision_high,
                recall_low=recall_low,
                recall_high=recall_high,
            )
        )

    # One mAP per resample: the mean over the classes with ground truth inside each
    # iteration, so the interval describes the headline number itself rather than a class
    # average, and a resample that emptied a rare class drops it instead of scoring it zero.
    present = [
        position for position, cls in enumerate(match.classes) if match.n_ground_truth[cls] > 0
    ]
    mean_ap50 = _row_means(samples["ap50"], present)
    mean_ap50_95 = _row_means(samples["ap50_95"], present)
    map50_low, map50_high = percentile_of_replicates(mean_ap50, confidence)
    map95_low, map95_high = percentile_of_replicates(mean_ap50_95, confidence)

    strata = _bootstrap_strata(match, cfg, logger)

    figures_dir = run_dir / "figures"
    figures: dict[str, str] = {}
    curves = {
        name: confidence_curves(match, EXDARK_TO_COCO_ID[name]) for name in EXDARK_CLASSES
    }
    for key, path in plot_confidence_curves(curves, figures_dir, stem=f"fig_curves_{stem}").items():
        figures[f"curves_{key}"] = str(path)
    matrix = confusion_matrix(
        records,
        list(EXDARK_TO_COCO_ID.values()),
        iou_threshold=0.5,
        confidence=float(cfg.evaluation.confusion_confidence),
    )
    for key, path in plot_confusion_matrices(
        matrix, EXDARK_CLASSES, figures_dir, stem=f"fig_confusion_{stem}"
    ).items():
        figures[f"confusion_{key}"] = str(path)

    parameters, gflops = _model_size(model, cfg.baseline.imgsz)
    # Which head actually ran. YOLO26 ships an end-to-end, NMS-free head, but the
    # released weights load with end2end=False, so the one-to-many head plus NMS is
    # what produces these numbers. Recording it beats leaving a reader to assume.
    inner = getattr(model, "model", None)
    end2end = bool(getattr(inner, "end2end", False))
    head = {
        "end2end": end2end,
        "nms": not end2end,
        "head": "one-to-one (end-to-end, no NMS)" if end2end else "one-to-many + NMS",
        "imgsz": int(cfg.baseline.imgsz),
        "conf": float(cfg.baseline.conf),
        "iou": float(cfg.baseline.iou),
        "max_det": int(getattr(cfg.baseline, "max_det", MAX_DETECTIONS)),
    }
    logger.info(
        "%s: %s head (end2end=%s), max_det %d",
        spec.name,
        head["head"],
        end2end,
        head["max_det"],
    )
    logger.info(
        "%s on %s: mAP@0.5 %.4f [%.4f, %.4f], mAP@0.5:0.95 %.4f [%.4f, %.4f], %.1f ms/image",
        spec.name,
        label,
        map50,
        map50_low,
        map50_high,
        map50_95,
        map95_low,
        map95_high,
        speed.get("inference", float("nan")),
    )

    return VariantResult(
        model=spec.name,
        role=spec.role,
        weights=spec.weights,
        preprocessing=label,
        parameters=parameters,
        gflops=gflops,
        images=len(records),
        instances=gt.instances,
        map50=map50,
        map50_95=map50_95,
        map50_low=map50_low,
        map50_high=map50_high,
        map50_95_low=map95_low,
        map50_95_high=map95_high,
        classes=classes,
        strata=strata,
        speed=speed,
        head=head,
        figures=figures,
    )


def _score_variant(
    spec: ModelSpec,
    preprocess: PreprocessSpec,
    model: Any,
    cfg: Config,
    gt: GroundTruthIndex,
    device: str,
    logger: logging.Logger,
    run_dir: Path,
) -> tuple[VariantResult, list[ImageRecord]]:
    """Predict, match, bootstrap and stratify one model on one variant.

    Returns:
        The variant's results and the per-image records it was scored from. The
        records come back so the cross-check can re-score the very same
        detections with Ultralytics' metric instead of only comparing totals.
    """
    records, speed = _predict_records(model, cfg, gt, preprocess, device, logger)
    result = score_records(
        records,
        spec=spec,
        label=describe(preprocess),
        stem=f"{spec.name}_{preprocess.name}",
        model=model,
        cfg=cfg,
        gt=gt,
        logger=logger,
        run_dir=run_dir,
        speed=speed,
    )
    result.weights_sha256, result.weights_digest_source = detector_weights_digest(
        spec.weights, model
    )
    return result, records


def _plot_per_class(results: Sequence[VariantResult], out_path: Path) -> Path:
    """AP@0.5 per class for the unprocessed baseline, with its interval."""
    apply_style()
    baseline = [result for result in results if result.preprocessing == "none"] or list(results)
    names = [entry.exdark_class for entry in baseline[0].classes]
    positions = np.arange(len(names))
    width = 0.8 / max(len(baseline), 1)

    figure, axes = plt.subplots(figsize=(10, 4.6))
    for offset, result in enumerate(baseline):
        values = [entry.ap50 for entry in result.classes]
        errors = np.asarray(
            [
                [entry.ap50 - entry.ap50_low for entry in result.classes],
                [entry.ap50_high - entry.ap50 for entry in result.classes],
            ]
        )
        axes.bar(
            positions + offset * width,
            values,
            width=width,
            label=result.model,
            yerr=errors,
            capsize=2,
        )
    axes.set_xticks(positions + width * (len(baseline) - 1) / 2)
    axes.set_xticklabels(names, rotation=45, ha="right")
    axes.set_ylabel("AP@0.5")
    axes.set_ylim(0, 1.05)
    axes.set_title("Frozen COCO detector on raw ExDark, AP@0.5 per class (95% interval)")
    axes.legend(fontsize=8)
    figure.tight_layout()
    return save_figure(figure, out_path)


def _fixed(value: float, places: int = 3) -> str:
    """A number as the report prints it, rounded the way a reader of the stored value rounds.

    ``f"{0.6715:.3f}"`` gives ``0.671``, because the float nearest 0.6715 sits a hair below the
    decimal half-way point and Python's format rounds half-to-even on that binary value. A reader
    of the stored ``0.6715`` rounds it to ``0.672``, and the archived 12 December summary printed
    ``0.672`` for exactly that cell (yolo11s on none, ``people``, recall low). A report whose
    printed digits cannot be reproduced from its own records is not checkable, so every decimal
    this module prints goes through here and rounds half-up on the decimal value.
    """
    quantum = Decimal(1).scaleb(-places)
    return str(Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP))


def round_half_up(value: float, places: int = 3) -> float:
    """``value`` rounded half-up on its decimal representation, as a float.

    The numeric twin of :func:`_fixed`, for the code that has to agree with what a report prints
    rather than print it: ``scripts/make_claim_index.py`` resolves a printed token against a field
    by rounding the field to the token's precision, and it has to round the same way the report
    did or a boundary value reads as a number the artifacts do not contain.
    """
    quantum = Decimal(1).scaleb(-places)
    return float(Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP))


def _interval_cell(
    value: float, low: float, high: float, *, unmeasured: str = "n/a (no ground truth)"
) -> str:
    """One per-class table cell: the value with its interval, or why there is no value.

    A class the ground truth does not annotate has no AP, and no precision or recall either.
    Printing 0.000 for it read as a class the detector scored zero on, which is a claim about
    the detector that the data does not support; printing ``nan`` for the precision and recall
    columns read as nothing at all, which is why every unmeasured cell says why it is empty.
    """
    if not np.isfinite(value):
        return unmeasured
    return f"{_fixed(value)} [{_fixed(low)}, {_fixed(high)}]"


def _count_cell(value: float, low: float, high: float, *, instances: int) -> str:
    """One precision or recall cell: the value with its interval, or why there is none.

    A class the ground truth does not annotate has no precision and no recall, and unlike AP
    the evaluator returns a number for them rather than a NaN: recall divides by
    ``max(n_gt, 1)`` and precision by ``max(tp + fp, eps)``, so both come back ``0.0``. Printed
    as ``0.000 [0.000, 0.000]`` that reads as a class the detector missed every object in,
    which is a claim about the detector that the data does not support. The ground-truth count
    is the authority here, not the number.
    """
    if not instances:
        return "n/a (no ground truth)"
    return _interval_cell(value, low, high, unmeasured="n/a (no detections)")


def _markdown_summary(
    results: Sequence[VariantResult],
    cfg: Config,
    gt_instances: dict[str, int],
    bootstrap: dict[str, Any],
) -> str:
    """A markdown report ready to be pasted into a thesis draft."""
    confidence = int(round(float(cfg.evaluation.bootstrap_confidence) * 100))
    # The classes the split actually annotates: the sentence said "12 classes" whatever the
    # ground truth held, and a class with no annotated object has no AP to report.
    present_classes = sum(1 for value in gt_instances.values() if value)
    lines = [
        "# Stage 1 baseline: frozen COCO detector on raw ExDark",
        "",
        (
            f"Protocol A (frozen detector), ExDark `{cfg.baseline.split}` split, "
            f"{sum(gt_instances.values())} annotated objects over "
            f"{present_classes} class{'es' if present_classes != 1 else ''}, "
            f"imgsz {cfg.baseline.imgsz}, conf {cfg.baseline.conf}, NMS IoU {cfg.baseline.iou}."
        ),
        "",
        f"Intervals are {confidence}% percentile bootstrap over images "
        f"({bootstrap['iterations']} resamples, seed {bootstrap['seed']}).",
        "",
        "## Overall",
        "",
        (
            "| Model | Preprocessing | mAP@0.5 | mAP@0.5:0.95 | Params | GFLOPs | ms/img |\n"
            "| --- | --- | --- | --- | --- | --- | --- |"
        ),
    ]
    for result in results:
        params = f"{_fixed(result.parameters / 1e6, 2)} M" if result.parameters else "n/a"
        gflops = _fixed(result.gflops, 1) if result.gflops else "n/a"
        lines.append(
            f"| {result.model} | {result.preprocessing} | "
            f"{_fixed(result.map50, 4)} [{_fixed(result.map50_low, 4)}, {_fixed(result.map50_high, 4)}] | "
            f"{_fixed(result.map50_95, 4)} [{_fixed(result.map50_95_low, 4)}, "
            f"{_fixed(result.map50_95_high, 4)}] | "
            f"{params} | {gflops} | {_fixed(result.speed.get('inference', float('nan')), 1)} |"
        )

    lines += ["", "## Per class", ""]
    for result in results:
        lines += [
            f"### {result.model} on {result.preprocessing}",
            "",
            "| Class | Instances | Precision | Recall | AP@0.5 | AP@0.5:0.95 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for entry in result.classes:
            lines.append(
                f"| {entry.exdark_class} | {entry.instances} | "
                f"{_count_cell(entry.precision, entry.precision_low, entry.precision_high, instances=entry.instances)} | "
                f"{_count_cell(entry.recall, entry.recall_low, entry.recall_high, instances=entry.instances)} | "
                f"{_interval_cell(entry.ap50, entry.ap50_low, entry.ap50_high)} | "
                f"{_interval_cell(entry.ap50_95, entry.ap50_95_low, entry.ap50_95_high)} |"
            )
        lines.append("")

    models = list(dict.fromkeys(item.model for item in results))
    for kind, title in (("brightness", "By image brightness"), ("size", "By relative object size")):
        for model in models:
            # One table per model: a single table with a column per variant used to
            # keep only the first model's rows and drop the reference model silently.
            of_model = [item for item in results if item.model == model]
            if not any(kind in item.strata for item in of_model):
                continue
            lines += ["", f"## {title} - {model}", ""]
            variants = list(dict.fromkeys(item.preprocessing for item in of_model))
            header = "| Bin | Objects | " + " | ".join(f"{variant} mAP@0.5" for variant in variants) + " |"
            lines += [header, "|" + " --- |" * (len(variants) + 2)]
            first = of_model[0]
            for row in first.strata.get(kind, []):
                cells = []
                for variant in variants:
                    found = next(
                        (item for item in of_model if item.preprocessing == variant),
                        None,
                    )
                    if not found or kind not in found.strata:
                        cells.append("n/a")
                        continue
                    # The bins are a list of rows, one per bin, not a mapping: indexing it
                    # with the bin label raised TypeError on any run whose strata held a row,
                    # which is every run over a real split and no smoke run.
                    match = next(
                        (entry for entry in found.strata[kind] if entry.get("bin") == row["bin"]),
                        None,
                    )
                    if match is None:
                        cells.append("n/a")
                        continue
                    if match["map50"] != match["map50"]:
                        cells.append("n/a")
                    elif match.get("map50_low") != match.get("map50_low"):
                        empty = match.get("empty_resamples", 0)
                        total = match.get("resamples", 0)
                        cells.append(f"{match['map50']:.4f} (no interval: empty in {empty}/{total})")
                    else:
                        cells.append(f"{match['map50']:.4f}")
                lines.append(
                    f"| {row['lower']:.2f}-{row['upper']:.2f} | {int(row['objects'])} | "
                    + " | ".join(cells)
                    + " |"
                )

    lines += [
        "",
        "## Notes",
        "",
        "- A stratum scores only the objects in that bin: detections that matched an object",
        "  in another bin are ignored, and detections that matched nothing count as false",
        "  positives in the bin their own box falls in.",
        "- Latency is measured on the machine that produced this run and is not comparable",
        "  across machines.",
        "- The unprocessed variant is cross-checked against Ultralytics twice: its matcher and",
        "  AP code re-score this run's own detections, and model.val runs end to end with its",
        "  multi-label NMS pinned to the single-label convention model.predict uses. A stock",
        "  model.val scores every class hypothesis of a box, so it reads about 0.024 mAP@0.5",
        "  higher on ExDark at confidence 0.001; that is a convention, not a discrepancy, and",
        "  both numbers, the settings and the per-class breakdown are in each cross_check.",
    ]
    for result in results:
        check = result.cross_check or {}
        metric = check.get("metric_check") or {}
        if "difference" not in metric:
            continue
        lines.append(
            f"- {result.model} on {result.preprocessing}: own mAP@0.5 "
            f"{check.get('own_map50', float('nan')):.4f}, Ultralytics' metric on the same "
            f"detections {metric.get('map50', float('nan')):.4f} "
            f"(difference {float(metric['difference']):.5f}), end to end "
            f"{check.get('ultralytics_map50', float('nan')):.4f} "
            f"(difference {float(check.get('difference', float('nan'))):.5f})."
        )
    lines.append("")
    return "\n".join(lines)


def results_frame(results: Sequence[VariantResult]) -> "pd.DataFrame":
    """The ``results.csv`` frame for these variants: per-class rows, then the overall row.

    One function builds it, because two callers need the same thing and only one of
    them is the writer. ``write_results`` writes it; Stage 3's baseline reproduction
    compares a freshly measured row against the Stage 1 row field by field, and the
    comparison has to be given the same layout - the overall row alone would compare
    one line of a per-class table and pass on values it never looked at.
    """
    rows: list[dict[str, Any]] = []
    for result in results:
        for entry in result.classes:
            row = entry.as_row(result.model, result.role, result.preprocessing)
            row["level"] = "class"
            rows.append(row)
        rows.append(result.as_row())
    return pd.DataFrame(rows).reindex(columns=list(RESULT_COLUMNS))


def strata_frame(results: Sequence[VariantResult]) -> "pd.DataFrame":
    """The per-brightness and per-size rows of ``results_strata.csv``.

    One function builds them, for the same reason ``results_frame`` does: the
    baseline writer and Stage 3's row writer both need this table, and while the
    column names were spelled twice a column added to one copy left the other
    silently one column short.
    """
    rows: list[dict[str, Any]] = []
    for result in results:
        for kind, strata in result.strata.items():
            for entry in strata:
                rows.append(
                    {
                        "model": result.model,
                        "role": result.role,
                        "preprocessing": result.preprocessing,
                        "kind": kind,
                        "bin": entry["bin"],
                        "lower": entry["lower"],
                        "upper": entry["upper"],
                        "objects": entry["objects"],
                        "classes_present": entry["classes_present"],
                        "map50": round(entry["map50"], 5),
                        "map50_95": round(entry["map50_95"], 5),
                    }
                )
    return pd.DataFrame(rows)


def write_results(
    results: Sequence[VariantResult],
    cfg: Config,
    run_dir: Path,
    payload: dict[str, Any],
    gt_instances: dict[str, int],
) -> dict[str, str]:
    """Write the CSV, the JSON, the markdown summary and the figures."""
    frame = results_frame(results)
    csv_path = run_dir / "results.csv"
    write_frame_csv(frame, csv_path)

    strata_path = run_dir / "results_strata.csv"
    write_frame_csv(strata_frame(results), strata_path)

    figures_dir = run_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    variant_rows = [
        {
            "model": result.model,
            "variant": result.preprocessing,
            "map50": result.map50,
            "low": result.map50_low,
            "high": result.map50_high,
        }
        for result in results
    ]
    brightness_rows = [
        {
            "variant": result.preprocessing,
            "label": f"{row['lower']:.2f}-{row['upper']:.2f}",
            "map50": row["map50"],
            "low": row.get("map50_low"),
            "high": row.get("map50_high"),
        }
        for result in results
        for row in result.strata.get("brightness", [])
    ]
    size_rows = [
        {
            "variant": result.preprocessing,
            "label": f"{row['lower']:.2f}-{row['upper']:.2f}",
            "map50": row["map50"],
            "low": row.get("map50_low"),
            "high": row.get("map50_high"),
        }
        for result in results
        for row in result.strata.get("size", [])
    ]
    figure_paths = {
        "variants": plot_map_by_variant(variant_rows, figures_dir / "fig_map50_by_variant.png"),
        "per_class": _plot_per_class(results, figures_dir / "fig_ap50_per_class.png"),
        "brightness": plot_map_by_brightness(
            brightness_rows, figures_dir / "fig_map50_by_brightness.png"
        ),
        "pipeline": plot_pipeline_diagram(figures_dir / "fig_pipeline.png"),
        "size": plot_map_by_brightness(
            size_rows,
            figures_dir / "fig_map50_by_size.png",
            x_label="relative object size bin",
            title="mAP by object size, per preprocessing",
        ),
    }
    figure_paths = {name: path for name, path in figure_paths.items() if path is not None}

    bootstrap = payload["bootstrap"]
    write_text(
        run_dir / "summary.md",
        _markdown_summary(results, cfg, gt_instances, bootstrap),
    )

    payload["outputs"] = {
        "results_csv": str(csv_path),
        "results_strata_csv": str(strata_path),
        "results_json": str(run_dir / "results.json"),
        "summary_md": str(run_dir / "summary.md"),
        "figures": {name: str(path) for name, path in figure_paths.items()},
    }
    write_json(run_dir / "results.json", payload)
    return payload["outputs"]


def evaluate_baseline(
    cfg: Config,
    logger: logging.Logger,
    run_dir: Path,
    *,
    models: Sequence[str] | None = None,
    variants: Sequence[str] | None = None,
    device: str | None = None,
    force_dataset: bool = False,
    cross_check: bool = True,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate every configured model on every preprocessing variant.

    Args:
        cfg: Effective configuration.
        logger: Logger.
        run_dir: Directory for this run's outputs.
        models: Optional subset of model names to evaluate.
        variants: Optional subset of preprocessing names to evaluate.
        device: Device override; defaults to ``cfg.device``.
        force_dataset: Rebuild the COCO-space dataset even if it exists.
        cross_check: Compare the unprocessed variant with Ultralytics' evaluator.
        provenance: The git and pip record; when omitted it is collected here, so a
            direct call (a test, a notebook) still writes ``git.json`` and
            ``pip-freeze.txt``.

    Returns:
        The results dictionary, also written to ``results.json``.

    Raises:
        RuntimeError: when no GPU is available and CUDA was requested, when a
            model's class vocabulary is not COCO-80, when a variant is unknown, or
            when the run's own mAP disagrees with Ultralytics too much.
    """
    seed_everything(cfg.seed)
    torch_device = resolve_device(device or cfg.device, logger)
    environment = log_environment(logger, torch_device)
    validate_specs(cfg.evaluation.preprocessing)
    if provenance is None:
        provenance = record_provenance(cfg.project_root, run_dir, logger)

    dataset_report = build_coco_space_dataset(cfg, logger, force=force_dataset)
    data_yaml = Path(dataset_report["data_yaml"])

    counts = count_boxes_per_class(
        cfg.paths.exdark_coco / "labels" / cfg.baseline.split, len(COCO80_NAMES)
    )
    gt_instances = {name: counts[EXDARK_TO_COCO_ID[name]] for name in EXDARK_CLASSES}
    if sum(gt_instances.values()) == 0:
        raise RuntimeError(
            f"no ground-truth boxes found for the {cfg.baseline.split} split in "
            f"{cfg.paths.exdark_coco}; rebuild the dataset with scripts/convert_labels.py"
        )
    log_mapping(logger, "ground truth on the test split", gt_instances)

    selected_models = [
        spec for spec in cfg.baseline.models if not models or spec.name in set(models)
    ]
    if not selected_models:
        raise RuntimeError(
            f"none of the requested models {list(models or [])} is configured; "
            f"available: {[spec.name for spec in cfg.baseline.models]}"
        )

    requested = set(variants or cfg.evaluation.variant_names)
    unknown = requested - set(cfg.evaluation.variant_names)
    if unknown:
        raise RuntimeError(
            f"unknown preprocessing variant(s) {sorted(unknown)}; "
            f"configured: {list(cfg.evaluation.variant_names)}"
        )
    selected_variants = [spec for spec in cfg.evaluation.preprocessing if spec.name in requested]

    gt = build_ground_truth(cfg, logger)

    results: list[VariantResult] = []
    for model_spec in selected_models:
        model = _load_model(model_spec.weights)
        check_coco_names(model.names)
        for preprocess in selected_variants:
            logger.info("=== %s on %s ===", model_spec.name, describe(preprocess))
            result, records = _score_variant(
                model_spec, preprocess, model, cfg, gt, str(torch_device), logger, run_dir
            )
            if cross_check and preprocess.name == "none":
                result.cross_check = _cross_check(
                    model,
                    cfg,
                    data_yaml,
                    str(torch_device),
                    logger,
                    run_dir,
                    records,
                    {entry.exdark_class: entry.ap50 for entry in result.classes},
                    result.map50,
                    result.map50_95,
                )
            results.append(result)

    bootstrap = {
        "iterations": int(cfg.evaluation.bootstrap_iterations),
        "confidence": float(cfg.evaluation.bootstrap_confidence),
        "seed": int(cfg.evaluation.bootstrap_seed),
        "unit": "image",
    }
    payload: dict[str, Any] = {
        "stage": "stage1-baseline",
        "protocol": "A: frozen COCO-pretrained detector on raw ExDark, no training",
        "dataset": {
            "name": "ExDark",
            "split": cfg.baseline.split,
            "images": len(gt.image_paths),
            "instances": gt.instances,
            "instances_per_class": gt_instances,
            "mean_luminance": round(float(np.mean(gt.brightness)), 5),
            "data_yaml": str(data_yaml),
        },
        "settings": {
            "imgsz": cfg.baseline.imgsz,
            "conf": cfg.baseline.conf,
            "iou": cfg.baseline.iou,
            "max_detections": int(getattr(cfg.baseline, "max_det", MAX_DETECTIONS)),
            "device": str(torch_device),
            "preprocessing": [describe(spec) for spec in selected_variants],
            "brightness_bins": list(cfg.evaluation.brightness_bins),
            "size_bins": list(cfg.evaluation.size_bins),
        },
        "bootstrap": bootstrap,
        "environment": environment,
        "provenance": provenance,
        "models": [result.as_dict() for result in results],
    }
    payload["outputs"] = write_results(results, cfg, run_dir, payload, gt_instances)
    write_json(run_dir / "results.json", payload)
    return payload
