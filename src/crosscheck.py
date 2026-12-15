"""The cross-check against Ultralytics' evaluator, in two separate pieces.

A single number from Ultralytics' ``model.val`` mixes three things: the metric,
the loader and the NMS convention. When it disagrees with this project there is no
way to tell which of the three moved, so the comparison is split:

``score_with_ultralytics``
    Feeds the project's own per-image detections through Ultralytics' matcher
    (``_match_iou``) and its AP code (``ap_per_class``). The detections are held
    fixed, so a difference here is a difference in the metric itself: matching,
    interpolation, class averaging. This is the check that has to agree to
    rounding, and it is the one the run's verdict rests on.

``multi_label_nms``
    Pins the one Ultralytics convention that silently changes the detections.
    ``model.predict`` keeps a single class per box (``multi_label=False``, the
    default of ``non_max_suppression``), while
    ``DetectionValidator.postprocess`` asks for ``multi_label=True``, which turns
    every (box, class) pair above the confidence threshold into its own
    detection. At conf 0.001 on ExDark that is worth about 0.024 mAP@0.5, which
    is larger than the tolerance this project sets, so the end-to-end comparison
    runs the validator under ``multi_label=False`` and records that it did.

The end-to-end ``model.val`` pass is still worth keeping: it is the only check
that exercises the labels on disk, the data yaml and the image loader. It is just
not allowed to be the only evidence.

What neither half checks
    The ground truth. Both halves score the same ``ImageRecord`` objects, so a box
    convention read wrong (corners taken for width and height, a half-pixel shift) or a
    class mapped to the wrong COCO index passes both, and passes them identically: the
    two scorers agree because they are looking at the same labels. Measured on a
    deliberately corrupted ground truth, the difference between the two is exactly 0.0
    while mAP moves by up to 0.083, so the gate cannot see it. What validates the labels
    is elsewhere: :func:`src.data.verify.verify_labels_against_official`, which
    re-derives every box from the authors' own files, and the comparison of the parsed
    boxes against another copy of the same annotations. A methods section should describe
    this module as the check it is - of the metric, and of the loader and the frame
    geometry end to end - and not as evidence that the labels are right.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Sequence

import numpy as np

from src.constants import EXDARK_CLASSES, EXDARK_TO_COCO, EXDARK_TO_COCO_ID
from src.metrics import COCO_IOU_THRESHOLDS, ImageRecord, iou_matrix

__all__ = [
    "multi_label_nms",
    "score_with_ultralytics",
    "ultralytics_per_class",
]


def _metric_functions() -> tuple[Any, Any]:
    """Import the two Ultralytics functions this module wraps.

    Raises:
        RuntimeError: when Ultralytics is not installed, with the same message the
            evaluator uses elsewhere.
    """
    try:
        from ultralytics.utils.metrics import _match_iou, ap_per_class
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        raise RuntimeError(
            "ultralytics is not installed. Activate the project virtual environment "
            "and run 'pip install -r requirements.txt'."
        ) from exc
    return _match_iou, ap_per_class


def score_with_ultralytics(
    records: Sequence[ImageRecord],
    classes: Sequence[int] = tuple(EXDARK_TO_COCO_ID.values()),
    thresholds: Sequence[float] = COCO_IOU_THRESHOLDS,
) -> dict[str, Any]:
    """Score this project's detections with Ultralytics' matcher and AP code.

    The detections are the ones the run already produced, so the only thing under
    test is the metric. Predictions are visited per image in descending
    confidence, the way both evaluators expect, and matched per class, which is
    what Ultralytics does by zeroing the IoU of a class mismatch.

    Args:
        records: One :class:`~src.metrics.ImageRecord` per image.
        classes: Class ids the run scored, in reporting order.
        thresholds: IoU thresholds, defaulting to the ten COCO ones.

    Returns:
        ``{"per_class": {class_id: (ap50, ap50_95)}, "map50": float,
        "map50_95": float, "classes_scored": [class_id, ...]}``. The means cover
        exactly the classes Ultralytics scored, which is the set present in the
        ground truth.

    Raises:
        RuntimeError: when the installed Ultralytics returns something other than
            the expected ``ap_per_class`` tuple, so a version change fails loudly
            instead of quietly comparing the wrong array.
    """
    match_iou, ap_per_class = _metric_functions()
    thresholds_array = np.asarray(sorted(thresholds), dtype=np.float64)

    tp_chunks: list[np.ndarray] = []
    conf_chunks: list[np.ndarray] = []
    pred_chunks: list[np.ndarray] = []
    target_chunks: list[np.ndarray] = []
    for record in records:
        order = np.argsort(-record.pred_scores, kind="stable")
        pred_boxes = record.pred_boxes[order]
        pred_classes = record.pred_classes[order]
        pred_scores = record.pred_scores[order]
        target_chunks.append(record.gt_classes.astype(np.float64))
        conf_chunks.append(pred_scores)
        pred_chunks.append(pred_classes.astype(np.float64))
        if len(pred_boxes) == 0 or len(record.gt_boxes) == 0:
            tp_chunks.append(np.zeros((len(pred_boxes), len(thresholds_array)), dtype=bool))
            continue
        iou = iou_matrix(record.gt_boxes, pred_boxes)
        iou = iou * (record.gt_classes[:, None] == pred_classes[None, :])
        tp_chunks.append(match_iou(iou, thresholds_array))

    tp = _concat(tp_chunks, (0, len(thresholds_array)), dtype=bool)
    conf = _concat(conf_chunks, (0,), dtype=np.float64)
    pred_cls = _concat(pred_chunks, (0,), dtype=np.float64)
    target_cls = _concat(target_chunks, (0,), dtype=np.float64)

    result = ap_per_class(tp, conf, pred_cls, target_cls)
    ap, scored = result[5], result[6]
    ap = np.asarray(ap, dtype=np.float64)
    scored = np.asarray(scored)
    if ap.ndim != 2 or scored.ndim != 1 or ap.shape[0] != scored.size:
        raise RuntimeError(
            "Ultralytics' ap_per_class returned an unexpected shape "
            f"(ap {ap.shape}, classes {scored.shape}); the cross-check needs its "
            "per-class AP as the sixth value. Check the installed version."
        )

    index_50 = int(np.argmin(np.abs(thresholds_array - 0.5)))
    per_class = {int(cls): (float(ap[row, index_50]), float(ap[row].mean())) for row, cls in enumerate(scored)}
    if not per_class:
        return {"per_class": {}, "map50": float("nan"), "map50_95": float("nan"), "classes_scored": []}
    return {
        "per_class": per_class,
        "map50": float(np.mean([value[0] for value in per_class.values()])),
        "map50_95": float(np.mean([value[1] for value in per_class.values()])),
        "classes_scored": sorted(per_class),
    }


@contextmanager
def multi_label_nms(enabled: bool = True) -> Iterator[bool]:
    """Run Ultralytics' detection validator with ``multi_label=False``.

    ``model.predict`` and ``model.val`` disagree by default: the validator's
    ``postprocess`` passes ``multi_label=True``, so one box can be scored under
    several classes and mAP comes out higher. This pins the validator to the
    predictor's convention for the duration of the block and restores it after.

    Args:
        enabled: Set to False to leave the validator untouched, for a machine
            where the patch cannot be applied.

    Yields:
        Whether the patch is in force. A caller that records the value can tell a
        convention-matched comparison from a stock Ultralytics one.
    """
    if not enabled:
        yield False
        return

    try:
        from ultralytics.models.yolo.detect.val import DetectionValidator
        from ultralytics.utils import nms

        original = DetectionValidator.postprocess
    except (ImportError, AttributeError):
        # A future Ultralytics that moves or renames the hook: say so through the
        # yielded flag rather than failing a whole evaluation run over a diagnostic.
        yield False
        return

    def postprocess(self: Any, preds: Any) -> list[dict[str, Any]]:
        """NMS with one class per box, matching what ``model.predict`` returns."""
        outputs = nms.non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            classes=None if self.args.single_cls and self.nc == 1 else self.args.classes,
            nc=0 if self.args.task == "detect" else self.nc,
            multi_label=False,
            agnostic=self.args.single_cls or self.args.agnostic_nms,
            max_det=self.args.max_det,
            end2end=getattr(self, "end2end", False),
            rotated=self.args.task == "obb",
        )
        return [{"bboxes": x[:, :4], "conf": x[:, 4], "cls": x[:, 5], "extra": x[:, 6:]} for x in outputs]

    DetectionValidator.postprocess = postprocess
    try:
        yield True
    finally:
        DetectionValidator.postprocess = original


def ultralytics_per_class(results: Any) -> dict[str, Any]:
    """Read the per-class AP out of a completed ``model.val`` run.

    Recorded next to the aggregate so a later disagreement can be traced to the
    classes that moved instead of needing a fresh investigation.

    Args:
        results: The object ``model.val`` returned.

    Returns:
        ``{"classes_scored": [coco_id, ...], "per_class": {exdark_name: {...}}}``,
        with only the twelve ExDark classes, each carrying its COCO id and both
        AP numbers. Empty when the validator scored nothing.
    """
    index = [int(value) for value in np.atleast_1d(results.box.ap_class_index)]
    ap50 = np.atleast_1d(np.asarray(results.box.ap50, dtype=np.float64))
    ap = np.atleast_1d(np.asarray(results.box.ap, dtype=np.float64))
    by_id = {coco_id: name for name, coco_id in EXDARK_TO_COCO_ID.items()}
    per_class: dict[str, Any] = {}
    for position, coco_id in enumerate(index):
        name = by_id.get(coco_id)
        if name is None or position >= len(ap50):
            continue
        per_class[name] = {
            "coco_class": EXDARK_TO_COCO[name],
            "coco_id": coco_id,
            "ap50": round(float(ap50[position]), 5),
            "ap50_95": round(float(ap[position]), 5),
        }
    return {"classes_scored": index, "per_class": dict(sorted(per_class.items()))}


def per_class_difference(
    own: dict[str, float],
    reference: dict[str, Any],
) -> dict[str, float]:
    """``reference - own`` per ExDark class, rounded, for localising a gap.

    Args:
        own: ``{exdark_name: ap50}`` from this project's metric.
        reference: The ``per_class`` mapping returned by
            :func:`ultralytics_per_class`.

    Returns:
        ``{exdark_name: difference}`` for the classes present in both.
    """
    out: dict[str, float] = {}
    for name in EXDARK_CLASSES:
        if name in own and name in reference:
            out[name] = round(float(reference[name]["ap50"]) - float(own[name]), 5)
    return out


def _concat(chunks: Sequence[np.ndarray], shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    """Concatenate arrays, returning an empty array of ``shape`` when there are none."""
    if not chunks:
        return np.zeros(shape, dtype=dtype)
    return np.concatenate(chunks)
