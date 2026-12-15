"""Detection scoring that keeps the per-image records the mAP throws away.

Ultralytics reports one number per class. That is enough for a headline, but it
cannot answer the two questions this thesis needs:

* how uncertain is that number (a bootstrap confidence interval over images), and
* where the detector fails (mAP split by image brightness and by object size).

Both need the same raw material: for every prediction, whether it matched a
ground-truth box, in which image, and at which confidence. This module keeps that
material and computes COCO-style AP from it, so the interval and the strata come
from the same matching as the headline number.

AP here is the 101-point interpolated COCO AP that Ultralytics also reports, so
the two are directly comparable; ``tests/test_metrics.py`` pins it down on
hand-computed cases.

A *stratum* is a subset of the ground truth (one brightness bin or one size bin).
A prediction that matched ground truth outside the stratum is ignored rather than
counted as a false positive, which is the only way a stratified AP answers "how
well does it do on objects like these".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

__all__ = [
    "COCO_IOU_THRESHOLDS",
    "ImageRecord",
    "MatchResult",
    "average_precision",
    "percentile_of_replicates",
    "dataset_map",
    "iou_matrix",
    "match_predictions",
    "precision_recall_at_best_f1",
    "score_dataset",
    "stratified_scores",
]

# The ten thresholds behind mAP@0.5:0.95, in the order COCO uses.
COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.5 + 0.05 * step, 2) for step in range(10))


@dataclass
class ImageRecord:
    """Ground truth and predictions for one image, in pixel coordinates.

    Attributes:
        image_id: Stable identifier, usually the file stem.
        gt_boxes: ``(N, 4)`` array of ``x1, y1, x2, y2``.
        gt_classes: ``(N,)`` array of class ids in the evaluated label space.
        pred_boxes: ``(M, 4)`` array of ``x1, y1, x2, y2``.
        pred_classes: ``(M,)`` array of class ids.
        pred_scores: ``(M,)`` array of confidences.
        brightness: Mean luminance of the image in 0..1, for the brightness strata.
        image_area: Pixel area of the image, to normalise object size.
    """

    image_id: str
    gt_boxes: np.ndarray
    gt_classes: np.ndarray
    pred_boxes: np.ndarray
    pred_classes: np.ndarray
    pred_scores: np.ndarray
    brightness: float
    image_area: float

    def __post_init__(self) -> None:
        self.gt_boxes = np.asarray(self.gt_boxes, dtype=np.float64).reshape(-1, 4)
        self.gt_classes = np.asarray(self.gt_classes, dtype=np.int64).reshape(-1)
        self.pred_boxes = np.asarray(self.pred_boxes, dtype=np.float64).reshape(-1, 4)
        self.pred_classes = np.asarray(self.pred_classes, dtype=np.int64).reshape(-1)
        self.pred_scores = np.asarray(self.pred_scores, dtype=np.float64).reshape(-1)
        if len(self.gt_boxes) != len(self.gt_classes):
            raise ValueError(f"{self.image_id}: ground truth boxes and classes differ in length")
        if not (len(self.pred_boxes) == len(self.pred_classes) == len(self.pred_scores)):
            raise ValueError(f"{self.image_id}: prediction arrays differ in length")


@dataclass
class MatchResult:
    """Per-class prediction lists with their match outcome at every IoU threshold.

    All arrays of one class are sorted by confidence once, here, so that scoring a
    bootstrap resample is a weighted cumulative sum rather than a re-sort.
    """

    classes: list[int]
    n_images: int
    thresholds: np.ndarray
    scores: dict[int, np.ndarray] = field(default_factory=dict)
    true_positive: dict[int, np.ndarray] = field(default_factory=dict)
    matched_gt: dict[int, np.ndarray] = field(default_factory=dict)
    matched_gt_thresholds: dict[int, np.ndarray] = field(default_factory=dict)
    image_index: dict[int, np.ndarray] = field(default_factory=dict)
    n_ground_truth: dict[int, int] = field(default_factory=dict)
    gt_per_image: dict[int, np.ndarray] = field(default_factory=dict)
    gt_stratum: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)
    gt_bin_counts: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)
    pred_stratum: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise intersection-over-union of an ``(N, 4)`` and an ``(M, 4)`` array."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a_x1, a_y1, a_x2, a_y2 = (boxes_a[:, i][:, None] for i in range(4))
    b_x1, b_y1, b_x2, b_y2 = (boxes_b[:, i][None, :] for i in range(4))
    inter_w = np.clip(np.minimum(a_x2, b_x2) - np.maximum(a_x1, b_x1), 0.0, None)
    inter_h = np.clip(np.minimum(a_y2, b_y2) - np.maximum(a_y1, b_y1), 0.0, None)
    intersection = inter_w * inter_h
    area_a = np.clip(a_x2 - a_x1, 0.0, None) * np.clip(a_y2 - a_y1, 0.0, None)
    area_b = np.clip(b_x2 - b_x1, 0.0, None) * np.clip(b_y2 - b_y1, 0.0, None)
    union = area_a + area_b - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, intersection / union, 0.0)


def _ap_from_counts(tp_cum: np.ndarray, fp_cum: np.ndarray, n_ground_truth: float) -> float:
    """101-point interpolated AP from cumulative true- and false-positive counts.

    A class with no ground truth has no AP: recall is undefined with no object to recall,
    and COCO leaves such a category out of its mean instead of scoring it. Returning 0.0
    here made a class nobody annotated count as a class the detector failed, so a run over a
    subset of the label space reported its mAP divided by the size of the whole label space,
    and a bootstrap resample that emptied a rare class pulled that iteration's mAP down.
    """
    if n_ground_truth <= 0:
        return float("nan")
    if len(tp_cum) == 0:
        return 0.0
    recall = tp_cum / float(n_ground_truth)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, np.finfo(np.float64).eps)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    grid = np.linspace(0.0, 1.0, 101)
    indices = np.searchsorted(recall, grid, side="left")
    sampled = np.where(indices < len(envelope), envelope[np.minimum(indices, len(envelope) - 1)], 0.0)
    sampled = np.where(grid <= recall[-1], sampled, 0.0)
    return float(sampled.mean())


def average_precision(
    scores: np.ndarray,
    is_true_positive: np.ndarray,
    n_ground_truth: int,
    *,
    presorted: bool = False,
) -> float:
    """101-point interpolated COCO average precision for one class at one IoU.

    Args:
        scores: Confidence per prediction.
        is_true_positive: Match flag per prediction, same order as ``scores``.
        n_ground_truth: Annotated objects of this class in the evaluated set.
        presorted: Set when ``scores`` is already in descending order, which
            :func:`match_predictions` guarantees. Saves the sort in the bootstrap.
    """
    if n_ground_truth <= 0:
        # No annotated object of this class, so there is no AP to report. See _ap_from_counts.
        return float("nan")
    if len(scores) == 0:
        return 0.0
    tp = np.asarray(is_true_positive, dtype=np.float64)
    if not presorted:
        order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
        tp = tp[order]
    return _ap_from_counts(np.cumsum(tp), np.cumsum(1.0 - tp), n_ground_truth)


def _match_one_threshold(iou: np.ndarray, threshold: float) -> dict[int, int]:
    """Greedy matching at one IoU threshold: prediction -> ground truth.

    Predictions are visited in the order they arrive, which
    :func:`match_predictions` guarantees is descending confidence, and each one
    takes the best still-unmatched object above the threshold. Visiting by
    confidence rather than by IoU is what COCO evaluation does: the confident
    detection earns the hit and the duplicate behind it counts as a false
    positive.
    """
    if iou.size == 0:
        return {}
    taken_gt: set[int] = set()
    assignment: dict[int, int] = {}
    for row in range(iou.shape[0]):
        candidates = np.where(iou[row] >= threshold)[0]
        if len(candidates) == 0:
            continue
        available = [int(column) for column in candidates if int(column) not in taken_gt]
        if not available:
            continue
        best = max(available, key=lambda column: iou[row, column])
        assignment[row] = best
        taken_gt.add(best)
    return assignment


def match_predictions(
    records: Sequence[ImageRecord],
    classes: Sequence[int],
    thresholds: Sequence[float] = COCO_IOU_THRESHOLDS,
    *,
    size_bins: Sequence[float] | None = None,
    brightness_bins: Sequence[float] | None = None,
) -> MatchResult:
    """Match predictions to ground truth once, keeping every IoU threshold.

    Matching is per image and per class: predictions are visited in descending confidence
    order, and each takes the free ground-truth box it overlaps most, provided that overlap
    clears the threshold - the greedy matching COCO evaluation uses. (The visit order is
    confidence, not IoU.)

    Args:
        records: One record per image, in a fixed order.
        classes: Class ids to score, in reporting order.
        thresholds: IoU thresholds; the default is the ten COCO thresholds.
        size_bins: Optional relative-size edges (``sqrt(area) / sqrt(image area)``).
        brightness_bins: Optional mean-luminance edges.

    Returns:
        The match result, ready for :func:`score_dataset` and :func:`stratified_scores`.
    """
    thresholds_array = np.asarray(sorted(thresholds), dtype=np.float64)
    result = MatchResult(classes=list(classes), n_images=len(records), thresholds=thresholds_array)

    gt_counts = {cls: np.zeros(len(records), dtype=np.float64) for cls in classes}
    bin_counts: dict[str, dict[int, np.ndarray]] = {}
    for kind, edges in (("size", size_bins), ("brightness", brightness_bins)):
        if edges is None:
            continue
        bin_counts[kind] = {
            cls: np.zeros((len(edges) - 1, len(records)), dtype=np.float64) for cls in classes
        }
    strata: dict[str, dict[int, list[np.ndarray]]] = {}
    if size_bins is not None:
        strata["size"] = {cls: [] for cls in classes}
    if brightness_bins is not None:
        strata["brightness"] = {cls: [] for cls in classes}

    collected: dict[int, dict[str, list[np.ndarray]]] = {
        cls: {"scores": [], "tp": [], "matched": [], "image": []} for cls in classes
    }
    pred_bins: dict[str, dict[int, list[np.ndarray]]] = {
        kind: {cls: [] for cls in classes} for kind in strata
    }

    for image_index, record in enumerate(records):
        for cls in classes:
            gt_mask = record.gt_classes == cls
            gt_boxes = record.gt_boxes[gt_mask]
            pred_mask = record.pred_classes == cls
            pred_boxes = record.pred_boxes[pred_mask]
            pred_scores = record.pred_scores[pred_mask]
            gt_counts[cls][image_index] = float(len(gt_boxes))

            if size_bins is not None:
                widths = np.clip(gt_boxes[:, 2] - gt_boxes[:, 0], 0.0, None)
                heights = np.clip(gt_boxes[:, 3] - gt_boxes[:, 1], 0.0, None)
                relative = np.sqrt(widths * heights) / max(np.sqrt(record.image_area), 1e-9)
                size_index = np.digitize(relative, np.asarray(size_bins)[1:-1])
                strata["size"][cls].append(size_index)
                bin_counts["size"][cls][:, image_index] = np.bincount(
                    size_index, minlength=bin_counts["size"][cls].shape[0]
                )
            if brightness_bins is not None:
                edges = np.asarray(brightness_bins)[1:-1]
                bin_index = int(np.digitize(np.array([record.brightness]), edges)[0])
                strata["brightness"][cls].append(np.full(len(gt_boxes), bin_index, dtype=np.int64))
                bin_counts["brightness"][cls][bin_index, image_index] += float(len(gt_boxes))

            if len(pred_scores) == 0:
                continue

            order = np.argsort(-pred_scores, kind="stable")
            pred_scores = pred_scores[order]
            pred_boxes = pred_boxes[order]
            iou = iou_matrix(pred_boxes, gt_boxes)

            tp = np.zeros((len(pred_scores), len(thresholds_array)), dtype=bool)
            matched_all = np.full((len(pred_scores), len(thresholds_array)), -1, dtype=np.int64)
            for column, threshold in enumerate(thresholds_array):
                assignment = _match_one_threshold(iou, float(threshold))
                if assignment:
                    rows = np.fromiter(assignment.keys(), dtype=np.int64, count=len(assignment))
                    columns = np.fromiter(assignment.values(), dtype=np.int64, count=len(assignment))
                    tp[rows, column] = True
                    matched_all[rows, column] = columns
            # ``matched_gt`` is the IoU-0.5 match whatever thresholds were asked for, so it
            # is read from the 0.5 column when that threshold is present and computed
            # separately when it is not. Reading column 0 instead would silently be the
            # lowest requested threshold: a caller asking for (0.75, 0.9) would get the
            # 0.75 match under a field documented as 0.5.
            column_50 = int(np.argmin(np.abs(thresholds_array - 0.5)))
            if abs(float(thresholds_array[column_50]) - 0.5) < 1e-9:
                matched = matched_all[:, column_50].copy()
            else:
                assignment = _match_one_threshold(iou, 0.5)
                matched = np.full(len(pred_scores), -1, dtype=np.int64)
                for row, gt_index in assignment.items():
                    matched[row] = gt_index

            collected[cls]["scores"].append(pred_scores)
            collected[cls]["tp"].append(tp)
            collected[cls]["matched"].append(matched)
            collected[cls].setdefault("matched_all", []).append(matched_all)
            collected[cls]["image"].append(np.full(len(pred_scores), image_index, dtype=np.int64))
            if size_bins is not None:
                widths = np.clip(pred_boxes[:, 2] - pred_boxes[:, 0], 0.0, None)
                heights = np.clip(pred_boxes[:, 3] - pred_boxes[:, 1], 0.0, None)
                relative = np.sqrt(widths * heights) / max(np.sqrt(record.image_area), 1e-9)
                pred_bins["size"][cls].append(
                    np.digitize(relative, np.asarray(size_bins)[1:-1]).astype(np.int64)
                )
            if brightness_bins is not None:
                # Brightness is a property of the image, so every detection in it
                # belongs to the image's bin, matched or not.
                image_bin = int(np.digitize(np.array([record.brightness]), np.asarray(brightness_bins)[1:-1])[0])
                pred_bins["brightness"][cls].append(
                    np.full(len(pred_scores), image_bin, dtype=np.int64)
                )

    order_by_class: dict[int, np.ndarray] = {}
    for cls in classes:
        scores = _concat(collected[cls]["scores"], np.zeros(0, dtype=np.float64))
        tp = _concat(collected[cls]["tp"], np.zeros((0, len(thresholds_array)), dtype=bool))
        matched = _concat(collected[cls]["matched"], np.zeros(0, dtype=np.int64))
        images = _concat(collected[cls]["image"], np.zeros(0, dtype=np.int64))
        order = np.argsort(-scores, kind="stable")
        result.scores[cls] = scores[order]
        result.true_positive[cls] = tp[order]
        result.matched_gt[cls] = matched[order]
        result.matched_gt_thresholds[cls] = _concat(
            collected[cls].get("matched_all", []), np.zeros((0, len(thresholds_array)), dtype=np.int64)
        )[order]
        result.image_index[cls] = images[order]
        result.n_ground_truth[cls] = int(gt_counts[cls].sum())
        result.gt_per_image[cls] = gt_counts[cls]
        order_by_class[cls] = order

    for kind in pred_bins:
        # The bins are collected in image order; every other per-prediction array is
        # reordered by confidence above, so this one has to follow the same order or
        # each detection is credited with another detection's bin.
        result.pred_stratum[kind] = {
            cls: _concat(pred_bins[kind][cls], np.zeros(0, dtype=np.int64))[order_by_class[cls]]
            for cls in classes
        }
    for kind, per_class in strata.items():
        result.gt_stratum[kind] = {
            cls: _concat(per_class[cls], np.zeros(0, dtype=np.int64)) for cls in classes
        }
        result.gt_bin_counts[kind] = bin_counts[kind]
    return result


def _concat(chunks: list[np.ndarray], empty: np.ndarray) -> np.ndarray:
    """Concatenate chunk arrays, returning ``empty`` when there is nothing."""
    if not chunks:
        return empty
    return np.concatenate(chunks)


def _ap_per_threshold(
    scores: np.ndarray,
    true_positive: np.ndarray,
    n_ground_truth: float,
    keep: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """AP at every IoU threshold for one class, optionally masked or reweighted."""
    if keep is not None:
        scores = scores[keep]
        true_positive = true_positive[keep]
        if weights is not None:
            weights = weights[keep]
    if weights is None:
        return np.asarray(
            [
                average_precision(
                    scores, true_positive[:, column], int(round(n_ground_truth)), presorted=True
                )
                for column in range(true_positive.shape[1])
            ],
            dtype=np.float64,
        )
    # ``scores`` arrive sorted by confidence from match_predictions, so the
    # bootstrap never re-sorts: it only re-weights the cumulative counts.
    values = []
    flags = true_positive.astype(np.float64)
    for column in range(flags.shape[1]):
        column_flags = flags[:, column]
        tp_cum = np.cumsum(column_flags * weights)
        fp_cum = np.cumsum((1.0 - column_flags) * weights)
        values.append(_ap_from_counts(tp_cum, fp_cum, float(n_ground_truth)))
    return np.asarray(values, dtype=np.float64)


def score_dataset(
    match: MatchResult,
    weights: np.ndarray | None = None,
) -> dict[int, tuple[float, float]]:
    """``{class_id: (ap50, ap50_95)}`` for the whole dataset or a resample of it.

    Args:
        match: Output of :func:`match_predictions`.
        weights: Optional per-image multiplicity from a bootstrap resample. Images
            with weight 0 drop out, images with weight 2 count twice, which is
            exactly what resampling with replacement means.
    """
    index_50 = int(np.argmin(np.abs(match.thresholds - 0.5)))
    scores: dict[int, tuple[float, float]] = {}
    for cls in match.classes:
        if weights is None:
            n_gt = float(match.n_ground_truth[cls])
            aps = _ap_per_threshold(match.scores[cls], match.true_positive[cls], n_gt)
        else:
            n_gt = float(np.dot(weights, match.gt_per_image[cls]))
            per_prediction = weights[match.image_index[cls]]
            aps = _ap_per_threshold(
                match.scores[cls],
                match.true_positive[cls],
                n_gt,
                keep=per_prediction > 0,
                weights=per_prediction,
            )
        scores[cls] = (float(aps[index_50]), float(aps.mean()))
    return scores


def dataset_map(
    scores: Mapping[int, tuple[float, float]],
    match: MatchResult,
    index: int = 0,
) -> float:
    """mAP over the classes the ground truth actually annotates.

    COCO and Ultralytics average a mean AP over the categories that have ground truth in
    the evaluated set; a category nobody annotated is left out rather than scored as zero.
    This is the one place that decides the class set, so a point estimate, a bootstrap
    interval and a dataset-level difference cannot disagree about which classes they
    averaged - which is how a subset run came to report its mAP divided by twelve while the
    cross-check against Ultralytics, which averages over the classes it scored, reported a
    number twelve times larger.

    Args:
        scores: Output of :func:`score_dataset`.
        match: The match those scores were computed from.
        index: ``0`` for AP@0.5, ``1`` for AP@0.5:0.95.

    Returns:
        The mean over the classes with ground truth, or ``nan`` when the ground truth
        annotates nothing in this label space.
    """
    present = [cls for cls in match.classes if match.n_ground_truth[cls] > 0]
    if not present:
        return float("nan")
    finite = [float(scores[cls][index]) for cls in present if np.isfinite(scores[cls][index])]
    return float(np.mean(finite)) if finite else float("nan")


def percentile_of_replicates(
    values: Sequence[float] | np.ndarray, confidence: float = 0.95
) -> tuple[float, float]:
    """Percentile interval of replicates that have already been drawn.

    The name says what it does, because it used to be ``bootstrap_interval`` here and in
    :mod:`src.stats`, where that name draws the resample itself. A caller that holds one number
    per unit and wants an interval resamples with :func:`src.stats.bootstrap_interval`; a caller
    that holds the draws themselves, which is what the dataset-level interval has after scoring
    every resampled image set, takes their percentiles here or in
    :func:`src.stats.percentile_interval`, which is the same idea returning an
    :class:`src.stats.Interval` instead of a pair.

    Resamples that produced no value at all are dropped before the percentiles are
    taken. A resample can empty a sparse bin, and its mAP is then undefined; one
    such resample used to turn the whole interval into NaN, which silently removed
    the error bar from the bin that most needed one.
    """
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return (float("nan"), float("nan"))
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(array, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return (float(low), float(high))


def stratified_scores(
    match: MatchResult,
    kind: str,
    bins: Sequence[float],
    weights: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """mAP restricted to each bin of ``kind`` (``"size"`` or ``"brightness"``).

    A bin is scored on its own objects only. A detection that matched an object in
    another bin is ignored, the way COCO's area ranges ignore it; a detection that
    matched nothing is a false positive in the bin its own box falls in. Dropping
    those would leave each bin with nothing but hits and pin its precision at one.
    The match is read per IoU threshold, because a detection can match at 0.5 and
    not at 0.75, and the two cases belong in different places.

    Args:
        match: Output of :func:`match_predictions`, built with the same ``bins``.
        kind: Which strata to use (``"size"`` or ``"brightness"``).
        bins: Bin edges, both ends included.
        weights: Optional per-image multiplicity from a bootstrap resample.

    Returns:
        One row per bin with its edges, the number of objects in it, how many
        classes it covers, and the mAP over those classes.

    Raises:
        KeyError: when the match was built without this kind of strata.
        ValueError: when the recorded strata do not line up with the predictions.
    """
    if kind not in match.gt_stratum:
        raise KeyError(f"no '{kind}' strata were recorded; pass {kind}_bins to match_predictions")
    edges = np.asarray(bins, dtype=np.float64)
    index_50 = int(np.argmin(np.abs(match.thresholds - 0.5)))
    rows: list[dict[str, float]] = []
    for bin_index in range(len(edges) - 1):
        per_class: list[np.ndarray] = []
        objects = 0
        for cls in match.classes:
            strata = match.gt_stratum[kind][cls]
            in_bin = strata == bin_index
            if weights is None:
                n_gt = float(in_bin.sum())
                objects += int(in_bin.sum())
            else:
                n_gt = float(np.dot(weights, match.gt_bin_counts[kind][cls][bin_index]))
                objects += int(round(n_gt))
            if n_gt <= 0:
                continue

            per_image_gt = np.asarray(match.gt_per_image[cls], dtype=np.int64)
            if per_image_gt.size == 0:
                continue
            if len(strata) != int(per_image_gt.sum()):
                raise ValueError(
                    f"strata for class {cls} cover {len(strata)} objects but the match records "
                    f"{int(per_image_gt.sum())}; pass the same bins to match_predictions"
                )
            image_of_prediction = match.image_index[cls]
            prediction_bin = match.pred_stratum[kind][cls]
            matched_all = match.matched_gt_thresholds[cls]
            if not (len(prediction_bin) == matched_all.shape[0] == len(match.scores[cls])):
                raise ValueError(
                    f"per-prediction arrays for class {cls} disagree in length: "
                    f"{len(prediction_bin)} bins, {matched_all.shape[0]} matches, "
                    f"{len(match.scores[cls])} scores"
                )
            offsets = np.concatenate(([0], np.cumsum(per_image_gt)))[:-1]
            if weights is None:
                weight_per_prediction = np.ones(len(match.scores[cls]), dtype=np.float64)
            else:
                weight_per_prediction = weights[image_of_prediction]

            aps = np.zeros(len(match.thresholds), dtype=np.float64)
            for column in range(len(match.thresholds)):
                matched = matched_all[:, column]
                valid = (matched >= 0) & (matched < per_image_gt[image_of_prediction])
                hit_in_bin = np.zeros(len(matched), dtype=bool)
                if valid.any():
                    hit_in_bin[valid] = (
                        strata[offsets[image_of_prediction[valid]] + matched[valid]] == bin_index
                    )
                keep = hit_in_bin | ((~valid) & (prediction_bin == bin_index))
                if weights is not None:
                    keep = keep & (weight_per_prediction > 0)
                if not keep.any():
                    continue
                weight = weight_per_prediction[keep]
                flags = match.true_positive[cls][keep, column].astype(np.float64)
                aps[column] = _ap_from_counts(
                    np.cumsum(flags * weight), np.cumsum((1.0 - flags) * weight), n_gt
                )
            per_class.append(aps)

        if per_class:
            stacked = np.vstack(per_class)
            map50 = float(stacked[:, index_50].mean())
            map50_95 = float(stacked.mean())
        else:
            map50 = float("nan")
            map50_95 = float("nan")
        rows.append(
            {
                "bin": bin_index,
                "lower": float(edges[bin_index]),
                "upper": float(edges[bin_index + 1]),
                "objects": objects,
                "classes_present": len(per_class),
                "map50": map50,
                "map50_95": map50_95,
            }
        )
    return rows


def confidence_curves(
    match: MatchResult,
    cls: int,
    threshold_index: int = 0,
    weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Precision, recall and F1 as a function of confidence, for one class.

    Args:
        match: Output of :func:`match_predictions`.
        cls: Class id.
        threshold_index: Which IoU threshold to read, ``0`` being 0.5.
        weights: Optional per-image multiplicity from a bootstrap resample.

    Returns:
        ``{"confidence", "precision", "recall", "f1"}``, all the same length and
        ordered by decreasing confidence, ready to plot.
    """
    scores = match.scores[cls]
    flags = match.true_positive[cls][:, threshold_index].astype(np.float64)
    if weights is None:
        n_gt = max(match.n_ground_truth[cls], 1)
        weight_per_prediction = np.ones(len(flags), dtype=np.float64)
    else:
        weight_per_prediction = weights[match.image_index[cls]]
        n_gt = max(float(np.dot(weights, match.gt_per_image[cls])), 1.0)
    tp = np.cumsum(flags * weight_per_prediction)
    fp = np.cumsum((1.0 - flags) * weight_per_prediction)
    precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    recall = tp / float(n_gt)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0.0)
    return {"confidence": scores, "precision": precision, "recall": recall, "f1": f1}


def precision_recall_at_best_f1(
    match: MatchResult,
    cls: int,
    threshold_index: int = 0,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Precision, recall and F1 at the confidence that maximises F1.

    That operating point is what a detector is actually run at, and it is how
    Ultralytics reports precision and recall, so the two are comparable.

    Args:
        match: Output of :func:`match_predictions`.
        cls: Class id.
        threshold_index: IoU threshold to read, ``0`` being 0.5.
        weights: Optional per-image multiplicity from a bootstrap resample.

    Returns:
        ``(precision, recall, f1)``; zeros when the class has nothing to score.
    """
    curves = confidence_curves(match, cls, threshold_index, weights)
    if not len(curves["f1"]):
        return (0.0, 0.0, 0.0)
    best = int(np.argmax(curves["f1"]))
    return (float(curves["precision"][best]), float(curves["recall"][best]), float(curves["f1"][best]))


def confusion_matrix(
    records: Sequence[ImageRecord],
    classes: Sequence[int],
    iou_threshold: float = 0.5,
    confidence: float = 0.25,
) -> np.ndarray:
    """Class-agnostic confusion matrix at one IoU threshold.

    Matching here ignores the class on purpose: a car detected as a truck has to
    land in the ``car`` row and the ``truck`` column, which is what makes the
    matrix show confusions rather than just misses.

    Args:
        records: Per-image records.
        classes: Class ids, in the order of the matrix.
        iou_threshold: IoU needed for a detection to be assigned to an object.
        confidence: Detections below this confidence are ignored.

    Returns:
        An ``(n + 1, n + 1)`` integer matrix. Rows are ground truth (last row:
        predictions with no object), columns are predictions (last column: objects
        nothing was predicted for).
    """
    order = {cls: index for index, cls in enumerate(classes)}
    size = len(classes) + 1
    background = size - 1
    matrix = np.zeros((size, size), dtype=np.int64)
    for record in records:
        keep = record.pred_scores >= confidence
        # Sort by confidence here rather than trusting the detector's order: the
        # greedy assignment is order-sensitive, and this matrix must agree with
        # the matching used for AP.
        ranking = np.argsort(-record.pred_scores[keep], kind="stable")
        pred_boxes = record.pred_boxes[keep][ranking]
        pred_classes = record.pred_classes[keep][ranking]
        gt_boxes = record.gt_boxes
        gt_classes = record.gt_classes
        assignment: dict[int, int] = {}
        if len(pred_boxes) and len(gt_boxes):
            # Same order as the AP matching: most confident prediction first, each
            # taking the best unmatched object. Predictions are already sorted by
            # confidence here because they come straight from the detector.
            iou = iou_matrix(pred_boxes, gt_boxes)
            taken_gt: set[int] = set()
            for row in range(len(pred_boxes)):
                candidates = np.where(iou[row] >= iou_threshold)[0]
                available = [int(column) for column in candidates if int(column) not in taken_gt]
                if not available:
                    continue
                best = max(available, key=lambda column: iou[row, column])
                assignment[row] = best
                taken_gt.add(best)
        for gt_index, gt_class in enumerate(gt_classes):
            row = order.get(int(gt_class))
            if row is None:
                continue
            matched = [pred for pred, gt in assignment.items() if gt == gt_index]
            if not matched:
                matrix[row, background] += 1
                continue
            pred_class = int(pred_classes[matched[0]])
            matrix[row, order.get(pred_class, background)] += 1
        for pred_index in range(len(pred_boxes)):
            if pred_index in assignment:
                continue
            matrix[background, order.get(int(pred_classes[pred_index]), background)] += 1
    return matrix
