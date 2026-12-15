"""The scoring code has to be right, because every table depends on it."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.metrics import (
    COCO_IOU_THRESHOLDS,
    ImageRecord,
    confidence_curves,
    confusion_matrix,
    dataset_map,
    precision_recall_at_best_f1,
    average_precision,
    percentile_of_replicates,
    iou_matrix,
    match_predictions,
    score_dataset,
    stratified_scores,
)


def record(
    *,
    image_id: str = "img",
    gt: list[tuple[int, list[float]]] | None = None,
    preds: list[tuple[int, float, list[float]]] | None = None,
    brightness: float = 0.15,
    area: float = 100.0 * 100.0,
) -> ImageRecord:
    gt = gt or []
    preds = preds or []
    return ImageRecord(
        image_id=image_id,
        gt_boxes=np.asarray([box for _, box in gt], dtype=float).reshape(-1, 4),
        gt_classes=np.asarray([cls for cls, _ in gt], dtype=int),
        pred_boxes=np.asarray([box for _, _, box in preds], dtype=float).reshape(-1, 4),
        pred_classes=np.asarray([cls for cls, _, _ in preds], dtype=int),
        pred_scores=np.asarray([score for _, score, _ in preds], dtype=float),
        brightness=brightness,
        image_area=area,
    )


def test_iou_of_identical_boxes_is_one() -> None:
    boxes = np.asarray([[0.0, 0.0, 10.0, 10.0]])
    assert iou_matrix(boxes, boxes)[0, 0] == pytest.approx(1.0)


def test_iou_of_disjoint_boxes_is_zero() -> None:
    left = np.asarray([[0.0, 0.0, 10.0, 10.0]])
    right = np.asarray([[20.0, 20.0, 30.0, 30.0]])
    assert iou_matrix(left, right)[0, 0] == pytest.approx(0.0)


def test_average_precision_is_one_for_a_perfect_detector() -> None:
    scores = np.asarray([0.9, 0.8])
    assert average_precision(scores, np.asarray([True, True]), 2) == pytest.approx(1.0)


def test_average_precision_matches_a_hand_computed_case() -> None:
    # Two objects, three predictions: hit, miss, hit. Recall reaches 0.5 at the
    # first prediction with precision 1.0, and 1.0 at the last with precision 2/3,
    # so the 101-point interpolation is (51 * 1.0 + 50 * 2/3) / 101.
    scores = np.asarray([0.9, 0.8, 0.7])
    flags = np.asarray([True, False, True])
    expected = (51 * 1.0 + 50 * (2.0 / 3.0)) / 101
    assert average_precision(scores, flags, 2) == pytest.approx(expected, abs=1e-6)


def test_average_precision_is_undefined_without_ground_truth() -> None:
    """A class nobody annotated has no AP, and zero is a number a table would quote.

    COCO leaves such a category out of its mean. Reporting 0.0 made a class the ground
    truth does not contain count as a class the detector failed, which is how a run over a
    subset of the label space reported its mAP divided by the whole label space.
    """
    assert math.isnan(average_precision(np.asarray([0.9]), np.asarray([True]), 0))


def test_perfect_detections_score_one() -> None:
    records = [
        record(
            image_id="a",
            gt=[(1, [0.0, 0.0, 10.0, 10.0]), (1, [20.0, 20.0, 30.0, 30.0])],
            preds=[(1, 0.9, [0.0, 0.0, 10.0, 10.0]), (1, 0.8, [20.0, 20.0, 30.0, 30.0])],
        )
    ]
    match = match_predictions(records, [1])
    scores = score_dataset(match)
    assert scores[1][0] == pytest.approx(1.0)
    assert scores[1][1] == pytest.approx(1.0)


def test_a_detection_of_the_wrong_class_is_a_false_positive() -> None:
    records = [
        record(
            gt=[(1, [0.0, 0.0, 10.0, 10.0])],
            preds=[(2, 0.9, [0.0, 0.0, 10.0, 10.0])],
        )
    ]
    match = match_predictions(records, [1, 2])
    scores = score_dataset(match)
    # Class 1 holds the object and nothing was predicted for it: a real zero.
    assert scores[1][0] == pytest.approx(0.0)
    # Class 2 holds the prediction and no object: no AP, rather than a zero.
    assert math.isnan(scores[2][0])


def test_map_averages_over_the_classes_with_ground_truth() -> None:
    """mAP is the mean over the annotated classes, which is the set COCO averages over.

    Two classes in the label space, one annotated: the unannotated class must not be
    averaged in as a zero. That zero is what made a run over a subset of the label space
    report mAP / 12 while the cross-check against Ultralytics, which averages over the
    classes it scored, reported a number twelve times larger.
    """
    records = [record(gt=[(1, [0.0, 0.0, 10.0, 10.0])], preds=[(1, 0.9, [0.0, 0.0, 10.0, 10.0])])]
    match = match_predictions(records, [1, 2])
    scores = score_dataset(match)
    assert dataset_map(scores, match, 0) == pytest.approx(1.0)
    assert dataset_map(scores, match, 1) == pytest.approx(1.0)
    assert math.isnan(scores[2][0]), "a class with no object was given an AP"
    # A label space the ground truth does not annotate at all has no mAP to report.
    empty = match_predictions([record()], [1, 2])
    assert math.isnan(dataset_map(score_dataset(empty), empty, 0))


def test_a_box_below_the_iou_threshold_is_not_a_match() -> None:
    records = [record(gt=[(1, [0.0, 0.0, 10.0, 10.0])], preds=[(1, 0.9, [5.0, 0.0, 15.0, 10.0])])]
    match = match_predictions(records, [1])
    # IoU is 0.33, so it is neither a hit at 0.5 nor at 0.75.
    assert score_dataset(match)[1][0] == pytest.approx(0.0)


def test_strata_put_objects_in_the_right_bin_and_ignore_other_bins() -> None:
    dark_small = [0.0, 0.0, 5.0, 5.0]  # sqrt(25)/sqrt(10000) = 0.05
    bright_big = [0.0, 0.0, 60.0, 60.0]  # 0.6
    records = [
        record(
            image_id="dark",
            gt=[(1, dark_small)],
            preds=[(1, 0.9, dark_small)],
            brightness=0.05,
            area=100.0 * 100.0,
        ),
        record(
            image_id="bright",
            gt=[(1, bright_big)],
            preds=[],
            brightness=0.5,
            area=100.0 * 100.0,
        ),
    ]
    match = match_predictions(
        records,
        [1],
        size_bins=(0.0, 0.1, 0.3, 1.0),
        brightness_bins=(0.0, 0.1, 0.3, 1.0),
    )
    brightness = stratified_scores(match, "brightness", (0.0, 0.1, 0.3, 1.0))
    assert brightness[0]["objects"] == 1
    assert brightness[0]["map50"] == pytest.approx(1.0)
    assert brightness[2]["objects"] == 1
    # Nothing was detected in the bright bin, so its mAP is zero, not missing.
    assert brightness[2]["map50"] == pytest.approx(0.0)

    size = stratified_scores(match, "size", (0.0, 0.1, 0.3, 1.0))
    assert size[0]["map50"] == pytest.approx(1.0)
    assert size[2]["map50"] == pytest.approx(0.0)


def test_strata_attribute_a_later_images_detection_to_its_own_bin() -> None:
    """Regression: a matched object's index is local to its image, not global.

    The first image holds no detection, so an implementation that indexes the
    concatenated stratum array with the per-image index credits the second
    image's hit to the first image's bin and reports zero recall in the bin the
    object actually belongs to.
    """
    box = [0.0, 0.0, 40.0, 40.0]
    records = [
        record(image_id="dark", gt=[(1, box)], preds=[], brightness=0.05, area=100.0 * 100.0),
        record(image_id="bright", gt=[(1, box)], preds=[(1, 0.9, box)], brightness=0.5, area=100.0 * 100.0),
    ]
    bins = (0.0, 0.1, 1.0)
    match = match_predictions(records, [1], brightness_bins=bins)

    rows = stratified_scores(match, "brightness", bins)
    assert rows[0]["objects"] == 1
    assert rows[0]["map50"] == pytest.approx(0.0)
    assert rows[1]["objects"] == 1
    assert rows[1]["map50"] == pytest.approx(1.0)

    weighted = stratified_scores(match, "brightness", bins, weights=np.array([1.0, 1.0]))
    assert weighted[1]["map50"] == pytest.approx(1.0)


def test_a_false_positive_lands_in_the_bin_its_own_box_falls_in() -> None:
    """Per-bin mAP has to keep false positives, or every bin scores near one."""
    box = [10.0, 10.0, 40.0, 40.0]
    records = [
        record(
            image_id="dark",
            gt=[(1, box)],
            preds=[(1, 0.95, [60.0, 60.0, 90.0, 90.0]), (1, 0.5, box)],
            brightness=0.05,
            area=100.0 * 100.0,
        ),
        record(image_id="bright", gt=[(1, box)], preds=[(1, 0.9, box)], brightness=0.5, area=100.0 * 100.0),
    ]
    bins = (0.0, 0.1, 1.0)
    match = match_predictions(records, [1], brightness_bins=bins)
    rows = stratified_scores(match, "brightness", bins)
    # The confident false positive sits in the dark image, so it costs that bin.
    assert rows[0]["map50"] == pytest.approx(0.5, abs=1e-6)
    assert rows[1]["map50"] == pytest.approx(1.0)


def test_a_detection_outside_the_size_bin_is_ignored_not_counted() -> None:
    """A small box must not become a false positive in the large-object bin."""
    small = [0.0, 0.0, 5.0, 5.0]
    large = [0.0, 0.0, 60.0, 60.0]
    records = [
        record(image_id="a", gt=[(1, large)], preds=[(1, 0.95, small), (1, 0.5, large)], area=100.0 * 100.0)
    ]
    bins = (0.0, 0.1, 1.0)
    match = match_predictions(records, [1], size_bins=bins)
    rows = stratified_scores(match, "size", bins)
    assert rows[0]["objects"] == 0
    assert rows[1]["map50"] == pytest.approx(1.0)


def test_ap_matches_pycocotools_when_it_is_installed() -> None:
    """Cross-check the matching and the 101-point AP against the reference.

    pycocotools is pinned in requirements.txt as a test dependency, so this runs in
    the project's own environment; a disagreement here means the two are not
    computing the same quantity. The importorskip stays for a machine that has the
    project without its test extras: the rest of this file still runs there.
    """
    pytest.importorskip("pycocotools.cocoeval")
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(7)
    classes = [1, 2]
    images, annotations, detections, records = [], [], [], []
    ann_id = 1
    for image_id in range(20):
        images.append({"id": image_id, "width": 640, "height": 480, "file_name": f"{image_id}.jpg"})
        gt_boxes, gt_classes, pred_boxes, pred_classes, pred_scores = [], [], [], [], []
        for _ in range(int(rng.integers(1, 4))):
            cls = int(rng.choice(classes))
            x, y = float(rng.uniform(0, 500)), float(rng.uniform(0, 350))
            w, h = float(rng.uniform(20, 80)), float(rng.uniform(20, 80))
            gt_boxes.append([x, y, x + w, y + h])
            gt_classes.append(cls)
            annotations.append(
                {"id": ann_id, "image_id": image_id, "category_id": cls, "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0}
            )
            ann_id += 1
            jitter = rng.normal(0, 4, 4)
            box = [x + jitter[0], y + jitter[1], x + w + jitter[2], y + h + jitter[3]]
            score = float(rng.uniform(0.3, 1.0))
            pred_boxes.append(box)
            pred_classes.append(cls)
            pred_scores.append(score)
            detections.append(
                {"image_id": image_id, "category_id": cls, "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]], "score": score}
            )
        records.append(
            ImageRecord(
                image_id=str(image_id),
                gt_boxes=np.array(gt_boxes).reshape(-1, 4),
                gt_classes=np.array(gt_classes),
                pred_boxes=np.array(pred_boxes).reshape(-1, 4),
                pred_classes=np.array(pred_classes),
                pred_scores=np.array(pred_scores),
                brightness=0.2,
                image_area=640.0 * 480.0,
            )
        )

    ours = score_dataset(match_predictions(records, classes))
    coco_gt = COCO()
    coco_gt.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": cls, "name": str(cls)} for cls in classes],
    }
    coco_gt.createIndex()
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(detections)
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.maxDets = [300]
        evaluator.evaluate()
        evaluator.accumulate()
    for position, cls in enumerate(classes):
        precision = evaluator.eval["precision"][:, :, position, 0, -1]
        reference_ap50 = float(np.mean(precision[0][precision[0] > -1]))
        reference_ap = float(np.mean(precision[precision > -1]))
        assert ours[cls][0] == pytest.approx(reference_ap50, abs=1e-6)
        assert ours[cls][1] == pytest.approx(reference_ap, abs=1e-6)


def test_bins_follow_confidence_order_not_image_order() -> None:
    """Regression: the bins must be sorted with the predictions they describe.

    Image A (dark) holds two low-confidence detections, image B (bright) two
    high-confidence ones, so the global confidence order is the reverse of the
    image order. A per-prediction bin array left in image order credits each
    detection with the other image's bin.
    """
    hit = [10.0, 10.0, 40.0, 40.0]
    false_positive = [60.0, 60.0, 90.0, 90.0]
    records = [
        record(
            image_id="dark",
            gt=[(1, hit)],
            preds=[(1, 0.10, hit), (1, 0.05, false_positive)],
            brightness=0.05,
            area=100.0 * 100.0,
        ),
        record(
            image_id="bright",
            gt=[(1, hit)],
            preds=[(1, 0.90, hit), (1, 0.80, false_positive)],
            brightness=0.50,
            area=100.0 * 100.0,
        ),
    ]
    bins = (0.0, 0.1, 1.0)
    match = match_predictions(records, [1], brightness_bins=bins)
    rows = stratified_scores(match, "brightness", bins)
    # Each image holds one hit above one false positive, so each bin is a perfect
    # AP on its own evidence. With the bins left in image order the dark bin is
    # scored against the bright image's detections and falls to 0.5.
    assert rows[0]["map50"] == pytest.approx(1.0, abs=1e-6)
    assert rows[1]["map50"] == pytest.approx(1.0, abs=1e-6)


def test_a_false_positive_never_leaks_into_another_images_bin() -> None:
    """A false positive in the dark image must not appear in the bright bin."""
    hit = [10.0, 10.0, 40.0, 40.0]
    false_positive = [60.0, 60.0, 90.0, 90.0]
    records = [
        record(
            image_id="dark",
            gt=[(1, hit)],
            preds=[(1, 0.95, false_positive), (1, 0.50, hit)],
            brightness=0.05,
            area=100.0 * 100.0,
        ),
        record(
            image_id="bright",
            gt=[(1, hit)],
            preds=[(1, 0.90, hit)],
            brightness=0.50,
            area=100.0 * 100.0,
        ),
    ]
    bins = (0.0, 0.1, 1.0)
    match = match_predictions(records, [1], brightness_bins=bins)
    rows = stratified_scores(match, "brightness", bins)
    assert rows[0]["map50"] == pytest.approx(0.5, abs=1e-6)
    assert rows[1]["map50"] == pytest.approx(1.0, abs=1e-6)


def test_per_bin_map_matches_a_brute_force_reference() -> None:
    """Fuzz the vectorised per-bin scoring against a plain loop.

    This is the test that would have caught both per-bin defects: the bin array
    following image order, and false positives being dropped. The reference below
    shares no code with :mod:`src.metrics` beyond ``average_precision``.
    """
    import random

    from src.metrics import average_precision

    def overlap(a, b) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def reference(records: list[ImageRecord], kind: str, bins: tuple[float, ...]) -> list[float]:
        edges = np.asarray(bins, dtype=float)
        out = []
        for index in range(len(edges) - 1):
            per_class = []
            for cls in (1, 2):
                objects = []
                for item in records:
                    per_image = []
                    for box, label in zip(item.gt_boxes, item.gt_classes):
                        if int(label) != cls:
                            continue
                        if kind == "size":
                            relative = np.sqrt(
                                max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]) / item.image_area
                            )
                            per_image.append((box, int(np.digitize([relative], edges[1:-1])[0])))
                        else:
                            per_image.append((box, int(np.digitize([item.brightness], edges[1:-1])[0])))
                    objects.append(per_image)
                n_gt = sum(1 for gts in objects for _, b in gts if b == index)
                if n_gt == 0:
                    continue
                aps = np.zeros(len(COCO_IOU_THRESHOLDS))
                for column, threshold in enumerate(COCO_IOU_THRESHOLDS):
                    scored: list[tuple[float, int]] = []
                    for item, gts in zip(records, objects):
                        preds = [
                            (float(score), box)
                            for box, label, score in zip(item.pred_boxes, item.pred_classes, item.pred_scores)
                            if int(label) == cls
                        ]
                        preds.sort(key=lambda pair: -pair[0])
                        taken: set[int] = set()
                        for score, box in preds:
                            best, best_iou = -1, -1.0
                            for position, (gt_box, _) in enumerate(gts):
                                if position in taken:
                                    continue
                                value = overlap(box, gt_box)
                                if value >= threshold and value > best_iou:
                                    best, best_iou = position, value
                            if best >= 0:
                                taken.add(best)
                                if gts[best][1] == index:
                                    scored.append((score, 1))
                            else:
                                if kind == "size":
                                    relative = np.sqrt(
                                        max(0.0, box[2] - box[0])
                                        * max(0.0, box[3] - box[1])
                                        / item.image_area
                                    )
                                    own = int(np.digitize([relative], edges[1:-1])[0])
                                else:
                                    own = int(np.digitize([item.brightness], edges[1:-1])[0])
                                if own == index:
                                    scored.append((score, 0))
                    scored.sort(key=lambda pair: -pair[0])
                    aps[column] = average_precision(
                        np.array([score for score, _ in scored]),
                        np.array([flag for _, flag in scored], dtype=bool),
                        n_gt,
                        presorted=True,
                    )
                per_class.append(aps)
            out.append(float(np.vstack(per_class)[:, 0].mean()) if per_class else float("nan"))
        return out

    generator = random.Random(0)
    bins = (0.0, 0.1, 0.3, 1.0)
    for _ in range(8):
        records = []
        for image_index in range(5):
            def boxes(count: int) -> np.ndarray:
                values = []
                for _ in range(count):
                    x, y = generator.uniform(0, 80), generator.uniform(0, 80)
                    values.append([x, y, x + generator.uniform(5, 40), y + generator.uniform(5, 40)])
                return np.array(values, dtype=float).reshape(-1, 4)

            gt_count = generator.randint(0, 2)
            pred_count = generator.randint(0, 4)
            records.append(
                ImageRecord(
                    image_id=str(image_index),
                    gt_boxes=boxes(gt_count),
                    gt_classes=np.array([generator.choice([1, 2]) for _ in range(gt_count)], dtype=np.int64),
                    pred_boxes=boxes(pred_count),
                    pred_classes=np.array([generator.choice([1, 2]) for _ in range(pred_count)], dtype=np.int64),
                    pred_scores=np.array([generator.uniform(0.01, 1.0) for _ in range(pred_count)]),
                    brightness=generator.uniform(0.0, 0.6),
                    image_area=100.0 * 100.0,
                )
            )
        match = match_predictions(records, [1, 2], brightness_bins=bins, size_bins=bins)
        for kind in ("brightness", "size"):
            ours = stratified_scores(match, kind, bins)
            expected = reference(records, kind, bins)
            for row, want in zip(ours, expected):
                if row["map50"] != row["map50"] and want != want:
                    continue
                assert row["map50"] == pytest.approx(want, abs=1e-9), (kind, row)


def test_percentile_of_replicates_ignores_resamples_that_scored_nothing() -> None:
    """A resample that empties a bin must not turn the whole interval into NaN."""
    values = np.array([np.nan, 0.4, 0.6, np.nan, 0.5])
    low, high = percentile_of_replicates(values, 0.95)
    reference_low, reference_high = percentile_of_replicates(np.array([0.4, 0.6, 0.5]), 0.95)
    assert (low, high) == pytest.approx((reference_low, reference_high))
    assert np.isfinite(low) and np.isfinite(high)
    # Nothing scored at all: no interval, and no invented one.
    empty_low, empty_high = percentile_of_replicates(np.array([np.nan, np.nan]), 0.95)
    assert np.isnan(empty_low) and np.isnan(empty_high)


def test_a_sparse_bin_keeps_its_interval_and_counts_its_empty_resamples() -> None:
    """With one object in a bin, some resamples lose it; the interval must survive."""
    from src.config import load_config
    from src.evaluate import _bootstrap_strata

    box = [10.0, 10.0, 40.0, 40.0]
    records = [record(image_id="dark", gt=[(1, box)], preds=[(1, 0.9, box)], brightness=0.05)]
    for index in range(5):
        records.append(
            record(image_id=f"bright{index}", gt=[(1, box)], preds=[(1, 0.9, box)], brightness=0.5)
        )
    cfg = load_config(
        "configs/stage1.yaml",
        ["evaluation.strata_bootstrap_iterations=40", "evaluation.brightness_bins=[0.0,0.1,1.0]"],
    )
    match = match_predictions(
        records,
        [1],
        brightness_bins=cfg.evaluation.brightness_bins,
        size_bins=cfg.evaluation.size_bins,
    )
    strata = _bootstrap_strata(match, cfg, __import__("logging").getLogger("test"))
    sparse = strata["brightness"][0]
    assert sparse["objects"] == 1
    assert sparse["resamples"] == 40
    assert sparse["empty_resamples"] > 0
    assert np.isfinite(sparse["map50_low"]) and np.isfinite(sparse["map50_high"])


def test_percentile_of_replicates_is_the_percentile_range() -> None:
    low, high = percentile_of_replicates(np.linspace(0.0, 1.0, 101), 0.95)
    assert low == pytest.approx(0.025, abs=1e-6)
    assert high == pytest.approx(0.975, abs=1e-6)


def test_bootstrap_is_reproducible_for_a_given_seed() -> None:
    records = [
        record(
            image_id=str(index),
            gt=[(1, [0.0, 0.0, 10.0, 10.0])],
            preds=[(1, 0.5, [0.0, 0.0, 10.0, 10.0])] if index % 2 == 0 else [],
        )
        for index in range(6)
    ]
    match = match_predictions(records, [1], COCO_IOU_THRESHOLDS)

    def draw(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        values = []
        for _ in range(20):
            weights = np.bincount(rng.integers(0, 6, size=6), minlength=6).astype(float)
            values.append(score_dataset(match, weights=weights)[1][0])
        return np.asarray(values)

    assert np.array_equal(draw(7), draw(7))


def test_confidence_curves_are_monotone_and_aligned() -> None:
    records = [
        record(
            image_id="a",
            gt=[(1, [0.0, 0.0, 10.0, 10.0])],
            preds=[(1, 0.9, [0.0, 0.0, 10.0, 10.0]), (1, 0.4, [50.0, 50.0, 60.0, 60.0])],
        )
    ]
    match = match_predictions(records, [1])
    curves = confidence_curves(match, 1)
    assert len(curves["precision"]) == len(curves["confidence"]) == 2
    assert curves["recall"][-1] == pytest.approx(1.0)
    assert curves["precision"][0] == pytest.approx(1.0)
    assert curves["precision"][1] == pytest.approx(0.5)
    assert curves["f1"].max() <= 1.0


def test_confusion_matrix_counts_confusions_and_misses() -> None:
    records = [
        record(
            image_id="a",
            gt=[(1, [0.0, 0.0, 10.0, 10.0]), (2, [20.0, 20.0, 30.0, 30.0])],
            # The first object is detected correctly, the second is called class 1.
            preds=[(1, 0.9, [0.0, 0.0, 10.0, 10.0]), (1, 0.8, [20.0, 20.0, 30.0, 30.0])],
        )
    ]
    matrix = confusion_matrix(records, [1, 2], iou_threshold=0.5, confidence=0.25)
    assert matrix.shape == (3, 3)
    assert matrix[0, 0] == 1  # class 1 right
    assert matrix[1, 0] == 1  # class 2 called class 1
    assert matrix[2, :].sum() == 0  # no spurious detections


def test_confusion_matrix_records_unmatched_objects_and_false_positives() -> None:
    records = [
        record(
            image_id="a",
            gt=[(1, [0.0, 0.0, 10.0, 10.0])],
            preds=[(2, 0.9, [40.0, 40.0, 50.0, 50.0])],
        )
    ]
    matrix = confusion_matrix(records, [1, 2], confidence=0.25)
    assert matrix[0, 2] == 1  # object missed, background predicted
    assert matrix[2, 1] == 1  # class 2 predicted where there was nothing


def test_precision_recall_at_best_f1_matches_the_curve() -> None:
    records = [
        record(
            image_id="a",
            gt=[(1, [0.0, 0.0, 10.0, 10.0]), (1, [20.0, 20.0, 30.0, 30.0])],
            preds=[
                (1, 0.9, [0.0, 0.0, 10.0, 10.0]),
                (1, 0.8, [20.0, 20.0, 30.0, 30.0]),
                (1, 0.7, [40.0, 40.0, 50.0, 50.0]),
            ],
        )
    ]
    match = match_predictions(records, [1])
    precision, recall, f1 = precision_recall_at_best_f1(match, 1)
    # At the second prediction precision is 1.0 and recall 1.0.
    assert (precision, recall, f1) == pytest.approx((1.0, 1.0, 1.0))


def test_precision_recall_is_zero_without_ground_truth() -> None:
    records = [record(preds=[(1, 0.9, [0.0, 0.0, 10.0, 10.0])])]
    match = match_predictions(records, [1])
    assert precision_recall_at_best_f1(match, 1) == (0.0, 0.0, 0.0)


def test_matched_gt_is_the_iou_05_match_whatever_thresholds_were_asked_for() -> None:
    """The field is documented as the 0.5 match, so a higher-only run must not change it.

    Reading column 0 of the per-threshold match table made it the *lowest requested*
    threshold instead: with thresholds (0.75, 0.9) a detection overlapping its object
    at 0.6 is recorded as unmatched, and any caller that trusted the field would call a
    real hit a miss.
    """
    record = ImageRecord(
        image_id="one",
        gt_boxes=np.array([[0.0, 0.0, 10.0, 10.0]]),
        gt_classes=np.array([0]),
        # IoU with the object is 0.6: matched at 0.5, not at 0.75.
        pred_boxes=np.array([[0.0, 0.0, 10.0, 6.0]]),
        pred_classes=np.array([0]),
        pred_scores=np.array([0.9]),
        brightness=0.2,
        image_area=1000.0,
    )
    match = match_predictions([record], [0], thresholds=(0.75, 0.9))
    assert match.matched_gt[0].tolist() == [0]
    assert match.true_positive[0].tolist() == [[False, False]]
    default = match_predictions([record], [0])
    assert default.matched_gt[0].tolist() == [0]
