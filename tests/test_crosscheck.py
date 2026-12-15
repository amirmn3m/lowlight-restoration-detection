"""The cross-check against Ultralytics, pinned so it cannot drift again.

Two kinds of test live here.

The metric tests hold the detections fixed and compare this project's mAP with
Ultralytics' own matcher and AP code. They are the reason a metric regression
would be caught by ``pytest`` instead of by a run that quietly reports a number
nobody can reproduce.

The NMS tests cover the convention that actually caused a 0.024 disagreement on a
real run: ``model.predict`` keeps one class per box, ``model.val`` does not. The
regression test builds one box that clears the confidence threshold under two
classes and asserts the two conventions disagree about it, which is the bug in
miniature.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.crosscheck import (
    multi_label_nms,
    per_class_difference,
    score_with_ultralytics,
    ultralytics_per_class,
)
from src.metrics import COCO_IOU_THRESHOLDS, ImageRecord, average_precision, match_predictions, score_dataset


def _synthetic_records(seed: int = 0, n_images: int = 6) -> tuple[list[ImageRecord], list[int]]:
    """A small detection set with misses, duplicates and class confusion.

    Built by hand rather than from a model so the numbers are fixed and the test
    runs in milliseconds: three classes, several objects per image, most objects
    found by a jittered box, some missed outright, a duplicate behind each hit, a
    mislabelled copy and a spread of false positives whose confidences interleave
    with the hits, so the precision envelope and the interpolation are both
    exercised instead of every AP sitting at 1.
    """
    rng = np.random.default_rng(seed)
    classes = [0, 1, 2]
    records: list[ImageRecord] = []
    for index in range(n_images):
        gt_boxes, gt_classes, preds = [], [], []
        for _ in range(int(rng.integers(1, 4))):
            x, y = rng.uniform(0.0, 300.0, size=2)
            w, h = rng.uniform(20.0, 120.0, size=2)
            box = np.array([x, y, x + w, y + h])
            cls = int(rng.choice(classes))
            gt_boxes.append(box)
            gt_classes.append(cls)
            if rng.random() < 0.3:  # missed object: nothing above the noise floor finds it
                continue
            found = box + rng.normal(0.0, 8.0, size=4)
            preds.append((found, cls, float(rng.uniform(0.7, 0.95))))
            preds.append((found + rng.normal(0.0, 6.0, size=4), cls, float(rng.uniform(0.2, 0.6))))
            preds.append((found, int(rng.choice(classes)), float(rng.uniform(0.01, 0.3))))
        for _ in range(int(rng.integers(2, 9))):
            x, y = rng.uniform(0.0, 400.0, size=2)
            w, h = rng.uniform(10.0, 80.0, size=2)
            preds.append(
                (np.array([x, y, x + w, y + h]), int(rng.choice(classes)), float(rng.uniform(0.001, 0.9)))
            )
        records.append(
            ImageRecord(
                image_id=f"img{index:03d}",
                gt_boxes=np.asarray(gt_boxes, dtype=np.float64),
                gt_classes=np.asarray(gt_classes, dtype=np.int64),
                pred_boxes=np.asarray([item[0] for item in preds], dtype=np.float64),
                pred_classes=np.asarray([item[1] for item in preds], dtype=np.int64),
                pred_scores=np.asarray([item[2] for item in preds], dtype=np.float64),
                brightness=0.1,
                image_area=640.0 * 480.0,
            )
        )
    return records, classes


def test_metric_matches_ultralytics_on_the_same_detections() -> None:
    """This project's AP and Ultralytics' AP agree exactly when the input is fixed.

    Same detections, same ground truth, so any difference would be in the metric:
    the matching, the 101-point interpolation or the class averaging. That is the
    check that has to hold, and it is the one a real run reported a 0.024 gap on.
    """
    pytest.importorskip("ultralytics")
    records, classes = _synthetic_records()

    own = score_dataset(match_predictions(records, classes, COCO_IOU_THRESHOLDS))
    reference = score_with_ultralytics(records, classes, COCO_IOU_THRESHOLDS)

    assert reference["classes_scored"] == sorted(classes)
    for cls in classes:
        assert reference["per_class"][cls] == pytest.approx(own[cls], abs=1e-9), cls
    assert reference["map50"] == pytest.approx(float(np.mean([own[c][0] for c in classes])), abs=1e-9)
    assert reference["map50_95"] == pytest.approx(float(np.mean([own[c][1] for c in classes])), abs=1e-9)
    # The fixture has to be worth comparing: a zero-against-zero agreement proves nothing,
    # and neither does a set where every class scores a perfect 1.
    assert 0.05 < reference["map50"] < 0.95


def test_average_precision_reaches_one_on_a_perfect_detection() -> None:
    """A single object found by a single box at IoU 1 scores AP 1 at every threshold."""
    scores = np.array([0.9, 0.1])
    is_true_positive = np.array([True, False])
    assert average_precision(scores, is_true_positive, n_ground_truth=1) == pytest.approx(1.0)


def test_score_with_ultralytics_skips_classes_without_ground_truth() -> None:
    """A class the ground truth never mentions is not scored, so it cannot dilute the mean."""
    pytest.importorskip("ultralytics")
    record = ImageRecord(
        image_id="one",
        gt_boxes=np.array([[10.0, 10.0, 60.0, 60.0]]),
        gt_classes=np.array([0]),
        pred_boxes=np.array([[10.0, 10.0, 60.0, 60.0], [100.0, 100.0, 140.0, 140.0]]),
        pred_classes=np.array([0, 5]),
        pred_scores=np.array([0.8, 0.2]),
        brightness=0.1,
        image_area=640.0 * 480.0,
    )
    reference = score_with_ultralytics([record], [0, 5], COCO_IOU_THRESHOLDS)
    assert reference["classes_scored"] == [0]
    assert reference["map50"] == pytest.approx(1.0)


def _stub_validator() -> SimpleNamespace:
    """The pieces of ``DetectionValidator`` that ``postprocess`` reads."""
    return SimpleNamespace(
        args=SimpleNamespace(
            conf=0.001,
            iou=0.6,
            single_cls=False,
            classes=None,
            agnostic_nms=False,
            max_det=300,
            task="detect",
        ),
        nc=80,
        end2end=False,
    )


def _one_box_two_classes():
    """One box that clears the confidence threshold under two classes.

    This is the disagreement in miniature: the predictor keeps the argmax class
    only, the validator's default NMS keeps both, and the second one is what lets
    a dark image score a dog that the model also called a horse.
    """
    torch = pytest.importorskip("torch")
    preds = torch.zeros(1, 4 + 80, 2)
    preds[0, :4, 0] = torch.tensor([100.0, 100.0, 200.0, 200.0])  # x, y, w, h
    preds[0, 4 + 0, 0] = 0.50  # person
    preds[0, 4 + 2, 0] = 0.40  # car, same box
    preds[0, :4, 1] = torch.tensor([10.0, 10.0, 40.0, 40.0])
    preds[0, 4 + 5, 1] = 0.0005  # below the confidence threshold: never a candidate
    return preds


def test_multi_label_nms_keeps_one_class_per_box() -> None:
    """The patch makes the validator agree with ``model.predict``, and only that."""
    pytest.importorskip("ultralytics")
    from ultralytics.models.yolo.detect.val import DetectionValidator

    preds = _one_box_two_classes()
    validator = _stub_validator()
    original = DetectionValidator.postprocess

    stock = DetectionValidator.postprocess(validator, preds)
    assert len(stock[0]["cls"]) == 2, "Ultralytics' validator is expected to score both classes"

    with multi_label_nms() as patched:
        assert patched is True
        ours = DetectionValidator.postprocess(validator, preds)
    assert len(ours[0]["cls"]) == 1, "the patched pass must keep the argmax class only"
    assert float(ours[0]["cls"][0]) == pytest.approx(0.0)
    assert float(ours[0]["conf"][0]) == pytest.approx(0.5, abs=1e-6)
    assert DetectionValidator.postprocess is original


def test_multi_label_nms_restores_the_validator_after_an_error() -> None:
    """A failed validation pass must not leave the patch behind for the next one."""
    pytest.importorskip("ultralytics")
    from ultralytics.models.yolo.detect.val import DetectionValidator

    original = DetectionValidator.postprocess
    with pytest.raises(RuntimeError):
        with multi_label_nms():
            assert DetectionValidator.postprocess is not original
            raise RuntimeError("validation blew up")
    assert DetectionValidator.postprocess is original


def test_multi_label_nms_can_be_left_alone() -> None:
    """Asking for no patch yields False, so a run can record that it compared stock behaviour."""
    with multi_label_nms(enabled=False) as patched:
        assert patched is False


def test_per_class_readout_and_difference() -> None:
    """The recorded per-class block localises a gap to the classes that moved."""
    results = SimpleNamespace(
        box=SimpleNamespace(
            ap_class_index=np.array([0, 1, 60]),
            ap50=np.array([0.50, 0.60, 0.70]),
            ap=np.array([0.30, 0.40, 0.50]),
        )
    )
    reference = ultralytics_per_class(results)
    assert set(reference["per_class"]) == {"people", "bicycle", "table"}
    assert reference["classes_scored"] == [0, 1, 60]
    assert reference["per_class"]["table"] == {
        "coco_class": "dining table",
        "coco_id": 60,
        "ap50": 0.7,
        "ap50_95": 0.5,
    }

    difference = per_class_difference({"people": 0.45, "bicycle": 0.60}, reference["per_class"])
    assert difference == {"bicycle": 0.0, "people": 0.05}


def test_a_cross_check_inside_the_old_warn_band_now_fails(monkeypatch) -> None:
    """The audit's case: it warned up to 0.10 mAP and failed only beyond that.

    The configured tolerance is 0.005. A row that disagreed with Ultralytics' metric
    by 0.05 - ten times its own stated tolerance - was written out as a measurement
    with a warning in the log.
    """
    from src import stage3
    from src.logging_utils import get_logger

    cfg = SimpleNamespace(evaluation=SimpleNamespace(cross_check_tolerance=0.005))
    result = SimpleNamespace(map50=0.65, map50_95=0.40, preprocessing="none")
    monkeypatch.setattr(
        stage3,
        "score_with_ultralytics",
        lambda records, classes, thresholds: {"map50": 0.60, "map50_95": 0.40, "classes_scored": 12},
    )
    with pytest.raises(RuntimeError, match="above the 0.005 tolerance"):
        stage3._metric_cross_check([], result, cfg, get_logger("test-crosscheck"))

    # And a disagreement inside the tolerance still passes, so the check is not a wall.
    monkeypatch.setattr(
        stage3,
        "score_with_ultralytics",
        lambda records, classes, thresholds: {"map50": 0.6499, "map50_95": 0.40, "classes_scored": 12},
    )
    check = stage3._metric_cross_check([], result, cfg, get_logger("test-crosscheck"))
    assert check["within_tolerance"] is True


def test_a_row_with_no_number_to_compare_is_refused_not_passed(monkeypatch) -> None:
    """A nan on either side used to pass the check silently.

    ``nan > tolerance`` is False, so a row whose mAP was not a number was written out with
    ``within_tolerance`` False and no reason: it looked checked and had not been compared with
    anything. The row is refused instead, and the message names the side that had no value.
    """
    from types import SimpleNamespace

    from src import stage3
    from src.logging_utils import get_logger

    cfg = SimpleNamespace(evaluation=SimpleNamespace(cross_check_tolerance=0.005))
    result = SimpleNamespace(map50=float("nan"), map50_95=float("nan"), preprocessing="none", classes=[])
    monkeypatch.setattr(
        stage3,
        "score_with_ultralytics",
        lambda records, classes, thresholds: {"map50": float("nan"), "map50_95": float("nan")},
    )
    with pytest.raises(RuntimeError, match="nothing to compare"):
        stage3._metric_cross_check([], result, cfg, get_logger("test-crosscheck"))


def test_a_class_scored_on_one_side_only_is_named_rather_than_compared(monkeypatch) -> None:
    """The join: the aggregates are compared over the classes both metrics scored.

    A class one side scored and the other did not is not a disagreement, it is a class the two
    numbers are not both about, so it is excluded from the comparison and named in the row.
    """
    from types import SimpleNamespace

    from src import stage3
    from src.logging_utils import get_logger

    cfg = SimpleNamespace(evaluation=SimpleNamespace(cross_check_tolerance=0.005))
    result = SimpleNamespace(
        map50=0.45,
        map50_95=0.40,
        preprocessing="none",
        classes=[
            SimpleNamespace(coco_id=0, ap50=0.45),
            SimpleNamespace(coco_id=1, ap50=0.30),
        ],
    )
    monkeypatch.setattr(
        stage3,
        "score_with_ultralytics",
        lambda records, classes, thresholds: {
            "map50": 0.451,
            "map50_95": 0.40,
            "per_class": {0: (0.451, 0.40)},
            "classes_scored": [0],
        },
    )
    check = stage3._metric_cross_check([], result, cfg, get_logger("test-crosscheck"))

    assert check["classes_compared"] == [0]
    assert check["classes_one_sided"] == [1]
    assert check["within_tolerance"] is True
