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

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.crosscheck import (
    multi_label_nms,
    per_class_difference,
    score_with_ultralytics,
    ultralytics_per_class,
)
from src.logging_utils import get_logger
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


# --------------------------------------------------------------------------------------
# The end-to-end half of the cross-check: the comparison of this run's mAP with a full
# ``model.val`` over the labels on disk. Nothing reached it before - the tests drove the
# metric half and stage3's nan refusal - so the two gates that decide whether a baseline
# row is written at all had no test.
# --------------------------------------------------------------------------------------


def _validator_result(map50: float, map: float):
    """The shape ``ultralytics_per_class`` reads out of a completed ``model.val``."""
    return SimpleNamespace(
        box=SimpleNamespace(
            map50=map50,
            map=map,
            ap_class_index=np.array([0, 1, 2]),
            ap50=np.array([map50, map50, map50]),
            ap=np.array([map, map, map]),
        )
    )


def _cross_check_arguments(monkeypatch, *, own: float, metric: float, evaluator: float, patched: bool = True):
    """``_cross_check``'s arguments with the two Ultralytics calls stubbed and nothing else."""
    import contextlib

    from src import evaluate

    def fake_score(records, classes, thresholds):
        return {
            "map50": metric,
            "map50_95": metric,
            "classes_scored": [0, 1, 2],
            "per_class": {coco_id: (metric, metric) for coco_id in (0, 1, 2)},
        }

    @contextlib.contextmanager
    def fake_nms():
        yield patched

    monkeypatch.setattr(evaluate, "score_with_ultralytics", fake_score)
    monkeypatch.setattr(evaluate, "multi_label_nms", fake_nms)

    calls: list[dict] = []

    class Model:
        def val(self, **kwargs):
            calls.append(kwargs)
            return _validator_result(evaluator, evaluator)

    cfg = SimpleNamespace(
        evaluation=SimpleNamespace(cross_check_tolerance=0.005),
        baseline=SimpleNamespace(
            max_det=300, split="test", imgsz=640, conf=0.001, iou=0.6, batch=8
        ),
        num_workers=0,
    )
    return {
        "model": Model(),
        "cfg": cfg,
        "data_yaml": Path("/tmp/data.yaml"),
        "device": "cpu",
        "logger": get_logger("test-crosscheck"),
        "run_dir": Path("/tmp/run"),
        "records": [],
        "own_per_class": {"people": own},
        "own_map50": own,
        "own_map50_95": own,
        "calls": calls,
    }


def test_the_end_to_end_cross_check_records_which_number_is_which(monkeypatch) -> None:
    """Three mAPs meet here and the row has to keep them apart.

    The metric half compares the run's detections re-scored by Ultralytics' matcher; the
    end-to-end half compares a full ``model.val`` over the labels on disk. Each difference
    is recorded under its own key, and a swap between them would leave a row that looks
    checked and reports the wrong gap.
    """
    from src.evaluate import _cross_check

    arguments = _cross_check_arguments(monkeypatch, own=0.5, metric=0.5005, evaluator=0.501)
    calls = arguments.pop("calls")
    row = _cross_check(**arguments)

    assert row["own_map50"] == 0.5
    assert row["ultralytics_map50"] == 0.501, "the end-to-end number is model.val's, not the metric's"
    assert row["difference"] == 0.001, "difference is the end-to-end gap"
    assert row["metric_check"]["difference"] == 0.0005, "the metric gap has its own key"
    assert row["metric_check"]["map50"] == 0.5005
    assert row["within_tolerance"] is True
    assert row["metric_check"]["within_tolerance"] is True
    # The validator was actually asked to run, with this run's settings and single-label NMS.
    assert calls and calls[0]["split"] == "test"
    assert calls[0]["conf"] == 0.001 and calls[0]["max_det"] == 300
    # The per-class block is read from the validator's own arrays, so it names the classes
    # whose COCO ids the fake validator reported.
    assert set(row["ultralytics_per_class"]) == {"people", "bicycle", "car"}


def test_a_row_that_disagrees_end_to_end_is_refused_naming_both_numbers(monkeypatch) -> None:
    """The gate that refuses a baseline row, tested where it is decided.

    The metric half agrees here and the full validator disagrees by 0.4, so only the
    end-to-end gate can refuse it - which is exactly the case a comparison computed from
    the wrong variable would wave through. The message has to name both numbers and the
    limit, because it is what the person running this reads.
    """
    from src.evaluate import _cross_check

    arguments = _cross_check_arguments(monkeypatch, own=0.5, metric=0.5, evaluator=0.9)
    arguments.pop("calls")

    with pytest.raises(RuntimeError) as raised:
        _cross_check(**arguments)

    message = str(raised.value)
    assert "0.5000" in message and "0.9000" in message, message
    assert "0.4000" in message, message
    assert "0.10" in message, message
    assert "end-to-end limit" in message


def test_a_metric_that_disagrees_is_refused_before_the_validator_runs(monkeypatch) -> None:
    """The other gate, and it has to fire on its own: the two checks are not one check.

    Same detections, so a metric gap is the metric. This one stops before the expensive
    validator pass, so the second gate cannot be what caught it.
    """
    from src.evaluate import _cross_check

    arguments = _cross_check_arguments(monkeypatch, own=0.5, metric=0.6, evaluator=0.5)
    calls = arguments.pop("calls")

    with pytest.raises(RuntimeError) as raised:
        _cross_check(**arguments)

    assert "The metric itself is wrong" in str(raised.value)
    assert calls == [], "the validator should not run once the metric check has failed"


def test_an_unpinned_nms_convention_is_recorded_as_unchecked(monkeypatch) -> None:
    """Without single-label NMS the end-to-end number is not comparable, and says so.

    ``within_tolerance`` is None rather than False in that case: a row that could not be
    compared must not read as a row that failed, or as one that passed.
    """
    from src.evaluate import _cross_check

    arguments = _cross_check_arguments(
        monkeypatch, own=0.5, metric=0.5, evaluator=0.9, patched=False
    )
    arguments.pop("calls")

    row = _cross_check(**arguments)

    assert row["within_tolerance"] is None
    assert row["metric_check"]["within_tolerance"] is True
