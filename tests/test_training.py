"""Top-1 accuracy on training batches, and the meter that carries it into the history."""

from __future__ import annotations

import numpy as np
import pytest

from src.training import Top1Meter, top1_accuracy


def test_top1_accuracy_on_a_hand_computed_case() -> None:
    # Three rows, two classes: row 0 predicts class 0 (right), row 1 predicts
    # class 1 (wrong, target is 0), row 2 predicts class 1 (right).
    logits = np.asarray([[0.9, 0.1], [0.2, 0.8], [0.1, 0.7]])
    targets = np.asarray([0, 0, 1])
    assert top1_accuracy(logits, targets) == pytest.approx(2.0 / 3.0)


def test_top1_accuracy_is_one_when_every_row_is_right() -> None:
    logits = np.asarray([[5.0, 1.0, 0.0], [0.0, 4.0, 1.0]])
    assert top1_accuracy(logits, np.asarray([0, 1])) == pytest.approx(1.0)


def test_top1_accuracy_rejects_a_mismatched_batch() -> None:
    with pytest.raises(ValueError):
        top1_accuracy(np.zeros((3, 4)), np.asarray([0, 1]))
    with pytest.raises(ValueError):
        top1_accuracy(np.zeros((0, 4)), np.asarray([], dtype=int))
    with pytest.raises(ValueError):
        top1_accuracy(np.zeros((2, 2)), np.asarray([0, 5]))


def test_meter_weights_by_samples_not_by_batches() -> None:
    meter = Top1Meter()
    # A big batch that is half right, then a small batch that is fully right:
    # 3/4 correct overall, not the 0.75 batch average of (0.5 + 1.0) / 2.
    meter.update(np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]), np.asarray([0, 0, 1, 1]))
    meter.update(np.asarray([[1.0, 0.0], [0.0, 1.0]]), np.asarray([0, 1]))
    assert meter.total == 6
    assert meter.accuracy == pytest.approx(4.0 / 6.0)
    assert meter.batches == 2

    entry = meter.as_history_entry()
    assert entry["train_top1"] == pytest.approx(4.0 / 6.0)
    assert entry["train_top1_samples"] == 6.0

    meter.reset()
    assert meter.total == 0
    assert meter.accuracy != meter.accuracy  # NaN before any batch


