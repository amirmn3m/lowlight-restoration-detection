"""Training-time measurements that belong to Stage 2.

Detection training reports losses, not accuracy: there is no "train accuracy" in
the sense a classification paper means. What can be measured on training batches
is the classification head's top-1 accuracy, the share of sampled positions whose
best class matches the assigned one. It is cheap to compute and useful to watch,
but it is measured on training batches and is not comparable to validation mAP,
so it is kept separate everywhere it appears: its own key in the history, its own
panel in the figure, and a label that says which split and which quantity it is.

Nothing here trains anything. These are the functions the Stage 2 trainer calls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Top1Meter", "top1_accuracy"]


def top1_accuracy(logits: np.ndarray, targets: np.ndarray) -> float:
    """Top-1 accuracy of a batch of class scores.

    Args:
        logits: ``(N, C)`` array of class scores, or ``(N,)`` for single-logit
            binary scores.
        targets: ``(N,)`` array of integer class ids.

    Returns:
        The share of rows whose highest score is the target class, in 0..1.

    Raises:
        ValueError: on mismatched lengths, an empty batch, or a target outside the
            class range. A silent zero would look like a bad model instead of a
            bug in the trainer.
    """
    scores = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(targets, dtype=np.int64).reshape(-1)
    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)
    if scores.ndim != 2:
        raise ValueError(f"logits must be 1-D or 2-D, got shape {scores.shape}")
    if len(scores) != len(labels):
        raise ValueError(f"{len(scores)} rows of scores but {len(labels)} targets")
    if len(labels) == 0:
        raise ValueError("cannot compute top-1 accuracy of an empty batch")
    if labels.min() < 0 or labels.max() >= scores.shape[1]:
        raise ValueError(
            f"target ids must be in 0..{scores.shape[1] - 1}, got "
            f"{int(labels.min())}..{int(labels.max())}"
        )
    return float((scores.argmax(axis=1) == labels).mean())


@dataclass
class Top1Meter:
    """Accumulate top-1 accuracy over the batches of one epoch.

    Averaging per batch would weight a small final batch as heavily as a full one,
    so the meter counts correct samples over total samples instead.
    """

    correct: int = 0
    total: int = 0
    batches: int = 0

    def update(self, logits: np.ndarray, targets: np.ndarray) -> float:
        """Add one batch and return its own accuracy."""
        batch_accuracy = top1_accuracy(logits, targets)
        labels = np.asarray(targets, dtype=np.int64).reshape(-1)
        scores = np.asarray(logits, dtype=np.float64)
        if scores.ndim == 1:
            scores = scores.reshape(-1, 1)
        self.correct += int((scores.argmax(axis=1) == labels).sum())
        self.total += int(len(labels))
        self.batches += 1
        return batch_accuracy

    @property
    def accuracy(self) -> float:
        """Accuracy over every sample seen so far, or NaN when nothing was seen."""
        if self.total == 0:
            return float("nan")
        return self.correct / self.total

    def reset(self) -> None:
        """Start a new epoch."""
        self.correct = 0
        self.total = 0
        self.batches = 0

    def as_history_entry(self) -> dict[str, float]:
        """The values a trainer appends to its history for this epoch."""
        return {
            "train_top1": self.accuracy,
            "train_top1_samples": float(self.total),
            "train_top1_batches": float(self.batches),
        }
