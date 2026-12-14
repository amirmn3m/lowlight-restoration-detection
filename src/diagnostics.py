"""Read a training history and say whether the model is overfitting.

Stage 1 trains nothing, so nothing here runs yet. The point of writing it now is
that the first training run should report its own health instead of leaving it to
whoever stares at the loss curve: when the validation metric stops improving, and
when the gap between the training loss and the validation loss opens, the run
summary says so in words.

The two signals are kept separate on purpose:

* **The gap.** Training loss falling while validation loss rises is the classic
  overfitting signature. It is measured as the difference at the end of training
  against the difference at the start, so a run whose validation loss is simply
  higher throughout is not accused of overfitting.
* **The stall.** The validation metric reaching its best value and then not
  improving is what early stopping acts on, and it can happen before the loss gap
  is visible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from src.config import EarlyStoppingConfig

__all__ = ["TrainingDiagnosis", "diagnose_training"]


@dataclass
class TrainingDiagnosis:
    """What the curves say about one training run."""

    epochs: int = 0
    best_epoch: int | None = None
    best_metric: float = float("nan")
    epochs_since_best: int = 0
    val_improving: bool = True
    train_loss_end: float = float("nan")
    val_loss_end: float = float("nan")
    loss_gap_start: float = float("nan")
    loss_gap_end: float = float("nan")
    gap_widened: bool = False
    overfitting: bool = False
    early_stop: bool = False
    warnings: list[str] = field(default_factory=list)

    def as_summary(self) -> dict[str, Any]:
        """A JSON-ready block for the run summary."""
        return {
            "epochs": self.epochs,
            "best_epoch": self.best_epoch,
            "best_metric": None if self.best_metric != self.best_metric else round(self.best_metric, 5),
            "epochs_since_best": self.epochs_since_best,
            "val_improving": self.val_improving,
            "train_loss_end": _round(self.train_loss_end),
            "val_loss_end": _round(self.val_loss_end),
            "loss_gap_start": _round(self.loss_gap_start),
            "loss_gap_end": _round(self.loss_gap_end),
            "gap_widened": self.gap_widened,
            "overfitting": self.overfitting,
            "early_stop": self.early_stop,
            "warnings": list(self.warnings),
        }

    def warning_text(self) -> str:
        """One paragraph for the run summary, empty when nothing is wrong."""
        if not self.warnings:
            return ""
        return " ".join(self.warnings)


def _round(value: float, digits: int = 5) -> float | None:
    return None if value != value else round(float(value), digits)


def _series(history: Mapping[str, Sequence[float]], *names: str) -> np.ndarray | None:
    """First of ``names`` present in the history, as a float array."""
    for name in names:
        values = history.get(name)
        if values is not None and len(values):
            return np.asarray(values, dtype=np.float64)
    return None


def diagnose_training(
    history: Mapping[str, Sequence[float]] | None,
    early_stopping: EarlyStoppingConfig,
    *,
    gap_threshold: float = 0.10,
    gap_growth: float = 1.5,
    window: int = 5,
) -> TrainingDiagnosis:
    """Compare the training and validation curves and name what is going wrong.

    Args:
        history: Training history with ``epoch`` and at least one of
            ``train_loss`` / ``val_loss`` / the validation metric. ``train_loss``
            may instead be given as ``box_loss``, ``cls_loss`` and ``dfl_loss``,
            which are summed. The metric is read as ``val_<metric>`` and then as
            ``<metric>``.
        early_stopping: The configured patience and metric name.
        gap_threshold: Validation-minus-training loss difference, in loss units,
            above which the gap counts as large.
        gap_growth: How much the gap must widen relative to its start to count as
            opening rather than merely being there.
        window: Number of epochs averaged at each end when comparing the gap.

    Returns:
        A :class:`TrainingDiagnosis`. Its ``warnings`` list is empty for a healthy
        run and the summary block is written into the run folder by the trainer.
    """
    diagnosis = TrainingDiagnosis()
    if not history or not history.get("epoch"):
        return diagnosis

    epochs = np.asarray(history["epoch"], dtype=np.float64)
    count = len(epochs)
    diagnosis.epochs = count
    span = max(1, min(int(window), count))

    metric = _series(history, f"val_{early_stopping.metric}", early_stopping.metric)
    if metric is not None:
        best_index = int(np.argmax(metric))
        diagnosis.best_epoch = int(epochs[best_index])
        diagnosis.best_metric = float(metric[best_index])
        diagnosis.epochs_since_best = count - 1 - best_index
        diagnosis.val_improving = diagnosis.epochs_since_best == 0
        if early_stopping.enabled and diagnosis.epochs_since_best >= int(early_stopping.patience):
            diagnosis.early_stop = True
            diagnosis.warnings.append(
                f"Early stopping: validation {early_stopping.metric} peaked at epoch "
                f"{diagnosis.best_epoch} ({diagnosis.best_metric:.4f}) and has not improved for "
                f"{diagnosis.epochs_since_best} epochs, which is the configured patience of "
                f"{early_stopping.patience}."
            )

    train_loss = _series(history, "train_loss")
    if train_loss is None:
        parts = [part for part in (_series(history, "box_loss"), _series(history, "cls_loss"), _series(history, "dfl_loss")) if part is not None]
        if parts:
            train_loss = np.sum(np.vstack(parts), axis=0)
    val_loss = _series(history, "val_loss")

    if train_loss is not None and val_loss is not None and len(train_loss) == len(val_loss):
        diagnosis.train_loss_end = float(train_loss[-1])
        diagnosis.val_loss_end = float(val_loss[-1])
        gaps = val_loss - train_loss
        diagnosis.loss_gap_start = float(gaps[:span].mean())
        diagnosis.loss_gap_end = float(gaps[-span:].mean())
        widening = diagnosis.loss_gap_end > diagnosis.loss_gap_start * float(gap_growth) + 1e-9
        diagnosis.gap_widened = bool(widening and diagnosis.loss_gap_end > 0)
        if diagnosis.gap_widened and diagnosis.loss_gap_end > float(gap_threshold):
            diagnosis.overfitting = True
            diagnosis.warnings.append(
                f"Overfitting is likely: the validation loss is {diagnosis.loss_gap_end:.3f} above the "
                f"training loss at the end of the run, against {diagnosis.loss_gap_start:.3f} at the "
                f"start, while the training loss fell to {diagnosis.train_loss_end:.3f}. Raise the "
                "weight decay or the augmentation, or stop earlier."
            )
        elif diagnosis.gap_widened and train_loss[-1] < train_loss[0] and val_loss[-1] > val_loss[0]:
            # The gap is small in absolute terms but the two curves are moving apart.
            diagnosis.overfitting = True
            diagnosis.warnings.append(
                "Overfitting is likely: the training loss is falling while the validation loss is "
                "rising. The two curves are diverging even though the gap is still small."
            )

    if metric is not None and not diagnosis.early_stop and diagnosis.epochs_since_best >= max(int(early_stopping.patience) // 2, 3):
        diagnosis.warnings.append(
            f"Validation {early_stopping.metric} has not improved since epoch {diagnosis.best_epoch} "
            f"({diagnosis.epochs_since_best} epochs); early stopping is configured at "
            f"{early_stopping.patience}."
        )
    return diagnosis
