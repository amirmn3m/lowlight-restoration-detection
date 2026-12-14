"""The training diagnostics have to fire on a bad run and stay quiet on a good one."""

from __future__ import annotations

import pytest

from src.config import EarlyStoppingConfig, load_config
from src.diagnostics import diagnose_training


def healthy_history(epochs: int = 30) -> dict[str, list[float]]:
    """Both losses fall together and the validation metric keeps improving."""
    return {
        "epoch": list(range(1, epochs + 1)),
        "train_loss": [2.0 * (0.95 ** index) for index in range(epochs)],
        "val_loss": [2.2 * (0.95 ** index) for index in range(epochs)],
        "val_map50_95": [0.1 + 0.01 * index for index in range(epochs)],
    }


def overfitting_history(epochs: int = 30) -> dict[str, list[float]]:
    """Training loss collapses while the validation loss climbs."""
    return {
        "epoch": list(range(1, epochs + 1)),
        "train_loss": [2.0 * (0.85 ** index) for index in range(epochs)],
        "val_loss": [2.0 * (1.02 ** index) for index in range(epochs)],
        "val_map50_95": [0.1 + 0.01 * min(index, 8) for index in range(epochs)],
    }


def stalled_history(epochs: int = 30) -> dict[str, list[float]]:
    """Validation metric plateaus early; the losses behave."""
    return {
        "epoch": list(range(1, epochs + 1)),
        "train_loss": [2.0 * (0.95 ** index) for index in range(epochs)],
        "val_loss": [2.1 * (0.95 ** index) for index in range(epochs)],
        "val_map50_95": [0.1 + 0.01 * min(index, 5) for index in range(epochs)],
    }


def test_a_healthy_run_raises_nothing() -> None:
    diagnosis = diagnose_training(healthy_history(), EarlyStoppingConfig(patience=15))
    assert diagnosis.overfitting is False
    assert diagnosis.early_stop is False
    assert diagnosis.warnings == []
    assert diagnosis.warning_text() == ""
    assert diagnosis.best_epoch == 30
    assert diagnosis.epochs_since_best == 0
    assert diagnosis.val_improving is True


def test_an_overfitting_run_is_flagged() -> None:
    diagnosis = diagnose_training(overfitting_history(), EarlyStoppingConfig(patience=15))
    assert diagnosis.overfitting is True
    assert diagnosis.gap_widened is True
    assert diagnosis.loss_gap_end > diagnosis.loss_gap_start
    text = diagnosis.warning_text().lower()
    assert "overfitting" in text
    assert "weight decay" in text


def test_a_stalled_metric_triggers_early_stopping() -> None:
    diagnosis = diagnose_training(stalled_history(), EarlyStoppingConfig(patience=15))
    assert diagnosis.early_stop is True
    assert diagnosis.best_epoch == 6
    assert diagnosis.epochs_since_best == 24
    assert "early stopping" in diagnosis.warning_text().lower()
    summary = diagnosis.as_summary()
    assert summary["early_stop"] is True
    assert summary["best_epoch"] == 6


def test_early_stopping_can_be_disabled() -> None:
    diagnosis = diagnose_training(stalled_history(), EarlyStoppingConfig(enabled=False, patience=15))
    assert diagnosis.early_stop is False


def test_a_short_stall_warns_without_stopping() -> None:
    # Seven epochs since the best value: past half the patience, so it warns, but
    # short of the fifteen that would stop the run.
    diagnosis = diagnose_training(stalled_history(epochs=13), EarlyStoppingConfig(patience=15))
    assert diagnosis.epochs_since_best == 7
    assert diagnosis.early_stop is False
    assert any("has not improved" in warning for warning in diagnosis.warnings)


def test_losses_given_as_the_three_yolo_terms_are_summed() -> None:
    epochs = 20
    history = {
        "epoch": list(range(1, epochs + 1)),
        "box_loss": [1.0 * (0.9 ** index) for index in range(epochs)],
        "cls_loss": [0.8 * (0.9 ** index) for index in range(epochs)],
        "dfl_loss": [1.1 * (0.9 ** index) for index in range(epochs)],
        "val_loss": [3.0 * (0.9 ** index) for index in range(epochs)],
    }
    diagnosis = diagnose_training(history, EarlyStoppingConfig())
    assert diagnosis.train_loss_end == pytest.approx(
        history["box_loss"][-1] + history["cls_loss"][-1] + history["dfl_loss"][-1]
    )
    assert diagnosis.overfitting is False


def test_an_empty_history_is_not_an_error() -> None:
    diagnosis = diagnose_training(None, EarlyStoppingConfig())
    assert diagnosis.epochs == 0
    assert diagnosis.overfitting is False
    assert diagnosis.warnings == []
    assert diagnose_training({}, EarlyStoppingConfig()).epochs == 0


def test_the_stage2_config_loads_with_the_documented_controls() -> None:
    config = load_config("configs/stage2.yaml")
    assert config.stage == "stage2"
    assert config.stage2.early_stopping.enabled is True
    assert config.stage2.early_stopping.patience == 15
    assert config.stage2.optimizer.weight_decay == pytest.approx(0.0005)
    assert config.stage2.optimizer.ema is True
    assert config.stage2.optimizer.schedule == "cosine"
    assert config.stage2.optimizer.warmup_epochs == pytest.approx(3.0)
    assert config.stage2.augmentation.mosaic == pytest.approx(1.0)
    assert config.stage2.augmentation.mixup == pytest.approx(0.1)
    # The stage 2 file inherits everything from stage 1 and base.
    assert config.device in {"cuda", "cpu"}
    assert len(config.data.classes) == 12


def test_stage1_still_loads_without_a_stage2_block() -> None:
    config = load_config("configs/stage1.yaml")
    assert config.stage == "stage1"
    assert config.stage2.epochs == 100
