"""Tests for Stage 6: protocol B, the detector trained on ExDark.

What these tests protect, one test each:

* **the run set is configuration.** Adding a family, a detector or a seed changes how many
  runs happen, and nothing else has to change with it.
* **the history carries what the figures read.** The per-epoch file holds the trainer's own
  columns, so a curve can be redrawn without retraining.
* **early stopping fires on the configured metric**, at the configured patience, and the
  trainer's final validation pass is not counted as an epoch.
* **the overfitting guard fires on a real history** - one this stage wrote - and not on a
  mapping that spells the same numbers the trainer's way, which is what proves the wiring.
* **provenance is recorded**: the seed, the recipe, the digest of the checkpoint the detector
  started from, and the commit and config hash of the run.
* **a trained checkpoint's row is a protocol-A row**: the first columns of its ``results.csv``
  are exactly :data:`src.evaluate.RESULT_COLUMNS`, so the two protocols concatenate.

The training these read is real - ultralytics, on CPU, three epochs, eight synthetic frames -
and takes about twenty seconds. Nothing here downloads weights, reads ExDark or needs a GPU.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.config import ConfigError, load_config
from src.constants import EXDARK_TO_COCO_ID, OFFICIAL_SPLIT_IMAGES
from src.diagnostics import diagnose_training
from src.evaluate import RESULT_COLUMNS, build_ground_truth
from src.logging_utils import get_logger
from src.models.unet import RestorerOutput
from src.stage3 import RestorationCheckpoint
from src.stage6 import (
    PROTOCOL_COLUMNS,
    Arm,
    EarlyStopper,
    ExDarkClassSpace,
    build_smoke_dataset,
    evaluate_trial,
    history_columns,
    materialise_arm,
    membership_check,
    plan_arms,
    plan_trials,
    protocol_frame,
    train_trial,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "stage6.yaml"


def _config(root: Path, **overrides: str):
    """The stage's own config, pointed at a temporary data root, on the CPU, tiny."""
    items = [
        f"paths.data_root={root}",
        f"outputs.root={(root / 'outputs')}",
        "device=cpu",
        "num_workers=0",
        "stage2.epochs=3",
        "stage2.batch=4",
        "stage2.imgsz=96",
        "baseline.imgsz=96",
        "baseline.batch=4",
        "stage6.amp=false",
        "stage6.families=[]",
        "evaluation.bootstrap_iterations=25",
        "evaluation.strata_bootstrap_iterations=10",
    ]
    items += [f"{key}={value}" for key, value in overrides.items()]
    return load_config(CONFIG_PATH, items)


def _fake_stage2_run(root: Path, family: str = "ae", seed: int = 0) -> Path:
    """A directory shaped like a finished Stage 2 run, for the arm-planning tests."""
    run = root / f"20261216-000000_stage2-{family}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "results.json").write_text(
        json.dumps({"family": family, "seed": seed, "ok": True}), encoding="utf-8"
    )
    return run


# ---------------------------------------------------------------------------
# the run set is configuration
# ---------------------------------------------------------------------------


def test_config_refuses_an_arm_no_preprocessing_recipe_builds(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="stage6.arms"):
        _config(tmp_path / "d", **{"stage6.arms": "[none, sharpen]"})


def test_config_refuses_a_model_the_baseline_does_not_pin(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="stage6.models"):
        _config(tmp_path / "d", **{"stage6.models": "[yolo99x]"})


def test_config_refuses_a_family_this_project_does_not_train(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="stage6.families"):
        _config(tmp_path / "d", **{"stage6.families": "[diffusion]"})


def test_the_arm_list_and_the_run_set_come_from_the_config(tmp_path: Path) -> None:
    """Four arms per detector by default; the count changes only when the config does."""
    cfg = _config(
        tmp_path / "d",
        **{
            "stage6.arms": "[none, gamma, clahe]",
            "stage6.models": "[yolo26s, yolo11s]",
            "stage6.seeds": "[0, 1]",
        },
    )
    arms = plan_arms(cfg, tmp_path / "d" / "outputs" / "runs")
    assert [arm.label for arm in arms] == ["none", "gamma(0.6)", "clahe(clip=2.0, tile=8)"]
    trials = plan_trials(cfg, arms)
    assert len(trials) == 3 * 2 * 2
    assert {trial.model.name for trial in trials} == {"yolo26s", "yolo11s"}
    assert {trial.arm.seed for trial in trials} == {0, 1}
    # One detector's arms must not collide in one directory.
    assert len({trial.slug for trial in trials}) == len(trials)

    # The default: the original frames only, plus the three restoration families.
    runs = tmp_path / "d" / "outputs" / "runs"
    for family in ("ae", "vae", "gan"):
        _fake_stage2_run(runs, family)
    default = _config(tmp_path / "d", **{"stage6.families": "[ae, vae, gan]"})
    labels = [arm.label for arm in plan_arms(default, runs)]
    assert labels == ["none", "ae(seed=0)", "vae(seed=0)", "gan(seed=0)"]


def test_a_family_with_no_finished_run_is_named_not_guessed(tmp_path: Path) -> None:
    cfg = _config(tmp_path / "d", **{"stage6.families": "[ae]"})
    with pytest.raises(ValueError, match="no finished Stage 2 run for family ae"):
        plan_arms(cfg, tmp_path / "d" / "outputs" / "runs")


# ---------------------------------------------------------------------------
# membership
# ---------------------------------------------------------------------------


def test_membership_refuses_two_trees_that_are_not_one_split(tmp_path: Path) -> None:
    root = tmp_path / "data"
    build_smoke_dataset(root)
    cfg = _config(root)
    assert membership_check(cfg)["matches"] is True
    dropped = next((root / "processed" / "exdark_yolo_coco80" / "images" / "test").iterdir())
    dropped.unlink()
    with pytest.raises(RuntimeError, match="test split differs"):
        membership_check(cfg)


# ---------------------------------------------------------------------------
# materialising an arm
# ---------------------------------------------------------------------------


def test_a_control_arm_writes_its_frames_labels_and_data_yaml(tmp_path: Path) -> None:
    root = tmp_path / "data"
    build_smoke_dataset(root)
    cfg = _config(root)
    arm = Arm(label="none", kind="control", seed=0, preprocess=cfg.evaluation.preprocessing[0])
    out = tmp_path / "frames"
    manifest = materialise_arm(arm, cfg, out, "cpu")
    assert manifest["splits"]["train"]["frames"] == 8
    assert manifest["splits"]["val"]["frames"] == 4
    assert len(list((out / "images" / "train").glob("*.png"))) == 8
    # The label describes a normalised box, so it is the same file at any resolution.
    labels = sorted((out / "labels" / "train").glob("*.txt"))
    assert len(labels) == 8
    assert labels[0].read_text(encoding="utf-8").split()[0] == "5"
    import yaml

    data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert data["nc"] == 12
    assert data["train"] == "images/train" and data["val"] == "images/val"

    # A preprocessing arm changes the pixels the detector sees; that difference is the arm.
    gamma = Arm(
        label="gamma(0.6)", kind="control", seed=0, preprocess=cfg.evaluation.preprocessing[1]
    )
    gamma_out = tmp_path / "frames_gamma"
    materialise_arm(gamma, cfg, gamma_out, "cpu")
    first = sorted((out / "images" / "train").glob("*.png"))[0]
    same_frame = gamma_out / "images" / "train" / first.name
    assert same_frame.read_bytes() != first.read_bytes()


def test_a_restoration_arm_writes_the_restorer_s_frames(tmp_path: Path, monkeypatch) -> None:
    """The restoration path, without a Stage 2 run: the restorer is replaced by a stub."""
    root = tmp_path / "data"
    build_smoke_dataset(root)
    cfg = _config(root)
    seen: list[int] = []

    class Doubler(nn.Module):
        """A restorer whose output is a known function of its input."""

        def forward(self, tensor: torch.Tensor) -> RestorerOutput:
            seen.append(int(tensor.shape[0]))
            return RestorerOutput(restored=(tensor * 2).clamp(0.0, 1.0))

    checkpoint = RestorationCheckpoint(
        family="ae",
        seed=0,
        run_dir=tmp_path / "stage2-ae",
        which="last",
        epoch=1,
        weights="ema",
        parameters=1,
        weights_sha256="0" * 64,
    )
    import src.stage6 as stage6

    monkeypatch.setattr(stage6, "load_restoration", lambda *a, **k: (Doubler(), checkpoint))
    arm = Arm(
        label="ae(seed=0)",
        kind="restoration",
        seed=0,
        family="ae",
        restoration_run=tmp_path / "stage2-ae",
        restoration_seed=0,
    )
    out = tmp_path / "frames_ae"
    manifest = materialise_arm(arm, cfg, out, "cpu")
    assert seen and all(count == 1 for count in seen), "one frame at a time, as Stage 3 does"
    assert manifest["checkpoint"]["family"] == "ae"
    assert manifest["restored_frames_changed"] > 0
    restored = sorted((out / "images" / "train").glob("*.png"))[0]
    plain = tmp_path / "plain"
    materialise_arm(
        Arm(label="none", kind="control", seed=0, preprocess=cfg.evaluation.preprocessing[0]),
        cfg,
        plain,
        "cpu",
    )
    assert restored.read_bytes() != (plain / "images" / "train" / restored.name).read_bytes()


# ---------------------------------------------------------------------------
# the class space
# ---------------------------------------------------------------------------


def test_a_trained_detector_s_predictions_are_read_in_coco_space() -> None:
    """ExDark class 5 is ``cat``, which is COCO id 15: the mapping is a lookup, not an offset."""
    from ultralytics.engine.results import Boxes

    class Stub:
        """A detector that predicts one box of ExDark class 5 on every frame."""

        def predict(self, **kwargs):
            boxes = Boxes(torch.tensor([[0.0, 0.0, 10.0, 10.0, 0.9, 5.0]]), (32, 32))
            return [SimpleNamespace(boxes=boxes, speed={})]

    mapped = ExDarkClassSpace(Stub()).predict()
    assert EXDARK_TO_COCO_ID["cat"] == 15
    assert int(mapped[0].boxes.cls[0]) == 15
    assert float(mapped[0].boxes.conf[0]) == pytest.approx(0.9)
    assert mapped[0].boxes.xyxy[0, 2] == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# early stopping
# ---------------------------------------------------------------------------


def _fake_trainer(epoch: int, value: float | None, completed: int | None = None) -> SimpleNamespace:
    """A trainer-shaped object: the hook reads ``epoch``, ``metrics`` and its results file."""
    metrics = {} if value is None else {"metrics/mAP50-95(B)": value}
    csv_path = None
    if completed is not None:
        csv_path = Path(tempfile.mkdtemp()) / "results.csv"
        lines = ["epoch,time"] + [f"{index + 1},0.0" for index in range(completed)]
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return SimpleNamespace(epoch=epoch, metrics=metrics, stop=False, csv=csv_path)


def test_early_stopping_stops_at_the_configured_patience() -> None:
    stopper = EarlyStopper(patience=2, min_delta=0.001)
    values = [0.10, 0.20, 0.20, 0.20, 0.20]
    for index, value in enumerate(values):
        trainer = _fake_trainer(index, value, completed=index + 1)
        stopper(trainer)
        if stopper.stopped_at is not None:
            break
    assert stopper.best_epoch == 2 and stopper.best == pytest.approx(0.20)
    # Epoch 2 was the best; patience 2 means the stop happens on epoch 4, not before.
    assert stopper.stopped_at == 4
    assert trainer.stop is True
    assert "patience of 2" in stopper.reason
    assert [record["epoch"] for record in stopper.records] == [1, 2, 3, 4]


def test_a_late_improvement_resets_the_patience() -> None:
    stopper = EarlyStopper(patience=2, min_delta=0.001)
    for index, value in enumerate([0.10, 0.20, 0.21, 0.30]):
        stopper(_fake_trainer(index, value, completed=index + 1))
    assert stopper.stopped_at is None
    assert stopper.best_epoch == 4


def test_the_trainer_s_final_validation_pass_is_not_an_epoch() -> None:
    """The trainer re-fires the hook after the loop, with the epoch counter bumped once."""
    stopper = EarlyStopper(patience=5, min_delta=0.0)
    stopper(_fake_trainer(0, 0.30, completed=1))
    stopper(_fake_trainer(1, 0.20, completed=2))
    assert [record["epoch"] for record in stopper.records] == [1, 2]
    # final_eval() adds one to the epoch counter and validates best.pt again, without
    # writing an epoch to the results file.
    stopper(_fake_trainer(3, 0.31, completed=2))
    assert [record["epoch"] for record in stopper.records] == [1, 2]
    assert stopper.best == pytest.approx(0.30)
    assert stopper.stopped_at is None


# ---------------------------------------------------------------------------
# a real training run: the history, the guard, the provenance, the row
# ---------------------------------------------------------------------------


def _train_once(root: Path, epochs: int, **overrides: str) -> SimpleNamespace:
    """One real training run through this stage's own code, on the synthetic tree."""
    build_smoke_dataset(root)
    cfg = _config(root, **overrides)
    logger = get_logger("stage6-test")
    trial = plan_trials(cfg, plan_arms(cfg, root / "outputs" / "runs"))[0]
    run_dir = root / "outputs" / "runs" / "20261216-000000_stage6"
    frames = run_dir / "frames" / trial.slug
    materialise_arm(trial.arm, cfg, frames, "cpu", logger)
    training = train_trial(
        trial,
        cfg,
        frames / "data.yaml",
        run_dir / "train" / trial.slug,
        "cpu",
        logger,
        init=f"{trial.model.name}.yaml",
        epochs=epochs,
    )
    return SimpleNamespace(
        cfg=cfg, trial=trial, training=training, run_dir=run_dir, frames=frames, logger=logger
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> SimpleNamespace:
    """One real training run: eight synthetic frames, three epochs, the CPU."""
    return _train_once(tmp_path_factory.mktemp("stage6") / "data", 3)


@pytest.fixture(scope="module")
def overfitting(tmp_path_factory) -> SimpleNamespace:
    """A real run that overfits: ten epochs on eight frames, without the EMA.

    Why the EMA is off here: it is a moving average over thousands of updates, and over ten
    epochs of eight frames it has barely left its initial weights, so the validation loss
    would be the same number every epoch and no gap could open. Turning it off makes the
    validation pass describe the model that just trained, which is what a short run's history
    has to show for the guard to have anything to read.
    """
    return _train_once(
        tmp_path_factory.mktemp("stage6-overfit") / "data",
        10,
        **{"stage2.optimizer.ema": "false", "stage2.optimizer.lr0": "0.01"},
    )


def test_a_real_run_stops_early_when_the_metric_plateaus(tmp_path: Path) -> None:
    """The stopper is wired into the trainer, not only into its own unit test.

    On this fixture the validation mAP is flat from the first epoch, so a patience of one
    epoch has to end a five-epoch budget after two - and the record has to say so.
    """
    run = _train_once(
        tmp_path / "data",
        5,
        **{"stage2.early_stopping.patience": "1", "stage2.early_stopping.min_delta": "0.0"},
    )
    assert run.training["epochs_budget"] == 5
    assert run.training["epochs_run"] == 2
    assert run.training["stopped_early"] is True
    assert run.training["early_stopping"]["stopped_at_epoch"] == 2
    assert "patience of 1" in run.training["early_stopping"]["reason"]
    # The final validation pass is not counted as an epoch: the decision and the history agree.
    assert [record["epoch"] for record in run.training["early_stopping"]["epochs"]] == [1, 2]
    history = json.loads(
        (run.run_dir / "train" / run.trial.slug / "history.json").read_text(encoding="utf-8")
    )
    assert len(history) == 2, "the history has one record per epoch that actually ran"


def test_the_history_carries_the_columns_the_figures_read(trained: SimpleNamespace) -> None:
    """``results.png`` draws ten series; every one of them has to be in the history file."""
    train_dir = trained.run_dir / "train" / trained.trial.slug
    rows = json.loads((train_dir / "history.json").read_text(encoding="utf-8"))
    assert len(rows) == 3
    raw = {key for key in rows[0] if "/" in key}
    trainer_series = {key for key in raw if key.startswith(("train/", "val/")) or key.startswith("metrics/")}
    # The trainer's own summary figure reads exactly these.
    expected = {
        key
        for key in trainer_series
        if key.endswith("_loss") or key.startswith("metrics/")
    }
    assert expected, "the trainer reported no series at all"
    for key in expected:
        assert key in rows[0], f"{key} is drawn by the trainer's figure but missing from history"
    # The two sums the guard reads, and the metric it reads, are there under their own names.
    assert {"train_loss", "val_loss", "val_map50_95"} <= set(rows[0])
    # And the derived figure this stage draws came out of the same records.
    curves = train_dir / "figures" / "fig_training_curves.png"
    assert curves.is_file() and curves.stat().st_size > 1000
    columns = history_columns(rows)
    assert len(columns["epoch"]) == 3 and len(columns["train/box_loss"]) == 3


def test_the_guard_fires_on_a_real_history(overfitting: SimpleNamespace) -> None:
    """The gap guard reads the columns this stage writes, and fires on a run that overfitted.

    The history is one this stage produced, through the real trainer, with the guard's own
    default thresholds - nothing here is rigged to make it fire. The same numbers spelled only
    the trainer's way fire nothing at all, which is the defect the wiring prevents: a guard
    reading ``train/box_loss`` finds no such key, and a run that overfits is reported healthy.
    """
    rows = json.loads(
        (overfitting.run_dir / "train" / overfitting.trial.slug / "history.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(rows) == 10
    history = history_columns(rows)
    diagnosis = diagnose_training(history, overfitting.cfg.stage2.early_stopping)
    assert diagnosis.epochs == 10
    assert np.isfinite(diagnosis.train_loss_end) and np.isfinite(diagnosis.val_loss_end)
    gaps = np.asarray(history["val_loss"]) - np.asarray(history["train_loss"])
    assert diagnosis.loss_gap_start == pytest.approx(float(gaps[:5].mean()), abs=1e-9)
    assert diagnosis.loss_gap_end == pytest.approx(float(gaps[-5:].mean()), abs=1e-9)
    assert diagnosis.overfitting is True, diagnosis.warnings
    assert diagnosis.gap_widened is True
    assert any("Overfitting" in warning for warning in diagnosis.warnings)
    # The record the run writes says the same thing, so the summary cannot disagree with it.
    assert overfitting.training["diagnosis"]["overfitting"] is True
    assert "Overfitting" in overfitting.training["diagnosis_warning"]

    # Only the trainer's own spellings: no train_loss, no val_loss, so no gap at all.
    unwired = {key: value for key, value in history.items() if key.startswith(("train/", "val/"))}
    silent = diagnose_training(unwired, overfitting.cfg.stage2.early_stopping)
    assert silent.overfitting is False
    assert np.isnan(silent.loss_gap_end)


def test_the_training_record_carries_the_provenance(trained: SimpleNamespace) -> None:
    record = trained.training
    assert record["seed"] == 0
    assert record["epochs_run"] == 3 and record["epochs_budget"] == 3
    assert record["init"]["sha256"] and record["init"]["digest_source"]
    assert record["recipe"]["weight_decay"] == pytest.approx(0.0005)
    assert record["recipe"]["optimizer"] == "AdamW"
    assert record["ema"]["enabled"] is True
    assert record["history"]["columns"]["epochs"] == 3
    # The trainer's own per-epoch summary is kept, not re-drawn.
    assert Path(record["figures"]["results.png"]).name == "results.png"
    # Every figure the stage keeps exists on disk.
    for name, path in record["figures"].items():
        assert Path(path).is_file(), f"{name} was recorded but not written"
    assert {"results.png", "BoxPR_curve.png", "confusion_matrix_normalized.png", "training_curves"} <= set(
        record["figures"]
    )


def test_a_trained_checkpoint_s_row_is_a_protocol_a_row(trained: SimpleNamespace) -> None:
    cfg = trained.cfg
    weights = Path(trained.training["weights"]["best"])
    if not weights.is_file():  # the record is relative to the project root
        from src.paths import resolve_recorded_path

        weights = Path(resolve_recorded_path(trained.training["weights"]["best"], cfg.project_root))
    assert weights.is_file()
    gt = build_ground_truth(cfg, trained.logger)
    row_dir = trained.run_dir / "eval" / trained.trial.slug
    result, row = evaluate_trial(
        trained.trial, cfg, gt, weights, "cpu", row_dir, trained.logger, training=trained.training, subset=True
    )
    frame = protocol_frame(result, row)
    assert tuple(frame.columns[: len(RESULT_COLUMNS)]) == RESULT_COLUMNS
    assert tuple(frame.columns[len(RESULT_COLUMNS) :]) == PROTOCOL_COLUMNS
    assert (frame["protocol"] == "B").all()
    assert (frame["arm"] == "none").all()
    assert row["subset"] is True
    assert row["train_weights_sha256"] == row["train_weights_sha256"].lower()
    assert len(row["train_weights_sha256"]) == 64
    # The row's own scoring figures, on the test split, in protocol A's layout.
    assert row["figures"], "the row recorded no figures"
    overall = frame[frame["level"] == "overall"]
    assert len(overall) == 1 and int(overall["images"].iloc[0]) == len(gt.image_paths)


def test_the_run_metadata_carries_the_commit_and_the_config_hash(trained: SimpleNamespace) -> None:
    """What ``start_run`` writes, which is what makes a table traceable to code and recipe."""
    from src.cli import finish_run, start_run
    from src.config import load_config

    cfg = load_config(CONFIG_PATH, [f"paths.data_root={trained.cfg.paths.data_root}", "device=cpu"])
    context = start_run(cfg, "stage6")
    finish_run(context, {"stage": "stage6", "protocol": "B"}, ok=True)
    metadata = json.loads((context.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["stage"] == "stage6" and metadata["ok"] is True
    assert metadata["config_hash"] and len(metadata["config_hash"]) == 64
    assert metadata["provenance"]["config"]["resolved_sha256"] == metadata["config_hash"]
    assert metadata["provenance"]["git"]["commit"]
    assert metadata["seed"] == cfg.seed
    # A stage-5 run directory is a stage-5 run directory to the code that lists runs, so it
    # can never be picked up as an interrupted Stage 2 training run.
    from src.runs import classify, run_kind

    assert run_kind(context.run_dir)[0] == "Stage 6 protocol B run"
    assert classify(context.run_dir) == "partial"  # no stage6.json yet


def test_the_table_puts_the_control_arm_first_and_computes_the_delta() -> None:
    from src.stage6 import table_markdown, table_rows

    entries = [
        {"preprocessing": "none", "arm_kind": "control", "model": "yolo26s", "detector_seed": 0,
         "map50": 0.10, "map50_95": 0.05, "map50_ci": [0.01, 0.2], "map50_95_ci": [0.01, 0.1],
         "training": {"epochs_run": 10, "best_epoch": 8, "stopped_early": False}},
        {"preprocessing": "ae(seed=0)", "arm_kind": "restoration", "model": "yolo26s",
         "detector_seed": 0, "map50": 0.14, "map50_95": 0.07, "map50_ci": [0.02, 0.3],
         "map50_95_ci": [0.02, 0.12],
         "training": {"epochs_run": 10, "best_epoch": 9, "stopped_early": True}},
    ]
    table = table_rows(entries)
    assert table["delta_map50_95"].iloc[1] == pytest.approx(0.02)
    assert pd.isna(table["delta_map50_95"].iloc[0])
    markdown = table_markdown(table)
    assert "| ae(seed=0) | restoration |" in markdown and "+0.0200" in markdown


def test_the_smoke_tree_is_rebuilt_from_scratch_each_run(tmp_path: Path) -> None:
    """A smoke tree is scratch, and the second run has to produce the first run's tree.

    Writing over whatever was there left the previous run's frames in place, so the counts
    drifted - ten training frames for an eight-frame plan - and a stale tree from another
    builder made the membership check compare two different splits.
    """
    root = tmp_path / "smoke"
    first = build_smoke_dataset(root)
    stale = root / "processed" / "exdark_yolo" / "images" / "train" / "stale.png"
    stale.write_bytes(b"not a frame")

    second = build_smoke_dataset(root)

    assert second["splits"] == first["splits"]
    train_frames = sorted(
        path.name for path in (root / "processed" / "exdark_yolo" / "images" / "train").iterdir()
    )
    assert "stale.png" not in train_frames
    assert len(train_frames) == first["splits"]["train"]


def test_the_smoke_run_names_no_exclusion_list(tmp_path: Path) -> None:
    """A synthetic tree holds none of the ten excluded frames, and the exclusion loader refuses
    a list whose frames are not in the split rather than applying the half it recognises. The
    grid's smoke names no list for exactly that reason; this stage's smoke did not, so
    ``python scripts/run_stage6.py --smoke`` stopped in build_ground_truth as soon as a raw
    smoke tree from another builder was on disk."""
    from conftest import load_script  # noqa: PLC0415 - the shared script importer
    from src.cli import read_config  # noqa: PLC0415 - the script reads the config the same way

    script = load_script("run_stage6")
    args = script.parse_args(["--smoke", "--data-root", str(tmp_path)])
    overrides = script.smoke_overrides(args)
    assert 'data.exdark.exclusions_file=""' in overrides

    cfg = read_config(script._namespace_with_overrides(args, overrides))
    built = build_smoke_dataset(Path(cfg.paths.data_root))
    raw = Path(cfg.paths.exdark_raw)
    raw.mkdir(parents=True, exist_ok=True)
    split_column = {"train": 1, "val": 2, "test": 3}
    rows = [
        f"smoke_{split}_{index:02d}.jpg 11 2 2 {split_column[split]}"
        for split, count in built["splits"].items()
        for index in range(count)
    ]
    (raw / cfg.data.exdark.classlist_filename).write_text(
        "Name | Class | Light | In/Out | Train/Val/Test\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )

    ground_truth = build_ground_truth(cfg, get_logger("test-stage6-smoke"))

    assert len(ground_truth.image_paths) == built["splits"]["test"]


def test_run_stage6_quotes_the_split_the_pipeline_actually_measures() -> None:
    """The ten excluded duplicates leave the validation and test splits only.

    Nothing comes off train, so the training split is the official 3,000 frames and an arm
    materialises 4,796. The document said 2,940 and 4,736 - numbers no run can produce, and
    the timing table was scaled to them.
    """
    repo = Path(__file__).resolve().parents[1]
    excluded = json.loads((repo / "configs" / "exdark_excluded_images.json").read_text(encoding="utf-8"))
    removed: dict[str, int] = {}
    for entry in excluded["excluded"]:
        removed[str(entry["split"])] = removed.get(str(entry["split"]), 0) + 1
    counts = {
        split: total - removed.get(split, 0)
        for split, total in OFFICIAL_SPLIT_IMAGES.items()
    }

    document = (repo / "RUN_STAGE6.md").read_text(encoding="utf-8")

    assert f"the {counts['train']:,}-frame training split" in document
    assert f"the {counts['val']:,}-frame validation split" in document
    assert f"({counts['train'] + counts['val']:,} frames" in document


def test_a_class_index_outside_the_twelve_raises_instead_of_being_clipped() -> None:
    """A twelve-class model cannot emit index 12 today, which is why clipping it would go
    unnoticed if a later change made it possible: the box would be reported under the last
    class's name, in the COCO space the scoring code reads."""
    from ultralytics.engine.results import Boxes

    class Stub:
        """A detector that predicts ExDark class 12, which does not exist."""

        def predict(self, **kwargs):
            boxes = Boxes(torch.tensor([[0.0, 0.0, 10.0, 10.0, 0.9, 12.0]]), (32, 32))
            return [SimpleNamespace(boxes=boxes, speed={})]

    with pytest.raises(ValueError) as error:
        ExDarkClassSpace(Stub()).predict()

    assert "12" in str(error.value)
    assert "0..11" in str(error.value)
