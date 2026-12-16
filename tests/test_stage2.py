"""Stage 2 end to end, on a synthetic tree, on the CPU, in a few seconds.

These are the tests that would have caught the failures that matter: a trainer
that writes no checkpoint, a resume that silently starts over, a GAN step that
never updates its discriminator, a figure drawn from nothing - and, since the
split was fixed, a training run that reads the test set, or a run that stops
early and calls the stopping point a result.

The data is synthetic and the numbers mean nothing; the wiring is what is checked.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from src.config import load_config
from src.data.datamodule import LOLPairDataset, set_loader_epoch
from src.data.synthetic import build_synthetic_lol
from src.evaluate_restoration import aggregate, evaluate_checkpoint
from src.logging_utils import get_logger
from src.plots import plot_restoration_samples, plot_restoration_training_history
from src.train import _Trainer, learning_rate_at, train_family

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "stage2.yaml"


@pytest.fixture
def stage2_config(tmp_path: Path):
    """The real Stage 2 config, shrunk to a CPU-sized run over synthetic pairs.

    ``split_file`` is left empty so the split is generated from the synthetic
    stems: the committed file describes the real 485 pairs, and the point of that
    fallback is exactly this case.
    """
    data_root = tmp_path / "data"
    build_synthetic_lol(
        data_root / "raw" / "lol" / "lol_dataset", train_pairs=6, val_pairs=3, size=(96, 64)
    )
    return load_config(
        CONFIG,
        [
            f"paths.data_root={data_root}",
            "device=cpu",
            "num_workers=0",
            "stage2.restoration.batch=2",
            "stage2.restoration.eval_batch=2",
            "stage2.restoration.data.patch_size=64",
            "stage2.restoration.data.split_file=\"\"",
            "stage2.restoration.data.val_count=2",
            "stage2.restoration.preview_images=1",
            "stage2.restoration.epochs=1",
            "stage2.restoration.loss.perceptual_pretrained=false",
            "stage2.restoration.eval_lpips=false",
        ],
    )


def test_a_short_run_writes_checkpoints_history_and_figures(stage2_config, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    result = train_family("ae", 0, stage2_config, get_logger("test"), run_dir)

    for name in ("last.pt", "best.pt", "history.json", "history.csv", "results.json", "summary.md"):
        assert (run_dir / name).is_file(), name

    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    assert len(history) == 1
    row = history[0]
    assert row["epoch"] == 1
    assert math.isfinite(row["val_psnr"])
    assert math.isfinite(row["val_ssim"])
    assert math.isfinite(row["val_psnr_input"])
    assert row["train_loss"] > 0

    figures = [Path(path) for path in result["figures"]]
    assert any("fig_training" in path.name for path in figures)
    assert any("fig_samples" in path.name for path in figures)
    assert all(path.is_file() for path in figures)

    assert result["generator_parameters"] > 0
    assert result["parameter_budget"]["within_tolerance"] is True
    assert result["discriminator_parameters"] == 0
    assert result["device"] == "cpu"


def test_the_primary_result_is_the_last_epoch_of_the_budget(stage2_config, tmp_path: Path) -> None:
    result = train_family(
        "ae", 0, stage2_config, get_logger("test"), tmp_path / "run", epochs=2
    )
    assert result["budget_epochs"] == 2
    assert result["epochs_run"] == 2
    assert result["budget_completed"] is True
    assert result["guard"] == {"fired": False, "reason": None}
    # The reported number is the last epoch, not the best one, and the best is kept
    # beside it as a secondary result.
    assert result["primary"]["epoch"] == 2
    assert 1 <= result["best_by_validation"]["epoch"] <= 2
    assert result["primary"]["checkpoint"].endswith("last.pt")
    assert result["best_by_validation"]["checkpoint"].endswith("best.pt")


def test_the_summary_states_that_the_reported_weights_are_averaged(
    stage2_config, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    train_family("ae", 0, stage2_config, get_logger("test"), run_dir)
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "EMA average of the generator weights" in summary
    assert "primary" in summary and "best by validation" in summary
    assert "eval15" in summary and "evaluate_stage2.py" in summary


def test_the_vae_records_its_kl_per_epoch(stage2_config, tmp_path: Path) -> None:
    run_dir = tmp_path / "vae"
    result = train_family("vae", 0, stage2_config, get_logger("test"), run_dir, epochs=2)
    assert result["kl"]["beta"] == pytest.approx(1.5e-4)
    assert result["kl"]["epochs_recorded"] == 2
    assert result["kl"]["final"] > 0
    # The share of the loss the KL is worth, and how much of the posterior sits on
    # the clamp, travel with the run: they are what says whether this family is a
    # VAE at all, rather than a question to be answered by reading the loss code.
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    for row in history:
        assert 0.0 <= row["train_kl_share"] < 1.0, row["train_kl_share"]
        assert 0.0 <= row["train_kl_saturated"] <= 1.0, row["train_kl_saturated"]
    assert result["kl"]["share_final"] is not None
    assert result["kl"]["saturated_max"] is not None
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "KL: beta" in summary
    assert "of the loss at the last epoch" in summary


def test_resuming_continues_instead_of_starting_over(stage2_config, tmp_path: Path) -> None:
    first = train_family("ae", 0, stage2_config, get_logger("test"), tmp_path / "first")
    assert first["epochs_run"] == 1

    resumed = train_family(
        "ae",
        0,
        stage2_config,
        get_logger("test"),
        tmp_path / "resumed",
        resume=tmp_path / "first" / "last.pt",
        epochs=3,
    )
    history = json.loads(Path(resumed["history"]).read_text(encoding="utf-8"))
    assert [row["epoch"] for row in history] == [1, 2, 3], "the history carried over"
    assert resumed["epochs_run"] == 3


def test_a_checkpoint_of_the_wrong_family_is_refused(stage2_config, tmp_path: Path) -> None:
    train_family("ae", 0, stage2_config, get_logger("test"), tmp_path / "ae")
    with pytest.raises(ValueError, match="not 'vae'"):
        train_family(
            "vae",
            0,
            stage2_config,
            get_logger("test"),
            tmp_path / "vae",
            resume=tmp_path / "ae" / "last.pt",
        )


def test_the_gan_trains_a_discriminator_as_well(stage2_config, tmp_path: Path) -> None:
    run_dir = tmp_path / "gan"
    result = train_family("gan", 0, stage2_config, get_logger("test"), run_dir, limit_batches=1)

    assert result["discriminator_parameters"] > 0
    row = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))[0]
    assert "train_adversarial" in row
    assert "train_discriminator" in row

    checkpoint = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
    assert checkpoint["discriminator"] is not None
    assert checkpoint["discriminator_optimizer"] is not None
    assert checkpoint["ema"] is not None
    assert checkpoint["family"] == "gan"


def test_training_never_opens_the_test_split(stage2_config, tmp_path: Path, monkeypatch) -> None:
    """The strongest form of the guarantee: record every directory a dataset opens."""
    opened: list[str] = []
    original = LOLPairDataset.__init__

    def spy(self, root, split, *args, **kwargs):  # noqa: ANN001 - test double
        opened.append(f"{Path(root).name}/{split}")
        return original(self, root, split, *args, **kwargs)

    monkeypatch.setattr(LOLPairDataset, "__init__", spy)
    train_family("ae", 0, stage2_config, get_logger("test"), tmp_path / "run")

    assert opened, "the training run opened no dataset at all"
    assert not [path for path in opened if path.endswith("/eval15")], opened
    assert len(opened) == 2, "exactly two loaders: the training half and the validation half"


def test_a_non_finite_gradient_increments_the_skipped_step_counter(
    stage2_config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The counter the epoch line prints has to move when a step is thrown away.

    A run whose steps are being skipped must not look like a run that is learning
    slowly, so this drives one poisoned batch through the real trainer and checks
    the three numbers it reports: the epoch average, the run total and the attempts.
    """
    from src.losses import LossBreakdown

    trainer = _Trainer(
        "ae", 0, stage2_config, get_logger("test"), tmp_path / "skips", epochs=1, limit_batches=1
    )
    original = trainer.objective

    def poisoned(output, high, **kwargs):
        breakdown = original(output, high, **kwargs)
        return LossBreakdown(total=breakdown.total * float("inf"), terms=dict(breakdown.terms))

    monkeypatch.setattr(trainer, "objective", poisoned)
    averages = trainer._train_epoch()
    assert averages["skipped"] == 1.0
    assert averages["batches"] == 1.0
    assert trainer.skipped_steps == 1
    assert trainer.steps_attempted == 1


def test_the_guard_fires_on_a_non_finite_loss(stage2_config, tmp_path: Path) -> None:
    trainer = _Trainer("ae", 0, stage2_config, get_logger("test"), tmp_path / "guard")
    trainer.state.history = [
        {"epoch": 1.0, "train_loss": 1.0, "val_psnr": 10.0},
        {"epoch": 2.0, "train_loss": float("nan"), "val_psnr": 10.0},
        {"epoch": 3.0, "train_loss": float("nan"), "val_psnr": 10.0},
    ]
    reason = trainer._guard_reason()
    assert reason is not None and "non-finite" in reason


def test_the_guard_fires_when_the_loss_explodes(stage2_config, tmp_path: Path) -> None:
    trainer = _Trainer("ae", 0, stage2_config, get_logger("test"), tmp_path / "guard")
    trainer.state.history = [
        {"epoch": 1.0, "train_loss": 0.5, "val_psnr": 10.0},
        {"epoch": 2.0, "train_loss": 6.0, "val_psnr": 10.0},
    ]
    reason = trainer._guard_reason()
    assert reason is not None
    assert "explode" in reason.lower() or "more than" in reason


def test_the_guard_does_not_fire_on_a_plateau(stage2_config, tmp_path: Path) -> None:
    """A flat validation curve is what a fixed budget looks like, not a failure."""
    trainer = _Trainer("ae", 0, stage2_config, get_logger("test"), tmp_path / "guard")
    trainer.state.history = [
        {"epoch": float(index), "train_loss": 0.5 - 0.01 * index, "val_psnr": 12.0}
        for index in range(1, 21)
    ]
    assert trainer._guard_reason() is None


def test_learning_rate_warms_up_and_then_decays() -> None:
    rates = [
        learning_rate_at(step, total_steps=100, warmup_steps=10, lr0=1e-4, lrf=0.01)
        for step in range(100)
    ]
    assert rates[0] == pytest.approx(1e-5), "the first step is a tenth of the peak"
    assert rates[9] == pytest.approx(1e-4), "warmup ends at the peak rate"
    assert rates[10] == pytest.approx(1e-4, rel=1e-6)
    # The last step is one short of the end of the schedule, so it lands just
    # above lrf * lr0 rather than on it.
    assert 1e-6 <= rates[-1] < 1.1e-6, "cosine decays to lrf * lr0"


def test_the_test_step_scores_the_held_out_frames_once(stage2_config, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    result = train_family("ae", 0, stage2_config, get_logger("test"), run_dir)

    score = evaluate_checkpoint(run_dir, which="last", device="cpu", use_lpips=False)
    assert score.test_split == "eval15"
    assert score.images == 3, "the three synthetic test pairs, and nothing else"
    assert math.isfinite(score.psnr) and math.isfinite(score.ssim)
    assert score.family == "ae"
    assert score.checkpoint_epoch == result["primary"]["epoch"]
    assert score.reported_weights == "ema"
    assert score.budget_completed is True


def test_the_test_table_carries_a_mean_and_a_spread(stage2_config, tmp_path: Path) -> None:
    scores = []
    for seed in (0, 1):
        run_dir = tmp_path / f"run-{seed}"
        train_family("ae", seed, stage2_config, get_logger("test"), run_dir)
        scores.append(evaluate_checkpoint(run_dir, which="last", device="cpu", use_lpips=False))

    table = aggregate(scores)
    summary = table["families"]["ae"]
    assert summary["runs"] == 2
    assert summary["seeds"] == [0, 1]
    assert summary["psnr"]["std"] is not None
    assert len(table["runs"]) == 2

    single = aggregate(scores[:1])["families"]["ae"]
    assert single["psnr"]["std"] is None, "one seed says nothing about the spread"


def test_the_training_figure_is_drawn_from_a_real_history(tmp_path: Path) -> None:
    history = {
        "epoch": [1, 2, 3],
        "train_loss": [1.0, 0.8, 0.6],
        "train_l1": [0.5, 0.4, 0.3],
        "train_ssim": [0.5, 0.4, 0.3],
        "val_psnr": [12.0, 13.0, 13.5],
        "val_psnr_raw": [11.0, 12.5, 13.6],
        "val_psnr_input": [8.0, 8.0, 8.0],
        "val_ssim": [0.4, 0.5, 0.55],
        "val_lpips": [0.6, 0.5, 0.45],
    }
    path = plot_restoration_training_history(history, tmp_path / "fig.png")
    assert path is not None and path.is_file()

    rows = [{key: values[index] for key, values in history.items()} for index in range(3)]
    assert plot_restoration_training_history(rows, tmp_path / "fig_rows.png") is not None
    assert plot_restoration_training_history(None, tmp_path / "none.png") is None
    assert plot_restoration_training_history({}, tmp_path / "empty.png") is None


def test_the_sample_figure_handles_a_missing_reference(tmp_path: Path) -> None:
    sample = {
        "low": torch.rand(3, 32, 32),
        "restored": torch.rand(3, 32, 32),
        "high": torch.rand(3, 32, 32),
        "label": "1",
    }
    path = plot_restoration_samples(
        [sample, {"low": sample["low"], "restored": sample["restored"]}], tmp_path / "s.png"
    )
    assert path is not None and path.is_file()
    assert plot_restoration_samples([], tmp_path / "none.png") is None


def test_resuming_refuses_a_checkpoint_from_another_recipe(stage2_config, tmp_path: Path) -> None:
    """The audit's case: a checkpoint of the same family and seed, another recipe.

    ``load_checkpoint`` compared only the family, so a checkpoint trained with mixed
    precision on, another learning rate or another epoch budget resumed as if it were
    this run: the optimiser state, the schedule and the augmentation all disagreed
    with the recipe the new run was told to use.
    """
    from src.config import load_config, recipe_fingerprint

    train_family("ae", 0, stage2_config, get_logger("test"), tmp_path / "first")
    other = load_config(
        CONFIG,
        [
            f"paths.data_root={stage2_config.paths.data_root}",
            "device=cpu",
            "num_workers=0",
            "stage2.restoration.data.patch_size=64",
            'stage2.restoration.data.split_file=""',
            "stage2.restoration.data.val_count=2",
            "stage2.restoration.epochs=1",
            "stage2.restoration.eval_lpips=false",
            # One setting away from the run whose checkpoint is being resumed: the
            # learning rate. Nothing else in the recipe changes.
            "stage2.restoration.optimizer.lr0=0.01",
        ],
    )
    assert recipe_fingerprint(other) != recipe_fingerprint(stage2_config)
    with pytest.raises(ValueError, match="different recipe"):
        train_family(
            "ae",
            0,
            other,
            get_logger("test"),
            tmp_path / "other",
            resume=tmp_path / "first" / "last.pt",
        )


def test_resuming_refuses_a_checkpoint_from_another_seed(stage2_config, tmp_path: Path) -> None:
    train_family("ae", 0, stage2_config, get_logger("test"), tmp_path / "seed0")
    with pytest.raises(ValueError, match="seed 0, not seed 1"):
        train_family(
            "ae",
            1,
            stage2_config,
            get_logger("test"),
            tmp_path / "seed1",
            resume=tmp_path / "seed0" / "last.pt",
        )


def test_the_epoch_line_prints_the_batch_count_it_ran(stage2_config, tmp_path: Path) -> None:
    """The audit's "skipped 5/0": the row stores ``batches``, the line read ``train_batches``."""
    from src.train import format_epoch_line

    row = {"epoch": 1, "train_loss": 0.5, "train_skipped": 5, "batches": 12, "val_psnr": 12.5,
           "val_psnr_input": 10.0, "val_ssim": 0.5, "seconds": 3.0}
    assert "skipped 5/12" in format_epoch_line(row, 100)
    # A row from a real epoch carries the same key the line reads.
    run_dir = tmp_path / "run"
    result = train_family("ae", 0, stage2_config, get_logger("test"), run_dir, epochs=1)
    history = json.loads(Path(result["history"]).read_text(encoding="utf-8"))
    assert history[-1]["batches"] >= 1
    assert "train_batches" not in history[-1]


def test_an_interrupted_run_is_not_reported_as_completing_its_budget(
    stage2_config, tmp_path: Path
) -> None:
    """The audit's case: no results.json, and the test row still said budget_completed True."""
    run_dir = tmp_path / "run"
    train_family("ae", 0, stage2_config, get_logger("test"), run_dir)
    (run_dir / "results.json").unlink()
    score = evaluate_checkpoint(run_dir, which="last", device="cpu", use_lpips=False)
    assert score.budget_completed is False
    assert any("did not complete its epoch budget" in note for note in score.notes)


def test_a_truncated_results_json_is_not_a_completed_budget(stage2_config, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    train_family("ae", 0, stage2_config, get_logger("test"), run_dir)
    (run_dir / "results.json").write_text('{"family": "ae", "budget_compl', encoding="utf-8")
    score = evaluate_checkpoint(run_dir, which="last", device="cpu", use_lpips=False)
    assert score.budget_completed is False


def test_a_missing_eval15_stops_the_run_instead_of_skipping_the_guard(
    stage2_config, tmp_path: Path
) -> None:
    """The audit's case: the check that keeps the test set out of training warned and returned."""
    import shutil

    run_dir = tmp_path / "run"
    lol_root = stage2_config.paths.lol_root
    shutil.move(str(lol_root / "eval15"), str(tmp_path / "eval15-moved"))
    # The guard runs in the constructor, before any data is loaded: the run cannot
    # start at all, which is the point.
    with pytest.raises(ValueError, match="cannot prove it never trained on test frames"):
        _Trainer("ae", 0, stage2_config, get_logger("test"), run_dir)


def _config_with_three_val_batches(tmp_path: Path):
    """A config whose validation split is three batches of two, so a cap of one is visible."""
    data_root = tmp_path / "data-val"
    build_synthetic_lol(
        data_root / "raw" / "lol" / "lol_dataset", train_pairs=10, val_pairs=8, size=(96, 64)
    )
    return load_config(
        CONFIG,
        [
            f"paths.data_root={data_root}",
            "device=cpu",
            "num_workers=0",
            "stage2.restoration.batch=2",
            "stage2.restoration.eval_batch=2",
            "stage2.restoration.data.patch_size=64",
            "stage2.restoration.data.split_file=\"\"",
            "stage2.restoration.data.val_count=6",
            "stage2.restoration.preview_images=1",
            "stage2.restoration.epochs=1",
            "stage2.restoration.loss.perceptual_pretrained=false",
            "stage2.restoration.eval_lpips=false",
        ],
    )


def test_a_capped_validation_says_so_and_an_uncapped_one_reports_the_full_split(
    tmp_path: Path,
) -> None:
    """A validation score on a fraction of the split must never pass for the split's score.

    The cap is a smoke-run switch. The run's own log has to carry both numbers, the cap and
    how much of the split it covers, so the score printed beside it cannot be read as the
    run's validation result.
    """
    import logging

    def run(limit: int | None, name: str) -> list[str]:
        lines: list[str] = []

        class Collect(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                lines.append(record.getMessage())

        logger = get_logger(f"test-{name}")
        handler = Collect()
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            train_family(
                "ae",
                0,
                _config_with_three_val_batches(tmp_path),
                logger,
                tmp_path / name,
                max_val_batches=limit,
            )
        finally:
            logger.removeHandler(handler)
        return lines

    capped = run(1, "capped")
    capped_text = "\n".join(capped)
    assert "CAPPED to 1 batch(es) of 3" in capped_text, capped_text
    assert "fraction of the validation split" in capped_text, capped_text

    uncapped = run(None, "uncapped")
    uncapped_text = "\n".join(uncapped)
    assert "validation covers the whole split: 3 batch(es), 6 frame(s)" in uncapped_text, uncapped_text
    assert "CAPPED" not in uncapped_text, uncapped_text


def test_a_non_finite_discriminator_gradient_increments_its_own_counter(
    stage2_config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A critic whose steps are being thrown away must not be invisible.

    The generator can be training while the discriminator is not, and a GAN with a
    dead critic is a different result from a GAN with a working one. The two
    counters are independent on purpose, so this poisons only the discriminator's
    step and asserts that the generator's counter stays at zero.
    """
    from src import train as train_module

    trainer = _Trainer(
        "gan", 0, stage2_config, get_logger("test"), tmp_path / "skips", epochs=1, limit_batches=1
    )
    real_grad_step = train_module._grad_step

    def fake_grad_step(total, optimizer, scaler, module, clip):
        if module is trainer.discriminator:
            optimizer.zero_grad(set_to_none=True)
            return float("inf"), False
        return real_grad_step(total, optimizer, scaler, module, clip)

    monkeypatch.setattr(train_module, "_grad_step", fake_grad_step)
    averages = trainer._train_epoch()

    assert averages["discriminator_skipped"] == 1.0
    assert averages["skipped"] == 0.0
    assert trainer.discriminator_skipped_steps == 1
    assert trainer.skipped_steps == 0


def test_every_family_trains_on_the_same_crops_and_a_new_view_each_epoch(
    stage2_config, tmp_path: Path
) -> None:
    """The guarantee the comparison rests on, checked through the real loaders.

    All three families must see the same crop of the same frame in the same epoch,
    or the families are being compared on different data. And the crop must change
    between epochs, or a 100-epoch run is 100 passes over one fixed augmented set.
    """
    trainers = {
        family: _Trainer(family, 0, stage2_config, get_logger("test"), tmp_path / family)
        for family in ("ae", "vae", "gan")
    }

    def first_batch(trainer, epoch: int) -> torch.Tensor:
        set_loader_epoch(trainer.train_loader, epoch)
        return next(iter(trainer.train_loader))["low"]

    epoch_one = {family: first_batch(trainer, 1) for family, trainer in trainers.items()}
    assert torch.equal(epoch_one["ae"], epoch_one["vae"])
    assert torch.equal(epoch_one["ae"], epoch_one["gan"])

    epoch_two = {family: first_batch(trainer, 2) for family, trainer in trainers.items()}
    assert torch.equal(epoch_two["ae"], epoch_two["vae"])
    assert not torch.equal(epoch_one["ae"], epoch_two["ae"]), (
        "the second epoch handed the network the same crop as the first"
    )


def _config_with_split_file(tmp_path: Path, split_path: Path):
    """The real Stage 2 config over synthetic pairs, with a split file it must read."""
    data_root = tmp_path / "data"
    build_synthetic_lol(
        data_root / "raw" / "lol" / "lol_dataset", train_pairs=6, val_pairs=3, size=(96, 64)
    )
    return load_config(
        CONFIG,
        [
            f"paths.data_root={data_root}",
            "device=cpu",
            "num_workers=0",
            "stage2.restoration.batch=2",
            "stage2.restoration.eval_batch=2",
            "stage2.restoration.data.patch_size=64",
            f'stage2.restoration.data.split_file="{split_path}"',
            "stage2.restoration.data.val_count=2",
            "stage2.restoration.preview_images=0",
            "stage2.restoration.epochs=1",
            "stage2.restoration.loss.perceptual_pretrained=false",
            "stage2.restoration.eval_lpips=false",
        ],
    )


def _write_split_over_synthetic_pairs(tmp_path: Path, config) -> tuple[Path, object]:
    """Write a split file over the synthetic pairs, with the configured seed."""
    from src.data.lol_split import build_split, write_split_file

    data = config.stage2.restoration.data
    directory = config.paths.lol_root / data.train_split / "low"
    stems = sorted(path.stem for path in directory.glob("*.png"))
    split = build_split(stems, seed=data.split_seed, val_count=data.val_count)
    path = write_split_file(tmp_path / "split.json", split)
    return path, split


def test_the_trainer_reads_the_configured_split_file_rather_than_generating_one(tmp_path: Path) -> None:
    """The file a run reads is the file that was committed, and the summary says so.

    A generated split is a split no file records: the pairs held out exist only inside
    that run, so a second run of the same seed on a tree with one more pair quietly
    trains and validates on different frames. The trainer has to take the configured
    file's halves, record the fingerprint of exactly those halves, and say where they
    came from.
    """
    placeholder = tmp_path / "split.json"
    config = _config_with_split_file(tmp_path, placeholder)
    path, split = _write_split_over_synthetic_pairs(tmp_path, config)

    run_dir = tmp_path / "run"
    result = train_family("ae", 0, config, get_logger("test"), run_dir)

    assert result["split"]["source"] == "file"
    assert result["split"]["seed"] == split.seed
    assert result["split"]["counts"] == {"train": 4, "val": 2}
    assert result["split"]["fingerprint"] == split.fingerprint()
    written = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert written["split"]["fingerprint"] == split.fingerprint()
    assert written["split"]["source"] == "file"


def test_the_trainer_refuses_a_split_file_that_does_not_describe_the_pairs(tmp_path: Path) -> None:
    """The run stops rather than rewriting the file it was given.

    Rewriting it here would change which frames the run trains on and which frames
    choose its best epoch, silently, and a resume against the old checkpoint would
    then continue on pairs the earlier epochs never saw.
    """
    from src.data.lol_split import build_split, write_split_file

    stale = write_split_file(
        tmp_path / "split.json", build_split([f"other{index}" for index in range(6)], seed=0, val_count=2)
    )
    config = _config_with_split_file(tmp_path, stale)
    with pytest.raises(ValueError, match="will not regenerate"):
        train_family("ae", 0, config, get_logger("test"), tmp_path / "run")


def test_resuming_refuses_a_checkpoint_from_another_split(stage2_config, tmp_path: Path) -> None:
    """The split file's path is in the recipe; the pairs inside it are not.

    Regenerating the split, or adding a pair to ``our485``, leaves the recipe fingerprint
    unchanged, so a resume used to continue a run on a different train and validation
    set: the rest of the budget is spent on frames the checkpoint never saw, and
    ``best.pt`` is chosen on a validation half the earlier epochs never scored against.
    """
    from src.data.lol_split import resolve_split

    data = stage2_config.stage2.restoration.data
    train_dir = stage2_config.paths.lol_root / "our485"

    def split_fingerprint() -> str:
        stems = sorted(path.stem for path in (train_dir / "low").glob("*.png"))
        split, _source = resolve_split(
            stems, split_file=None, val_count=data.val_count, seed=data.split_seed
        )
        return split.fingerprint()

    first = tmp_path / "first"
    train_family("ae", 0, stage2_config, get_logger("test"), first)
    before = split_fingerprint()

    # A pair the first run never had. The split is generated from the stems on disk, so
    # the validation half moves with them.
    for side in ("low", "high"):
        source = sorted((train_dir / side).glob("*.png"))[0]
        (train_dir / side / "extra.png").write_bytes(source.read_bytes())
    assert split_fingerprint() != before, (
        "the added pair left the split unchanged, so this test cannot tell a split check "
        "from no check at all"
    )

    with pytest.raises(ValueError, match="trained on the split"):
        train_family(
            "ae",
            0,
            stage2_config,
            get_logger("test"),
            tmp_path / "second",
            resume=first / "last.pt",
        )


def test_the_run_summary_records_the_lpips_version_not_only_the_backbone(
    stage2_config, tmp_path: Path
) -> None:
    """With LPIPS off the column is null, and it exists: the key is part of the record.

    A summary that records the backbone and omits the package version cannot say which
    definition of LPIPS a table quoted. The value is ``None`` here because this run has
    LPIPS disabled; the test is that the field is there to be filled.
    """
    trainer = _Trainer("ae", 0, stage2_config, get_logger("test"), tmp_path / "run", epochs=1, limit_batches=1)
    described = trainer.describe()
    assert "lpips_version" in described
    assert described["lpips"] is None
    assert described["lpips_version"] is None


def test_a_test_frame_sharing_a_training_name_is_refused(stage2_config, tmp_path: Path) -> None:
    """The assertion that keeps eval15 out of training has to fire, not merely exist.

    The trainer never loads eval15. The only thing between a dataset whose test folder
    shares a filename with a training pair and a run that trains on test frames is
    _assert_test_set_disjoint, and nothing tested it: deleting the method left the suite
    green, because the other test checks which directories a loader opens, not this guard.
    """
    import shutil

    root = stage2_config.paths.lol_root
    eval_low = root / "eval15" / "low"
    train_stem = sorted(path.name for path in (root / "our485" / "low").iterdir())[0]
    source = sorted(eval_low.iterdir())[0]
    shutil.copyfile(source, eval_low / train_stem)

    with pytest.raises(ValueError, match="would see test frames"):
        _Trainer("ae", 0, stage2_config, get_logger("test"), tmp_path / "overlap")


def test_a_real_run_records_the_validation_loss_the_gap_guard_reads(
    stage2_config, tmp_path: Path
) -> None:
    """The overfitting guard compares the training loss with a validation loss.

    The validation pass used to score PSNR, SSIM and LPIPS only, so the history a real
    run wrote carried no ``val_loss``: the gap branch in :mod:`src.diagnostics` could
    only ever fire on a history a test built by hand, and never on a run. The check is
    one Amir asked for, so the number it reads has to come out of the run itself.
    """
    from src.diagnostics import diagnose_training
    from src.train import _diagnostics_patience

    trainer = _Trainer(
        "ae", 0, stage2_config, get_logger("test"), tmp_path / "gap", epochs=2, limit_batches=1
    )
    trainer.run()

    history = json.loads((tmp_path / "gap" / "history.json").read_text())
    assert len(history) == 2, history
    for row in history:
        assert math.isfinite(row["val_loss"]), row
        assert math.isfinite(row["train_loss"]), row

    # The guard's two numbers, computed from the run's own history rather than a fake.
    columns = {key: [row.get(key, float("nan")) for row in history] for key in history[0]}
    diagnosis = diagnose_training(
        columns, _diagnostics_patience(stage2_config.stage2.restoration)
    )
    assert math.isfinite(diagnosis.loss_gap_start), diagnosis
    assert math.isfinite(diagnosis.loss_gap_end), diagnosis
