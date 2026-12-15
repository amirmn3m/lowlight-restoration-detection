"""Score a trained restoration model on the LOL test split, once.

This module exists so that the test number cannot come out of the training loop.
Training reads the 440/45 split and never opens ``eval15``; this is the only code
that does, it runs after training, and it runs once per trained model.

The checkpoint carries the family and the architecture, and the run directory
carries ``config.yaml`` - the merged configuration that run actually used - so a
model is rebuilt exactly as it was trained without re-reading the stage files,
which may have moved on since.

Reported weights: the EMA average when the run kept one (that is what the run
reported during training and what the checkpoint holds under ``ema``), otherwise
the raw generator weights. Which one was used is written into every row.

Measured on the network's own output, not on a saved frame: PSNR, SSIM and LPIPS are
computed on ``model(low).restored`` exactly as it leaves the network. The decoder ends in
a sigmoid (``src/models/unet.py``), so the output is already inside ``[0, 1]`` and the
clamp Stage 3 applies (``src/stage3.py``) changes nothing. The only difference between the
number in this table and a number recomputed from the saved Stage 3 frame is the 8-bit
round trip that frame needs for the detector to read it, which moved PSNR by 0.028 dB
(14.3170 to 14.3447) and SSIM by 0.0004 on the smoke fixture. The training loop's
validation pass (``src/train.py``) measures the same tensor, so the validation and test
tables agree with each other.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch

from src.config import load_config
from src.data.datamodule import build_lol_loader
from src.checkpoint import load_payload, verify_digest
from src.image_metrics import LPIPSMetric, ScoreAccumulator, psnr, ssim
from src.logging_utils import get_logger
from src.models import build_restorer
from src.runtime import resolve_device

__all__ = ["TestScore", "aggregate", "evaluate_checkpoint", "read_run_config"]

#: Which file in a run directory holds which checkpoint.
CHECKPOINTS = {"last": "last.pt", "best": "best.pt"}


@dataclass
class TestScore:
    """One trained model scored once on the test split."""

    family: str
    seed: int
    run_dir: str
    checkpoint: str
    checkpoint_epoch: int
    reported_weights: str
    budget_completed: bool
    images: int
    psnr: float
    ssim: float
    lpips: float
    input_psnr: float
    input_ssim: float
    input_lpips: float
    test_split: str
    #: The stage file the run was trained with (``stage2.yaml``,
    #: ``stage2_strong.yaml``, ...), so two recipes never blur into one row.
    recipe: str = ""
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "seed": self.seed,
            "run_dir": self.run_dir,
            "checkpoint": self.checkpoint,
            "checkpoint_epoch": self.checkpoint_epoch,
            "reported_weights": self.reported_weights,
            "budget_completed": self.budget_completed,
            "images": self.images,
            "psnr": self.psnr,
            "ssim": self.ssim,
            "lpips": self.lpips,
            "input_psnr": self.input_psnr,
            "input_ssim": self.input_ssim,
            "input_lpips": self.input_lpips,
            "test_split": self.test_split,
            "recipe": self.recipe,
            "notes": list(self.notes),
        }


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_run_config(run_dir: Path):
    """The configuration a run used, from its own ``config.yaml`` snapshot.

    The snapshot keeps the relative paths the stage file used (``data``, not
    ``/content/lowlight-restoration-detection/data``), so it stays portable
    when a run directory is copied to another machine or another session. They
    are resolved against the project this code runs from, never against
    ``outputs/runs/<run>/``, which is where the snapshot happens to sit.
    """
    path = Path(run_dir) / "config.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"{run_dir} holds no config.yaml; is it a run directory?")
    return load_config(path, project_root=PROJECT_ROOT)


def _recipe_name(run_dir: Path) -> str:
    """Which stage file the run was trained with, from its own ``results.json``.

    A run trained before this was recorded has no such field; it gets an empty
    string and the table shows ``-`` rather than a guessed recipe.
    """
    path = Path(run_dir) / "results.json"
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    value = summary.get("config_file")
    return str(value) if value else ""


def _load_state(checkpoint: dict, preference: str) -> tuple[dict, str]:
    """The weights to score: the EMA average when there is one, else the raw ones."""
    if preference == "ema" and checkpoint.get("ema"):
        return checkpoint["ema"]["module"], "ema"
    if preference == "raw":
        return checkpoint["model"], "raw"
    if checkpoint.get("ema"):
        return checkpoint["ema"]["module"], "ema"
    return checkpoint["model"], "raw"


def evaluate_checkpoint(
    run_dir: Path,
    *,
    which: str = "last",
    device: str | None = None,
    use_lpips: bool | None = None,
    trusted: bool = False,
) -> TestScore:
    """Score one checkpoint on the test split.

    Args:
        run_dir: A Stage 2 run directory (``results.json``, ``config.yaml``, ``*.pt``).
        which: ``last`` (the primary checkpoint, last epoch of the budget) or
            ``best`` (the best-by-validation one, a secondary result).
        device: Override the run's device, e.g. ``cpu``.
        use_lpips: Override the run's LPIPS setting; ``None`` follows it.
        trusted: Allow ``weights_only=False`` for a checkpoint written before the RNG
            state was stored in plain form. Off by default: a checkpoint is code.

    Returns:
        The score, with the dark frame's own numbers alongside for reference.

    Raises:
        FileNotFoundError: when the run directory or the checkpoint is missing.
        ValueError: when the checkpoint belongs to another family than the config.
    """
    run_dir = Path(run_dir)
    logger = get_logger("evaluate-stage2")
    if which not in CHECKPOINTS:
        raise ValueError(f"unknown checkpoint {which!r}; expected one of {sorted(CHECKPOINTS)}")
    checkpoint_path = run_dir / CHECKPOINTS[which]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"{checkpoint_path} does not exist")

    cfg = read_run_config(run_dir)
    restoration = cfg.stage2.restoration
    resolved = resolve_device(device or cfg.device, logger)
    checkpoint = load_payload(checkpoint_path, device=resolved, trusted=trusted)
    verify_digest(run_dir, checkpoint_path.name, checkpoint_path, logger)
    family = str(checkpoint.get("family"))
    if family not in restoration.families:
        raise ValueError(f"{checkpoint_path} holds a {family!r} run, which the config does not list")

    state, weights = _load_state(checkpoint, "ema" if restoration.optimizer.ema else "raw")
    model = build_restorer(
        family, channels=restoration.channels, attention=restoration.attention
    ).to(resolved)
    model.load_state_dict(state)
    model.eval()

    want_lpips = restoration.eval_lpips if use_lpips is None else use_lpips
    lpips_metric: LPIPSMetric | None = None
    notes: list[str] = []
    if want_lpips:
        try:
            lpips_metric = LPIPSMetric(restoration.lpips_net, resolved)
        except Exception as exc:  # noqa: BLE001 - package missing or weights not downloadable
            notes.append(
                f"LPIPS unavailable ({type(exc).__name__}: {exc}); this row records lpips as null. "
                "The pretrained backbone is downloaded once, so the first run needs internet."
            )

    loader = build_lol_loader(
        cfg,
        restoration.data.test_split,
        batch_size=restoration.eval_batch,
        image_size=restoration.data.eval_size or None,
        shuffle=False,
        augment=False,
        logger=logger,
        stems=None,
    )
    restored_scores = ScoreAccumulator()
    input_scores = ScoreAccumulator()
    with torch.no_grad():
        for batch in loader:
            low = batch["low"].to(resolved)
            high = batch["high"].to(resolved)
            restored = model(low).restored
            restored_scores.update(
                psnr(restored, high),
                ssim(restored, high),
                lpips_metric(restored, high) if lpips_metric is not None else None,
            )
            input_scores.update(
                psnr(low, high),
                ssim(low, high),
                lpips_metric(low, high) if lpips_metric is not None else None,
            )

    results_path = run_dir / "results.json"
    # A run that never wrote results.json was interrupted: the checkpoint is an
    # epoch of a run that did not finish, so its test number is not comparable with
    # a completed run's and has to say so. Defaulting to True scored such a run as
    # a finished one with no note at all.
    budget_completed = False
    if results_path.is_file():
        try:
            summary = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = None
        if isinstance(summary, dict):
            budget_completed = bool(summary.get("budget_completed", False))
    if not budget_completed:
        notes.append(
            "this run did not complete its epoch budget (no completed results.json); "
            "its numbers are not comparable with a finished run's"
        )

    restored_means = restored_scores.means()
    input_means = input_scores.means()
    return TestScore(
        family=family,
        seed=int(checkpoint.get("seed", 0)),
        run_dir=str(run_dir),
        checkpoint=which,
        checkpoint_epoch=int(checkpoint.get("epoch", 0)),
        reported_weights=weights,
        budget_completed=budget_completed,
        images=restored_scores.images,
        psnr=restored_means["psnr"],
        ssim=restored_means["ssim"],
        lpips=restored_means["lpips"],
        input_psnr=input_means["psnr"],
        input_ssim=input_means["ssim"],
        input_lpips=input_means["lpips"],
        test_split=restoration.data.test_split,
        recipe=_recipe_name(run_dir),
        notes=notes,
    )


def aggregate(scores: Sequence[TestScore]) -> dict[str, Any]:
    """Mean and spread per family across seeds, plus the per-run rows.

    The spread is the sample standard deviation over seeds (``ddof=1``), and it is
    ``None`` for a family with a single seed rather than a misleading zero: one run
    says nothing about how much the number moves between runs.
    """
    by_family: dict[str, list[TestScore]] = {}
    for score in scores:
        by_family.setdefault(score.family, []).append(score)

    families: dict[str, Any] = {}
    for family, rows in sorted(by_family.items()):
        summary: dict[str, Any] = {"runs": len(rows), "seeds": sorted(row.seed for row in rows)}
        for key in ("psnr", "ssim", "lpips", "input_psnr", "input_ssim", "input_lpips"):
            values = [float(getattr(row, key)) for row in rows]
            finite = [value for value in values if value == value]
            summary[key] = {
                "mean": (sum(finite) / len(finite)) if finite else None,
                "std": (_std(finite) if len(finite) > 1 else None),
                "values": values,
            }
        duplicated = len(set(summary["seeds"])) != len(summary["seeds"])
        if duplicated:
            summary["warning"] = (
                "this family was scored more than once on the same seed; the mean above "
                "double-counts that run"
            )
        families[family] = summary
    notes = [
        summary["warning"]
        for summary in families.values()
        if summary.get("warning")
    ]
    return {
        "test_split": scores[0].test_split if scores else None,
        "images": scores[0].images if scores else 0,
        "families": families,
        "runs": [score.as_dict() for score in scores],
        "notes": notes,
    }


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5
