"""Stage 2: training the three restoration families.

Stage 1 prepares the data and the reference numbers. This module trains the
networks the thesis actually compares, on one backbone, with one data pipeline
and one budget, so that the only difference between the three runs is the
training objective.

The design (proposal, section 5.3, and ``configs/stage2.yaml``):

* one U-Net backbone, three down and three up stages, 32-64-128 channels, a
  spatial attention block after each stage;
* the parameter count stays within 5 percent across the three families, which the
  trainer checks before it spends a second training;
* ``ae`` trains with L1 + SSIM, ``vae`` with the same reconstruction plus
  ``beta * KL`` at 1e-3, and ``gan`` with the same reconstruction plus adversarial
  (0.1) + perceptual (0.1), against a 70x70 PatchGAN that is not counted in the
  generator's budget. The GAN's objective is therefore the autoencoder's plus two
  terms, not a different reconstruction;
* the 485 LOL training pairs split once into 440 train / 45 validation
  (``configs/lol_split_440_45.json``), at 256 px random crops, with the 45 scored
  whole at their native 600x400. ``eval15`` is the test set: it is never opened
  here, and the number that comes from it is produced by
  ``scripts/evaluate_stage2.py`` after training.

What this module adds beyond the loop:

* **A fixed budget.** Every family and seed trains the configured number of
  epochs; the last epoch is the primary result and the best-by-validation epoch is
  a secondary one. Nothing stops a run on a plateau - only the divergence guard
  can end one, and it marks the run incomplete when it does.
* **Resumability.** Every epoch writes ``last.pt`` with the models, both
  optimisers, the scaler, the EMA, the history and the RNG states, and
  ``--resume`` continues from it. A Colab or Kaggle session can therefore be
  closed and continued instead of losing the run.
* **Its own health report.** The finished history goes through
  :func:`src.diagnostics.diagnose_training`, so the run summary says whether the
  validation metric stalled and whether the loss gap opened, rather than leaving
  it to whoever stares at the figure.
* **A baseline in the same units.** The dark frame's own PSNR / SSIM / LPIPS
  against the reference is measured in the same pass, so "restored 18.4 dB" can
  be read against "the dark frame was 7.8 dB" without a second run.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import platform
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from src.checkpoint import (
    decode_rng_state,
    encode_rng_state,
    load_payload,
    record_digest,
)
from src.constants import FAMILIES
from src.config import config_fingerprint, recipe_fingerprint, Config, RestorationConfig
from src.data.datamodule import PairedAugment, _list_images, build_lol_loader, set_loader_epoch
from src.data.lol_split import LolSplit, describe_split, resolve_split
from src.diagnostics import diagnose_training
from src.ema import ModelEMA
from src.image_metrics import (
    LPIPSMetric,
    LPIPSUnavailable,
    ScoreAccumulator,
    lpips_version,
    psnr,
    ssim,
)
from src.logging_utils import (
    copy_config_into_run,
    replace_file,
    write_json,
    write_json_atomic,
    write_text,
    write_text_atomic,
)
from src.losses import RestorationObjective, adversarial_loss
from src.models import build_discriminator, count_parameters, parameter_table
from src.models import build_restorer as _build_restorer
from src.plots import plot_restoration_samples, plot_restoration_training_history
from src.runtime import enable_determinism, resolve_device, seed_everything

__all__ = [
    "FAMILIES",
    "SEEDS",
    "ParameterBudgetError",
    "build_restorer",
    "check_parameter_budget",
    "learning_rate_at",
    "run_grid",
    "train_family",
]

#: Seeds required by the proposal (mean and standard deviation over three runs).
SEEDS: tuple[int, ...] = (0, 1, 2)



def save_atomically(saver, path: Path) -> Path:
    """Run ``saver(temporary)`` and rename the result onto ``path``.

    A checkpoint is written every epoch and something else may be reading the run directory at
    the same time - a notebook carrying it to a Drive, a monitor, a second look at the file. A
    plain ``torch.save`` onto the real name leaves a window in which the file is truncated, and a
    session that dies inside that window leaves a ``last.pt`` that no later resume can load. The
    write goes beside the target, with a name no other writer can pick, and only a finished file
    is renamed into place.

    Args:
        saver: Callable that writes the file at the path it is given.
        path: The name the finished file must end up under.

    Returns:
        The path, for chaining.

    Raises:
        Whatever ``saver`` raises, after the temporary file has been removed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        saver(temporary)
        replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path

class ParameterBudgetError(RuntimeError):
    """Raised when the three generators are not within the configured tolerance.

    A comparison that is secretly a capacity comparison is not the experiment the
    thesis claims to run, so this is a hard error before training starts rather
    than a warning in a log nobody reads.
    """


def build_restorer(
    family: str,
    *,
    channels: Sequence[int] = (32, 64, 128),
    attention: bool = True,
    dropout: float = 0.0,
):
    """Build one restoration network on the shared backbone.

    Args:
        family: One of :data:`FAMILIES`.
        channels: Encoder channel widths.
        attention: Put a spatial attention block after each stage.
        dropout: Spatial dropout on the shared bottleneck, 0 for off.

    Returns:
        A :class:`src.models.unet.UNetRestorer`.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
    return _build_restorer(family, channels=channels, attention=attention, dropout=dropout)


def check_parameter_budget(
    counts: dict[str, int],
    tolerance: float = 0.05,
) -> dict[str, Any]:
    """Check that the three generators are within ``tolerance`` of each other.

    Args:
        counts: Generator parameters per family.
        tolerance: Largest allowed spread, as a fraction of the smallest count.

    Returns:
        ``{"counts", "min", "max", "spread", "tolerance", "within_tolerance"}``
        where ``spread`` is ``(max - min) / min``.

    Raises:
        ParameterBudgetError: when the spread is larger than ``tolerance``.
    """
    if not counts:
        raise ValueError("no parameter counts to check")
    smallest = min(counts.values())
    largest = max(counts.values())
    if smallest <= 0:
        raise ValueError(f"a generator with {smallest} parameters is not a model")
    spread = (largest - smallest) / smallest
    summary = {
        "counts": dict(counts),
        "min": smallest,
        "max": largest,
        "spread": spread,
        "tolerance": float(tolerance),
        "within_tolerance": spread <= float(tolerance),
    }
    if not summary["within_tolerance"]:
        raise ParameterBudgetError(
            "the generators are not capacity-matched: "
            + ", ".join(f"{name}={count:,}" for name, count in sorted(counts.items()))
            + f" spread {spread:.2%} against a tolerance of {tolerance:.1%}"
        )
    return summary


def learning_rate_at(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    lr0: float,
    lrf: float,
) -> float:
    """The learning rate at one optimiser step: linear warmup, then cosine decay.

    Args:
        step: Zero-based step index.
        total_steps: Steps in the whole run.
        warmup_steps: Steps spent ramping from 0 to ``lr0``.
        lr0: Peak learning rate.
        lrf: Final rate as a fraction of ``lr0``.

    Returns:
        The rate for this step.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return lr0 * (step + 1) / warmup_steps
    span = max(total_steps - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / span, 0.0), 1.0)
    return lr0 * (lrf + (1.0 - lrf) * 0.5 * (1.0 + math.cos(math.pi * progress)))


@dataclass
class TrainingState:
    """Everything that survives a checkpoint."""

    epoch: int = 0
    global_step: int = 0
    best_metric: float = float("-inf")
    best_epoch: int = 0
    epochs_since_best: int = 0
    history: list[dict[str, float]] = field(default_factory=list)


def _device_name(device: torch.device) -> str:
    """The name the run summary records: the GPU model, or the CPU when there is none."""
    if device.type == "cuda":
        try:
            return torch.cuda.get_device_name(device)
        except Exception:  # pragma: no cover - a driver that will not answer
            return "cuda"
    return platform.processor() or platform.machine() or "cpu"


def _cpu_byte_state(state: Any) -> torch.Tensor:
    """An RNG state as the CPU byte tensor the generator setters require.

    ``load_payload`` maps every tensor in a checkpoint onto the run's device, so on a GPU
    run the state arrives on the GPU. Both setters keep their state on the CPU -
    ``torch.set_rng_state`` goes through ``at::detail::check_rng_state``, which accepts
    only a strided CPU byte tensor - so the state is moved back here instead of being
    handed over on whatever device the load happened to pick.

    Args:
        state: A state tensor as the checkpoint stored it.

    Returns:
        The same bytes, on the CPU, as ``torch.uint8``.
    """
    return torch.as_tensor(state).detach().to(device="cpu", dtype=torch.uint8)


def _autocast(device: torch.device, enabled: bool):
    """Autocast context, on CUDA only: the CPU path stays in float32."""
    if device.type == "cuda":
        return torch.amp.autocast("cuda", enabled=enabled)
    return torch.autocast("cpu", enabled=False)


def _grad_step(
    total: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    module: nn.Module,
    clip_norm: float | None,
) -> float:
    """One backward pass, gradient clip and optimiser step, with AMP.

    Returns:
        ``(norm, applied)``: the gradient norm *before* clipping, and whether the
        gradients were finite. A non-finite norm is exactly the condition on which
        ``GradScaler`` skips the step, so ``applied=False`` means the optimiser did
        not move on this batch and the norm is the magnitude of a gradient that was
        thrown away. Without that counter a run can look like it is training while
        most of its steps are discarded.
    """
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(total).backward()
    if clip_norm:
        scaler.unscale_(optimizer)
    # Reported even when clipping is off: a run that diverges needs the norm to
    # say whether it spiked first.
    norm = float(
        torch.nn.utils.get_total_norm(
            [p.grad for p in module.parameters() if p.grad is not None]
        )
    )
    applied = math.isfinite(norm)
    if clip_norm:
        nn.utils.clip_grad_norm_(module.parameters(), clip_norm)
    scaler.step(optimizer)
    scaler.update()
    return norm, applied


class _Trainer:
    """One family, one seed: the models, the loop and the files it writes."""

    def __init__(
        self,
        family: str,
        seed: int,
        cfg: Config,
        logger: logging.Logger,
        run_dir: Path,
        *,
        epochs: int | None = None,
        limit_batches: int | None = None,
        max_val_batches: int | None = None,
        trust_checkpoint: bool = False,
    ) -> None:
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
        self.family = family
        self.seed = int(seed)
        self.cfg = cfg
        self.logger = logger
        self.run_dir = Path(run_dir)
        #: Whether a checkpoint may be read with weights_only=False, which runs code from
        #: the file. Only a resume of this project's own older checkpoint should set it.
        self.trust_checkpoint = bool(trust_checkpoint)
        self.restoration: RestorationConfig = cfg.stage2.restoration
        #: Optimiser steps the scaler threw away because the gradients were not
        #: finite, and the steps attempted. Reported every epoch: a run whose steps
        #: are mostly skipped is not training, whatever its loss curve says.
        self.skipped_steps = 0
        self.steps_attempted = 0
        #: The same counter for the discriminator. It has its own optimiser and it
        #: can be the one whose steps are being thrown away, so a generator that is
        #: still moving while its critic is not cannot hide behind one counter.
        self.discriminator_skipped_steps = 0
        #: The paired augmentation this run trains with, built once so the log,
        #: the run summary and the loader all describe the same recipe.
        self.augment = PairedAugment.from_data_config(self.restoration.data)
        self.epochs = int(epochs if epochs is not None else self.restoration.epochs)
        self.limit_batches = limit_batches
        self.max_val_batches = max_val_batches
        if self.epochs < 1:
            raise ValueError(f"epochs must be at least 1, got {self.epochs}")

        self.device = resolve_device(cfg.device, logger)
        seed_everything(self.seed)
        #: Determinism is on by default. It has to be asked for before the model is
        #: built and before any CUDA work, and its answer is recorded with the numbers.
        self.determinism = bool(getattr(self.restoration, "determinism", True))
        self.determinism_state: dict[str, Any] = (
            enable_determinism(logger) if self.determinism else {"requested": "off"}
        )
        if self.determinism:
            logger.info("determinism: %s", self.determinism_state)
        self.amp = bool(self.restoration.amp) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)

        self.parameter_budget = check_parameter_budget(
            parameter_table(
                self.restoration.families,
                channels=self.restoration.channels,
                attention=self.restoration.attention,
            ),
            self.restoration.param_tolerance,
        )
        self.model = build_restorer(
            family,
            channels=self.restoration.channels,
            attention=self.restoration.attention,
            dropout=self.restoration.dropout,
        ).to(self.device)
        self.generator_parameters = count_parameters(self.model)

        self.discriminator: nn.Module | None = None
        self.discriminator_parameters = 0
        if family == "gan":
            self.discriminator = build_discriminator(
                channels=self.restoration.discriminator.channels,
                layers=self.restoration.discriminator.layers,
            ).to(self.device)
            self.discriminator_parameters = count_parameters(self.discriminator)
            if self.discriminator.receptive_field != self.restoration.discriminator.patch:
                raise ValueError(
                    f"the discriminator's receptive field is {self.discriminator.receptive_field}px, "
                    f"not the configured {self.restoration.discriminator.patch}px"
                )

        self.objective = RestorationObjective(
            family,
            l1=self.restoration.loss.l1,
            ssim=self.restoration.loss.ssim,
            beta_kl=self.restoration.loss.beta_kl,
            perceptual=self.restoration.loss.perceptual,
            adversarial=self.restoration.loss.adversarial,
            perceptual_pretrained=self.restoration.loss.perceptual_pretrained,
            perceptual_layers=self.restoration.loss.perceptual_layers,
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.restoration.optimizer.lr0,
            weight_decay=self.restoration.optimizer.weight_decay,
        )
        self.discriminator_optimizer = (
            torch.optim.AdamW(
                self.discriminator.parameters(),
                lr=self.restoration.optimizer.lr0,
                weight_decay=self.restoration.optimizer.weight_decay,
            )
            if self.discriminator is not None
            else None
        )
        self.ema = (
            ModelEMA(self.model, decay=self.restoration.optimizer.ema_decay)
            if self.restoration.optimizer.ema
            else None
        )

        # The 440/45 split. The directory holds all 485 pairs; each loader is
        # handed only the half it is allowed to see.
        self.split, self.split_source = self._resolve_split()
        self._assert_test_set_disjoint()

        self.train_loader = build_lol_loader(
            cfg,
            self.restoration.data.train_split,
            batch_size=self.restoration.batch,
            image_size=None,
            crop_size=self.restoration.data.patch_size,
            shuffle=True,
            augment=True,
            logger=logger,
            seed=self.seed,
            stems=self.split.train,
            augment_params=self.augment,
        )
        self.val_loader = build_lol_loader(
            cfg,
            self.restoration.data.val_split,
            batch_size=self.restoration.eval_batch,
            image_size=self.restoration.data.eval_size or None,
            shuffle=False,
            augment=False,
            logger=logger,
            seed=self.seed,
            stems=self.split.val,
        )
        self.steps_per_epoch = len(self.train_loader)
        if limit_batches is not None:
            self.steps_per_epoch = min(self.steps_per_epoch, int(limit_batches))
        if self.steps_per_epoch < 1:
            raise ValueError("the training loader produced no batches")

        self.lpips = self._build_lpips()
        self.state = TrainingState()
        self.started = time.time()

    # -- setup ---------------------------------------------------------------

    def _resolve_split(self) -> tuple[LolSplit, str]:
        """The 440/45 split of the training pairs: the committed file, or a generated one.

        A configured file that is missing, or that lists different pairs than the disk,
        raises inside :func:`resolve_split` instead of being rewritten here. Only an
        empty ``split_file`` generates a split, and a generated one says so in the run
        summary so a reader can tell it from the recorded 440/45.
        """
        data = self.restoration.data
        # The stems live in the dark-frame folder; the bright one mirrors them.
        directory = self.cfg.paths.lol_root / data.train_split / "low"
        stems = [path.stem for path in _list_images(directory)]
        split_file = (self.cfg.project_root / data.split_file) if data.split_file else None
        split, source = resolve_split(
            stems, split_file=split_file, seed=data.split_seed, val_count=data.val_count
        )
        if source == "generated":
            self.logger.warning(
                "no split file is configured, so the %d pairs in %s were split "
                "deterministically (seed %d) and the halves are recorded only in this "
                "run's summary. Run scripts/make_lol_split.py to record them in a file.",
                len(stems),
                directory,
                split.seed,
            )
        self.logger.info(
            "split: %d train / %d validation of %d pairs (source: %s, fingerprint %s)",
            len(split.train),
            len(split.val),
            len(stems),
            source,
            split.fingerprint()[:12],
        )
        return split, source

    def _assert_test_set_disjoint(self) -> None:
        """Refuse to train if a test frame is also a training or validation frame.

        The test set is never loaded here; this only lists the directory and
        compares names, so a dataset whose ``eval15`` shares a filename with a
        training pair cannot quietly turn the test set into training data.
        """
        test_split = self.restoration.data.test_split
        if not test_split:
            return
        directory = self.cfg.paths.lol_root / test_split / "low"
        if not directory.is_dir():
            # A warning here left the one check that keeps the test set out of
            # training silently skipped. The data cell fetches eval15 with the rest
            # of LOL, so a missing one is a broken data tree, not a normal state.
            raise ValueError(
                f"test split {test_split} is not on disk ({directory}), so this run cannot "
                "prove it never trained on test frames. Fetch the data again, or set "
                "stage2.restoration.data.test_split to empty if this project has no test set."
            )
        test_stems = {path.stem for path in _list_images(directory)}
        overlap = test_stems & (set(self.split.train) | set(self.split.val))
        if overlap:
            raise ValueError(
                f"{len(overlap)} file name(s) appear in both {test_split} and the training pairs, "
                f"for example {sorted(overlap)[:5]}. Training would see test frames."
            )
        self.logger.info(
            "test split %s: %d pairs, none of them in the train/validation split",
            test_split,
            len(test_stems),
        )

    def _build_lpips(self) -> LPIPSMetric | None:
        """LPIPS if it is configured and installed; a logged ``None`` if not."""
        if not self.restoration.eval_lpips:
            return None
        try:
            return LPIPSMetric(self.restoration.lpips_net, self.device)
        except LPIPSUnavailable as exc:
            self.logger.warning("%s", exc)
            return None
        except Exception as exc:  # noqa: BLE001 - a download failure must not end a run
            # The pretrained backbone is fetched on first use. Without it there is no
            # LPIPS, but there is still a run: PSNR and SSIM are computed from the
            # data alone. Saying so loudly beats stopping at the first epoch of a
            # hundred, and it beats quietly reporting a number that is not LPIPS.
            self.logger.warning(
                "LPIPS could not be set up (%s: %s). This run records lpips as null and still "
                "computes PSNR and SSIM. The pretrained backbone is downloaded once, on the first "
                "run, so that run needs internet.",
                type(exc).__name__,
                exc,
            )
            return None

    def describe(self) -> dict[str, Any]:
        """What this run is, for the log and the run summary."""
        return {
            "family": self.family,
            "seed": self.seed,
            # The recipe these numbers belong to, without any path or device in it,
            # so a run can be matched to the recipe that produced it on any machine.
            "recipe_fingerprint": recipe_fingerprint(self.cfg),
            "device": str(self.device),
            "amp": self.amp,
            "epochs": self.epochs,
            "batch": self.restoration.batch,
            "patch_size": self.restoration.data.patch_size,
            "eval_size": self.restoration.data.eval_size or "native",
            "channels": list(self.restoration.channels),
            "attention": self.restoration.attention,
            "dropout": self.restoration.dropout,
            "determinism": {
                **self.determinism_state,
                "seeds": {
                    "run": self.seed,
                    "python": self.seed,
                    "numpy": self.seed,
                    "torch": self.seed,
                    "dataloader": self.seed,
                    "workers": int(self.cfg.num_workers),
                },
                "config_sha256": config_fingerprint(self.cfg),
                "recipe_fingerprint": recipe_fingerprint(self.cfg),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "device_name": _device_name(self.device),
            },
            "amp_scale_final": float(self.scaler.get_scale()),
            "skipped_steps": self.skipped_steps,
            "discriminator_skipped_steps": self.discriminator_skipped_steps,
            "steps_attempted": self.steps_attempted,
            "augmentation": self.augment.describe(),
            "generator_parameters": self.generator_parameters,
            "discriminator_parameters": self.discriminator_parameters,
            "parameter_budget": self.parameter_budget,
            "objective": dict(self.objective.describe()),
            "optimizer": {
                "name": self.restoration.optimizer.name,
                "lr0": self.restoration.optimizer.lr0,
                "lrf": self.restoration.optimizer.lrf,
                "weight_decay": self.restoration.optimizer.weight_decay,
                "warmup_epochs": self.restoration.optimizer.warmup_epochs,
                "schedule": self.restoration.optimizer.schedule,
                "ema": self.restoration.optimizer.ema,
                "ema_decay": self.restoration.optimizer.ema_decay,
                "grad_clip_norm": self.restoration.optimizer.grad_clip_norm,
            },
            "lpips": self.restoration.lpips_net if self.lpips is not None else None,
            # The backbone is not the whole definition: the number comes from the
            # lpips package's own linear weights, so the version that produced it is
            # recorded beside it. None when LPIPS was off, where there is no metric.
            "lpips_version": lpips_version() if self.lpips is not None else None,
            "reported_weights": "ema" if self.ema is not None else "raw",
            "split": describe_split(self.split, self.split_source),
            "test_split": self.restoration.data.test_split,
            "train_frames": len(self.train_loader.dataset),
            "val_frames": len(self.val_loader.dataset),
            "steps_per_epoch": self.steps_per_epoch,
        }

    # -- one epoch -----------------------------------------------------------

    def _train_epoch(self) -> dict[str, float]:
        """Train one epoch and return the mean of every loss term."""
        self.model.train()
        if self.discriminator is not None:
            self.discriminator.train()
        # The augmentation and the shuffle order are both keyed on the seed and the
        # epoch, so the epoch has to reach the loader before it is iterated. Every
        # family and seed is handed the same value at the same epoch, which is what
        # keeps the three runs seeing the same crops of the same frames in the same
        # order - and a run resumed at epoch 60 seeing the order the uninterrupted
        # run saw at epoch 60 rather than the one epoch 1 saw.
        set_loader_epoch(self.train_loader, self.state.epoch)
        totals: dict[str, float] = {}
        batches = 0
        limit = self.limit_batches if self.limit_batches is not None else len(self.train_loader)
        skipped_here = 0
        skipped_discriminator_here = 0
        for batch in self.train_loader:
            if batches >= limit:
                break
            rate = learning_rate_at(
                self.state.global_step,
                total_steps=self.epochs * self.steps_per_epoch,
                warmup_steps=int(round(self.restoration.optimizer.warmup_epochs * self.steps_per_epoch)),
                lr0=self.restoration.optimizer.lr0,
                lrf=self.restoration.optimizer.lrf,
            )
            for group in self.optimizer.param_groups:
                group["lr"] = rate
            if self.discriminator_optimizer is not None:
                for group in self.discriminator_optimizer.param_groups:
                    group["lr"] = rate

            terms = self._step(batch)
            applied = bool(terms.pop("_applied", True))
            applied_discriminator = bool(terms.pop("_applied_discriminator", True))
            self.steps_attempted += 1
            if not applied:
                self.skipped_steps += 1
                skipped_here += 1
            if not applied_discriminator:
                self.discriminator_skipped_steps += 1
                skipped_discriminator_here += 1
            for name, value in terms.items():
                totals[name] = totals.get(name, 0.0) + float(value)
            batches += 1
            self.state.global_step += 1
            if self.ema is not None:
                self.ema.update(self.model)

        if batches == 0:
            raise RuntimeError("no training batches were consumed")
        averages = {name: value / batches for name, value in totals.items()}
        averages["lr"] = self.optimizer.param_groups[0]["lr"]
        averages["batches"] = float(batches)
        averages["skipped"] = float(skipped_here)
        if self.discriminator is not None:
            averages["discriminator_skipped"] = float(skipped_discriminator_here)
        averages["amp_scale"] = float(self.scaler.get_scale())
        return averages

    def _step(self, batch: dict[str, Any]) -> dict[str, float]:
        """One optimisation step, for either a reconstruction family or the GAN."""
        low = batch["low"].to(self.device, non_blocking=True)
        high = batch["high"].to(self.device, non_blocking=True)
        clip = self.restoration.optimizer.grad_clip_norm or None

        if self.discriminator is None:
            with _autocast(self.device, self.amp):
                output = self.model(low)
                breakdown = self.objective(output, high)
            norm, applied = _grad_step(breakdown.total, self.optimizer, self.scaler, self.model, clip)
            return {**breakdown.terms, "grad_norm": norm, "_applied": applied}

        # GAN: the discriminator first, on a detached fake, then the generator
        # through the discriminator. The generator is in eval mode while it
        # produces the fake, so this step cannot move its batch-norm statistics.
        self.model.eval()
        with torch.no_grad(), _autocast(self.device, self.amp):
            fake = self.model(low).restored
        self.model.train()
        with _autocast(self.device, self.amp):
            real_score = self.discriminator(low, high)
            fake_score = self.discriminator(low, fake.detach())
            discriminator_loss = 0.5 * (
                adversarial_loss(real_score, real=True) + adversarial_loss(fake_score, real=False)
            )
        discriminator_norm, discriminator_applied = _grad_step(
            discriminator_loss, self.discriminator_optimizer, self.scaler, self.discriminator, clip
        )
        with _autocast(self.device, self.amp):
            output = self.model(low)
            generator_score = self.discriminator(low, output.restored)
            breakdown = self.objective(output, high, fake_score=generator_score)
        norm, applied = _grad_step(breakdown.total, self.optimizer, self.scaler, self.model, clip)

        terms = dict(breakdown.terms)
        terms["discriminator"] = float(discriminator_loss.detach())
        terms["discriminator_grad_norm"] = discriminator_norm
        terms["grad_norm"] = norm
        terms["_applied"] = applied
        terms["_applied_discriminator"] = discriminator_applied
        return terms

    # -- evaluation ----------------------------------------------------------

    @torch.no_grad()
    def evaluate(self, model: nn.Module, *, collect: int = 0) -> dict[str, Any]:
        """PSNR / SSIM / LPIPS on the validation split, plus the dark-frame baseline.

        The same pass scores the objective: the loss the epoch optimised, on frames
        the epoch did not train on. That is the number :mod:`src.diagnostics` compares
        with the training loss to decide whether the gap is opening, so a run that
        records no validation loss cannot be checked for overfitting at all.
        """
        model.eval()
        restored_scores = ScoreAccumulator()
        input_scores = ScoreAccumulator()
        samples: list[dict[str, Any]] = []
        losses: list[float] = []
        # The GAN's objective needs the critic's score of the restored frame. The critic
        # scores the validation split in eval mode: a batch-norm statistic that moved on
        # the validation frames would change the model the next training step starts
        # from. It goes back to the mode it arrived in when this pass ends.
        critic_was_training = self.discriminator is not None and self.discriminator.training
        if self.discriminator is not None:
            self.discriminator.eval()
        batches = 0
        try:
            for batch in self.val_loader:
                if self.max_val_batches is not None and batches >= self.max_val_batches:
                    break
                low = batch["low"].to(self.device, non_blocking=True)
                high = batch["high"].to(self.device, non_blocking=True)
                output = model(low)
                restored = output.restored
                critic_score = (
                    self.discriminator(low, restored) if self.discriminator is not None else None
                )
                losses.append(
                    float(self.objective(output, high, fake_score=critic_score).total.detach())
                )

                restored_scores.update(
                    psnr(restored, high),
                    ssim(restored, high),
                    self.lpips(restored, high) if self.lpips is not None else None,
                )
                input_scores.update(
                    psnr(low, high),
                    ssim(low, high),
                    self.lpips(low, high) if self.lpips is not None else None,
                )
                if collect and len(samples) < collect:
                    for index in range(low.shape[0]):
                        if len(samples) >= collect:
                            break
                        samples.append(
                            {
                                "low": low[index].detach().cpu(),
                                "restored": restored[index].detach().cpu(),
                                "high": high[index].detach().cpu(),
                                "label": batch["name"][index],
                            }
                        )
                batches += 1
        finally:
            if critic_was_training:
                self.discriminator.train()

        return {
            "images": restored_scores.images,
            "restored": restored_scores.means(),
            "input": input_scores.means(),
            "loss": sum(losses) / len(losses) if losses else float("nan"),
            "samples": samples,
            "capped_to_batches": self.max_val_batches,
            "val_batches_available": len(self.val_loader),
        }

    # -- checkpoints ---------------------------------------------------------

    def save_checkpoint(self, path: Path, *, metrics: dict[str, Any] | None = None) -> Path:
        """Write everything a resumed run needs, in one file."""
        payload: dict[str, Any] = {
            "format": 1,
            "family": self.family,
            "seed": self.seed,
            "epoch": self.state.epoch,
            "global_step": self.state.global_step,
            "best_metric": self.state.best_metric,
            "best_epoch": self.state.best_epoch,
            "epochs_since_best": self.state.epochs_since_best,
            "history": self.state.history,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "discriminator": self.discriminator.state_dict() if self.discriminator is not None else None,
            "discriminator_optimizer": (
                self.discriminator_optimizer.state_dict()
                if self.discriminator_optimizer is not None
                else None
            ),
            # Which recipe these weights belong to. A checkpoint from another
            # recipe, or another seed, is not a resume of this run: the optimiser
            # state, the schedule and the augmentation would all disagree with it.
            "recipe_fingerprint": recipe_fingerprint(self.cfg),
            # Which 440/45 split these weights were trained on. The recipe records the
            # split file's path and its seed, not the pairs it lists: regenerating the
            # file, or adding a pair to our485, leaves both unchanged and changes which
            # frames the run saw and which frames chose its best epoch.
            "split_fingerprint": self.split.fingerprint(),
            "restoration_config": _plain(self.restoration),
            "metrics": metrics or {},
            # Plain data, not the NumPy tuple: the checkpoint is read back with
            # weights_only=True, which refuses an ndarray (src/checkpoint.py).
            "rng": encode_rng_state(
                {
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                }
            ),
        }
        # Written beside the target and renamed, so a reader of the run directory never sees a
        # half-written checkpoint and a crash mid-save cannot leave one behind under the real name.
        written = save_atomically(lambda target: torch.save(payload, target), path)
        # Its digest, in the run directory, so a copy that is replaced or truncated later is
        # refused before it is loaded (src/checkpoint.py).
        record_digest(self.run_dir, written.name, written)
        return written

    def load_checkpoint(self, path: Path, *, trusted: bool = False) -> None:
        """Resume the loop, the optimisers and the RNG from a checkpoint.

        Args:
            path: The checkpoint to continue from.
            trusted: Allow ``weights_only=False`` for a checkpoint written before the RNG
                state was stored in plain form. Off by default: a checkpoint is code.

        Raises:
            CheckpointError: when the file is not plain data and ``trusted`` is false.
        """
        payload = load_payload(Path(path), device=self.device, trusted=trusted)
        if payload.get("family") != self.family:
            raise ValueError(
                f"{path} holds a {payload.get('family')!r} run, not {self.family!r}"
            )
        recorded_seed = payload.get("seed")
        if recorded_seed is not None and int(recorded_seed) != self.seed:
            raise ValueError(
                f"{path} is seed {int(recorded_seed)}, not seed {self.seed}: resuming it would "
                "report a run of a seed it was not trained with"
            )
        recorded_split = payload.get("split_fingerprint")
        if recorded_split is not None and str(recorded_split) != self.split.fingerprint():
            raise ValueError(
                f"{path} was trained on the split {str(recorded_split)[:12]}, and the pairs "
                f"on disk now split into {self.split.fingerprint()[:12]}. The recipe names "
                "the split file, not the pairs inside it, so a regenerated file or an added "
                "pair reaches a resume as the same recipe: continuing would train and "
                "select on frames this checkpoint never saw. Restore the split it used, or "
                "train this split fresh instead of resuming"
            )
        recorded_recipe = payload.get("recipe_fingerprint")
        if recorded_recipe != recipe_fingerprint(self.cfg):
            raise ValueError(
                f"{path} was trained with a different recipe (checkpoint "
                f"{str(recorded_recipe)[:12] or 'unknown'}, this run "
                f"{recipe_fingerprint(self.cfg)[:12]}); the optimiser state, the schedule and "
                "the augmentation would not match. Train it fresh instead of resuming it"
            )
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scaler.load_state_dict(payload.get("scaler") or {})
        if self.ema is not None and payload.get("ema"):
            self.ema.load_state_dict(payload["ema"])
        if self.discriminator is not None and payload.get("discriminator"):
            self.discriminator.load_state_dict(payload["discriminator"])
        if self.discriminator_optimizer is not None and payload.get("discriminator_optimizer"):
            self.discriminator_optimizer.load_state_dict(payload["discriminator_optimizer"])
        self.state = TrainingState(
            epoch=int(payload.get("epoch", 0)),
            global_step=int(payload.get("global_step", 0)),
            best_metric=float(payload.get("best_metric", float("-inf"))),
            best_epoch=int(payload.get("best_epoch", 0)),
            epochs_since_best=int(payload.get("epochs_since_best", 0)),
            history=list(payload.get("history", [])),
        )
        rng = decode_rng_state(payload.get("rng") or {})
        if rng.get("torch") is not None:
            torch.set_rng_state(_cpu_byte_state(rng["torch"]))
        if rng.get("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([_cpu_byte_state(state) for state in rng["cuda"]])
        if rng.get("numpy") is not None:
            np.random.set_state(rng["numpy"])
        if rng.get("python") is not None:
            random.setstate(rng["python"])
        self.logger.info(
            "resumed %s from %s at epoch %d (step %d, best PSNR %.4f)",
            self.family,
            path,
            self.state.epoch,
            self.state.global_step,
            self.state.best_metric,
        )

    # -- the loop ------------------------------------------------------------

    def run(self, *, resume: Path | None = None) -> dict[str, Any]:
        """Train the full budget, validating and checkpointing every epoch.

        The run does not stop on a plateau. Every family and seed gets the same
        number of epochs, because a comparison where one stopped at epoch 62 and
        another at 91 is not a comparison of objectives. The only thing that can
        end a run early is the divergence guard, and when it fires the run is
        marked incomplete.
        """
        # A run directory always carries the configuration it used, so it can be
        # rebuilt later (scripts/evaluate_stage2.py does exactly that) without
        # depending on the stage files having stayed still.
        self.run_dir.mkdir(parents=True, exist_ok=True)
        copy_config_into_run(self.cfg, self.run_dir)
        if resume is not None:
            self.load_checkpoint(resume, trusted=self.trust_checkpoint)
            # The best-by-validation weights are a separate file. A run directory that resumed
            # from another directory's last.pt has no best.pt of its own, and if the remaining
            # epochs never beat the loaded best, the loop never writes one - while results.json
            # and summary.md name it. Bring the sibling across first.
            if not (self.run_dir / "best.pt").is_file():
                sibling = Path(resume).with_name("best.pt")
                if sibling.is_file():
                    save_atomically(
                        lambda target: shutil.copyfile(sibling, target), self.run_dir / "best.pt"
                    )
                    # A copied checkpoint is still a checkpoint in this run directory, so it
                    # gets a digest like the ones this run writes itself.
                    record_digest(self.run_dir, "best.pt", self.run_dir / "best.pt")
            if self.state.epoch >= self.epochs:
                # The checkpoint is already at the end of the budget, so this
                # loop has nothing left to train. Copy its weights in anyway: a
                # resumed run directory that holds results but no checkpoint
                # looks broken to the test step, which then has to skip it.
                self.logger.info(
                    "resumed checkpoint is already at the end of the budget (epoch %d of %d); "
                    "nothing left to train, so this run keeps its weights and reports the same "
                    "numbers",
                    self.state.epoch,
                    self.epochs,
                )
                save_atomically(
                    lambda target: shutil.copyfile(resume, target), self.run_dir / "last.pt"
                )
                best = Path(resume).with_name("best.pt")
                if best.is_file():
                    save_atomically(
                        lambda target: shutil.copyfile(best, target), self.run_dir / "best.pt"
                    )

        self.logger.info("=" * 78)
        for key, value in self.describe().items():
            self.logger.info("  %-22s : %s", key, value)
        self.logger.info("=" * 78)

        figures_dir = self.run_dir / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        guard_reason: str | None = None

        while self.state.epoch < self.epochs:
            self.state.epoch += 1
            epoch_started = time.time()
            train_metrics = self._train_epoch()

            # The averaged weights are what a run reports, so they are what the
            # validation pass scores; the raw weights are scored too, because a
            # gap between the two says the average is doing something.
            report_model = self.ema.module if self.ema is not None else self.model
            validation = self.evaluate(
                report_model, collect=self.restoration.preview_images if self.state.epoch == self.epochs else 0
            )
            raw = self.evaluate(self.model) if self.ema is not None else None

            row: dict[str, float] = {"epoch": float(self.state.epoch)}
            for name, value in train_metrics.items():
                # The optimiser state is not a loss term, so it keeps its own name.
                row[name if name in {"lr", "batches"} else f"train_{name}"] = float(value)
            row.update({
                "val_psnr": validation["restored"]["psnr"],
                "val_ssim": validation["restored"]["ssim"],
                "val_lpips": validation["restored"]["lpips"],
                "val_psnr_input": validation["input"]["psnr"],
                "val_ssim_input": validation["input"]["ssim"],
                "val_lpips_input": validation["input"]["lpips"],
                "val_loss": validation["loss"],
                "seconds": time.time() - epoch_started,
            })
            if raw is not None:
                row["val_psnr_raw"] = raw["restored"]["psnr"]
                row["val_ssim_raw"] = raw["restored"]["ssim"]
                row["val_lpips_raw"] = raw["restored"]["lpips"]
            self.state.history.append(row)

            # The best-by-validation checkpoint is recorded as a secondary result.
            # It never decides how long the run is.
            metric = row[f"val_{self.restoration.selection_metric}"]
            improved = metric > self.state.best_metric + 1e-9
            if improved:
                self.state.best_metric = metric
                self.state.best_epoch = self.state.epoch
                self.state.epochs_since_best = 0
            else:
                self.state.epochs_since_best += 1

            self.logger.info("%s", format_epoch_line(row, self.epochs, improved))

            self.save_checkpoint(self.run_dir / "last.pt", metrics=row)
            if improved:
                self.save_checkpoint(self.run_dir / "best.pt", metrics=row)
            self._write_history()

            guard_reason = self._guard_reason()
            if guard_reason:
                self.logger.error(
                    "divergence guard fired at epoch %d: %s. The run is incomplete and its "
                    "numbers are not comparable with a completed one.",
                    self.state.epoch,
                    guard_reason,
                )
                break

        return self._finish(guard_reason=guard_reason)

    def _guard_reason(self) -> str | None:
        """Why this run has gone wrong, or ``None`` when it is still a result.

        The three cases are the ones where continuing produces a number that looks
        like a result and is not: a non-finite loss, a loss that explodes, and a
        validation metric that collapses and stays collapsed. A plateau is not in
        the list, because a plateau is what a fixed budget expects.
        """
        guard = self.restoration.guard
        if not guard.enabled or not self.state.history:
            return None
        history = self.state.history

        def series(key: str) -> list[float]:
            return [float(row.get(key, float("nan"))) for row in history]

        train_losses = series("train_loss")
        val_metric = series(f"val_{self.restoration.selection_metric}")

        tail = train_losses[-int(guard.nonfinite_patience) :]
        if all(not math.isfinite(value) for value in tail):
            return f"the training loss has been non-finite for {len(tail)} epoch(s)"

        finite_losses = [value for value in train_losses if math.isfinite(value)]
        if finite_losses and math.isfinite(train_losses[-1]):
            best = min(finite_losses)
            if best > 0 and train_losses[-1] > float(guard.explosion_factor) * best:
                return (
                    f"the training loss ({train_losses[-1]:.3f}) is more than "
                    f"{guard.explosion_factor:g}x its best value ({best:.3f})"
                )

        finite_metric = [value for value in val_metric if math.isfinite(value)]
        if finite_metric:
            best_metric = max(finite_metric)
            window = val_metric[-int(guard.collapse_patience) :]
            if len(window) >= int(guard.collapse_patience) and all(
                math.isfinite(value) and value < best_metric - float(guard.collapse_drop_db)
                for value in window
            ):
                return (
                    f"validation {self.restoration.selection_metric} has stayed more than "
                    f"{guard.collapse_drop_db:g} below its best ({best_metric:.3f}) for "
                    f"{len(window)} epochs"
                )
        return None

    # -- outputs -------------------------------------------------------------

    def _write_history(self) -> Path:
        """Write the history as JSON and as a CSV that opens in Excel.

        Both are rewritten every epoch, so both go through a temporary and a rename: anything
        reading the run directory while training is in progress - a notebook carrying it to a
        Drive, a monitor - then sees the previous epoch's file or this one, never a truncated one.
        """
        history = self.state.history
        write_json_atomic(self.run_dir / "history.json", history)
        keys = _history_keys(history)
        lines = [",".join(keys)]
        for row in history:
            lines.append(",".join(_format_csv(row.get(key)) for key in keys))
        return write_text_atomic(self.run_dir / "history.csv", "\n".join(lines) + "\n")

    def _finish(self, *, guard_reason: str | None = None) -> dict[str, Any]:
        """Write the figures, the results and the summary, and return the result.

        Two results, on purpose:

        * **primary** - the last epoch of the configured budget. This is the number
          that goes in the thesis table, because every family trained for the same
          number of epochs.
        * **best by validation** - the epoch with the highest validation metric,
          recorded as a secondary result so the two can be compared. It is what
          ``best.pt`` holds.
        """
        history = self.state.history
        if not history:
            raise RuntimeError(
                f"{self.family} seed {self.seed} has no epochs in its history: nothing was trained, "
                "so there is no result to report"
            )
        columns = {key: [row.get(key, float("nan")) for row in history] for key in _history_keys(history)}
        figures: list[str] = []
        training_figure = plot_restoration_training_history(
            columns, self.run_dir / "figures" / f"fig_training_{self.family}_s{self.seed}.png"
        )
        if training_figure is not None:
            figures.append(str(training_figure))

        samples = self.evaluate(
            self.ema.module if self.ema is not None else self.model,
            collect=self.restoration.preview_images,
        )["samples"]
        sample_figure = plot_restoration_samples(
            samples,
            self.run_dir / "figures" / f"fig_samples_{self.family}_s{self.seed}.png",
            title=f"{self.family}, seed {self.seed}: low-light, restored, reference",
        )
        if sample_figure is not None:
            figures.append(str(sample_figure))

        metric = self.restoration.selection_metric
        diagnosis = diagnose_training(columns, _diagnostics_patience(self.restoration))
        # Named only if it is there. A resumed run can finish without one (see run()).
        best_checkpoint = self.run_dir / "best.pt"
        best_file = str(best_checkpoint) if best_checkpoint.is_file() else None
        primary_row = history[-1]
        best_row = max(history, key=lambda row: row.get(f"val_{metric}", float("-inf")))
        kl_values = [
            row["train_kl"] for row in history if math.isfinite(row.get("train_kl", float("nan")))
        ]
        # What the KL is worth against the loss it competes with, and whether the
        # posterior has collapsed onto the clamp. Both travel with the results, so
        # "is this family actually a VAE" is a number in the run directory rather
        # than a question about the code.
        kl_shares = [
            row["train_kl_share"]
            for row in history
            if math.isfinite(row.get("train_kl_share", float("nan")))
        ]
        kl_saturated = [
            row["train_kl_saturated"]
            for row in history
            if math.isfinite(row.get("train_kl_saturated", float("nan")))
        ]
        result: dict[str, Any] = {
            **self.describe(),
            # Which stage file this run was configured with. Two recipes can live
            # side by side in outputs/runs, and the test table has to say which
            # one a row came from.
            "config_file": self.cfg.source_path.name,
            "epochs_run": len(history),
            "budget_epochs": self.epochs,
            "budget_completed": len(history) >= self.epochs and guard_reason is None,
            "guard": {"fired": guard_reason is not None, "reason": guard_reason},
            "primary": {
                "epoch": int(primary_row["epoch"]),
                "checkpoint": str(self.run_dir / "last.pt"),
                "psnr": primary_row.get("val_psnr"),
                "ssim": primary_row.get("val_ssim"),
                "lpips": primary_row.get("val_lpips"),
            },
            "best_by_validation": {
                "epoch": int(best_row["epoch"]),
                "checkpoint": best_file,
                "psnr": best_row.get("val_psnr"),
                "ssim": best_row.get("val_ssim"),
                "lpips": best_row.get("val_lpips"),
            },
            "input_baseline": {
                "psnr": primary_row.get("val_psnr_input"),
                "ssim": primary_row.get("val_ssim_input"),
                "lpips": primary_row.get("val_lpips_input"),
            },
            "kl": {
                "beta": self.restoration.loss.beta_kl if self.family == "vae" else None,
                "final": kl_values[-1] if kl_values else None,
                "mean": (sum(kl_values) / len(kl_values)) if kl_values else None,
                "epochs_recorded": len(kl_values),
                "share_final": kl_shares[-1] if kl_shares else None,
                "share_max": max(kl_shares) if kl_shares else None,
                "saturated_final": kl_saturated[-1] if kl_saturated else None,
                "saturated_max": max(kl_saturated) if kl_saturated else None,
            },
            "diagnosis": diagnosis.as_summary(),
            "diagnosis_text": diagnosis.warning_text(),
            "history": str(self.run_dir / "history.json"),
            "checkpoints": {
                "last": str(self.run_dir / "last.pt"),
                "best": best_file,
            },
            "figures": figures,
            "seconds": round(time.time() - self.started, 1),
        }
        write_json(self.run_dir / "results.json", result)
        write_text(self.run_dir / "summary.md", self._summary_markdown(result))
        return result

    def _summary_markdown(self, result: dict[str, Any]) -> str:
        """A short markdown summary, ready to paste into notes."""
        primary = result["primary"]
        best = result["best_by_validation"]
        baseline = result["input_baseline"]
        weights = (
            "the EMA average of the generator weights (decay "
            f"{self.restoration.optimizer.ema_decay})"
            if result["reported_weights"] == "ema"
            else "the raw generator weights (no averaging)"
        )
        lines = [
            f"# Stage 2 - {self.family}, seed {self.seed}",
            "",
            f"* device: `{result['device']}`, mixed precision: {result['amp']}",
            f"* epochs run: {result['epochs_run']} of {result['budget_epochs']}"
            + ("  **incomplete: the divergence guard fired**" if result["guard"]["fired"] else ""),
            f"* every number below is measured with {weights}",
            f"* split: {result['split']['counts']['train']} train / {result['split']['counts']['val']} "
            f"validation (seed {result['split']['seed']}, {result['split']['source']}); "
            f"`{result['test_split']}` is untouched and is scored by `scripts/evaluate_stage2.py`",
            f"* generator parameters: {result['generator_parameters']:,}"
            + (
                f", discriminator: {result['discriminator_parameters']:,} (outside the budget)"
                if result["discriminator_parameters"]
                else ""
            ),
            f"* objective: {result['objective']}",
        ]
        if result["kl"]["epochs_recorded"]:
            lines.append(
                f"* KL: beta {result['kl']['beta']}, mean {_number(result['kl']['mean'], 4)} per latent "
                f"element over the run, {_number(result['kl']['final'], 4)} at the last epoch; "
                f"{_percent(result['kl'].get('share_final'))} of the loss at the last epoch "
                f"(max {_percent(result['kl'].get('share_max'))}), posterior at the clamp on "
                f"{_percent(result['kl'].get('saturated_final'))} of latent elements"
            )
        lines += [
            "",
            "| number | primary: last epoch | secondary: best by validation "
            f"(epoch {best['epoch']}) | dark frame, no restoration |",
            "| --- | --- | --- | --- |",
            f"| PSNR (dB) | {_number(primary['psnr'], 3)} | {_number(best['psnr'], 3)} | "
            f"{_number(baseline['psnr'], 3)} |",
            f"| SSIM | {_number(primary['ssim'], 4)} | {_number(best['ssim'], 4)} | "
            f"{_number(baseline['ssim'], 4)} |",
            f"| LPIPS | {_number(primary['lpips'], 4)} | {_number(best['lpips'], 4)} | "
            f"{_number(baseline['lpips'], 4)} |",
            "",
            (
                "The primary row is the last epoch of the fixed budget and is the number the "
                "comparison uses. The secondary row is the best epoch by validation PSNR, kept "
                "so the two can be compared; it is what `best.pt` holds."
                if result["checkpoints"]["best"]
                else "The primary row is the last epoch of the fixed budget and is the number "
                "the comparison uses. The secondary row is the best epoch by validation PSNR, "
                "kept so the two can be compared; its weights are not in this directory (the run "
                "resumed from a checkpoint with no `best.pt` beside it), so quote the number, not "
                "a file."
            ),
        ]
        if result["diagnosis_text"]:
            lines += ["", result["diagnosis_text"]]
        return chr(10).join(lines) + chr(10)


def _diagnostics_patience(restoration: RestorationConfig):
    """A patience for :mod:`src.diagnostics`, which describes curves and stops nothing.

    The guard's collapse window is the closest thing a fixed-budget run has to a
    "this stopped improving" threshold, so it is what the description is written
    against.
    """
    from src.config import EarlyStoppingConfig  # noqa: PLC0415 - avoids a top-level cycle

    return EarlyStoppingConfig(
        enabled=False,
        patience=int(restoration.guard.collapse_patience),
        min_delta=0.0,
        metric=restoration.selection_metric,
    )


def _history_keys(history: Sequence[dict[str, float]]) -> list[str]:
    """Every key any epoch recorded, in the order the first epoch introduced it."""
    keys: list[str] = []
    for row in history:
        for key in row:
            if key not in keys:
                keys.append(key)
    return keys


def format_epoch_line(row: dict[str, Any], epochs: int, improved: bool = False) -> str:
    """One epoch on one line, for the log the session prints.

    The skip counter's denominator is the batch count the history row stores as
    ``batches``. Reading it under a name the row never had - ``train_batches`` - made
    every epoch print "skipped 5/0", which reads as a counter that is broken rather
    than as no step having been skipped. Kept as a function so the notebook's
    register can assert the number it prints instead of grepping the format string.
    """
    return (
        "epoch %d/%d | train %.4f | grad norm %s | skipped %d/%d | scale %.0f | "
        "val PSNR %.3f dB (input %.3f) | SSIM %.4f | LPIPS %s | %.1fs%s"
        % (
            int(row.get("epoch", 0)),
            int(epochs),
            float(row.get("train_loss", float("nan"))),
            _number(row.get("train_grad_norm"), 3),
            int(row.get("train_skipped", 0)),
            int(row.get("batches", 0)),
            float(row.get("train_amp_scale", 1.0)),
            float(row.get("val_psnr", float("nan"))),
            float(row.get("val_psnr_input", float("nan"))),
            float(row.get("val_ssim", float("nan"))),
            _number(row.get("val_lpips"), 4),
            float(row.get("seconds", 0.0)),
            " | best" if improved else "",
        )
    )


def _plain(value: Any) -> Any:
    """Dataclasses and tuples as plain JSON-friendly values."""
    import dataclasses

    if dataclasses.is_dataclass(value):
        return {field.name: _plain(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _format_csv(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if value != value else f"{value:.6g}"
    return str(value)


def _number(value: Any, digits: int) -> str:
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:
        return "-"
    return f"{number:.{digits}f}"


def _percent(value: Any) -> str:
    """A 0..1 share as a percentage, or ``-`` when the run did not record one."""
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:
        return "-"
    return f"{100.0 * number:.2f}%"


def train_family(
    family: str,
    seed: int,
    cfg: Config,
    logger: logging.Logger,
    run_dir: Path,
    *,
    resume: Path | None = None,
    epochs: int | None = None,
    limit_batches: int | None = None,
    max_val_batches: int | None = None,
    trust_checkpoint: bool = False,
) -> dict[str, Any]:
    """Train one family with one seed and return its metrics.

    Args:
        family: ``ae``, ``vae`` or ``gan``.
        seed: Base seed for this run.
        cfg: The loaded configuration; ``cfg.stage2.restoration`` drives it.
        logger: Where progress goes.
        run_dir: The run directory to write into (figures, checkpoints, results).
        resume: Checkpoint to continue from, usually ``<run_dir>/last.pt``.
        epochs: Override the configured epoch count (a short run, or extending one).
        limit_batches: Use at most this many training batches per epoch.
        max_val_batches: Use at most this many validation batches.
        trust_checkpoint: Allow the resume checkpoint to be read with
            ``weights_only=False``. Only for this project's own checkpoint from before the
            RNG state was stored in plain form.

    Returns:
        The run's result dictionary, also written to ``results.json``.
    """
    trainer = _Trainer(
        family,
        seed,
        cfg,
        logger,
        run_dir,
        epochs=epochs,
        limit_batches=limit_batches,
        max_val_batches=max_val_batches,
        trust_checkpoint=trust_checkpoint,
    )
    if max_val_batches is not None:
        # A capped validation scores a fraction of the split. The number is a smoke-run
        # reading, not a validation score, and the run's own log has to say so.
        logger.warning(
            "validation is CAPPED to %d batch(es) of %d: the validation PSNR, SSIM and LPIPS "
            "below are measured on a fraction of the validation split and must not be "
            "reported as this run's validation score",
            int(max_val_batches),
            max(1, len(trainer.val_loader)),
        )
    else:
        logger.info(
            "validation covers the whole split: %d batch(es), %d frame(s)",
            len(trainer.val_loader),
            len(trainer.val_loader.dataset),
        )
    return trainer.run(resume=resume)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the restoration families (Stage 2).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=Path("configs/stage2.yaml"))
    parser.add_argument("--family", choices=FAMILIES, default=None, help="one family (default: all)")
    parser.add_argument("--seed", type=int, default=None, help="one seed (default: all configured)")
    parser.add_argument("--epochs", type=int, default=None, help="override the configured epochs")
    parser.add_argument("--resume", type=Path, default=None, help="checkpoint to continue from")
    parser.add_argument(
        "--limit-batches", type=int, default=None, help="training batches per epoch (a short run)"
    )
    return parser.parse_args(argv)


def run_grid(
    cfg: Config,
    families: Sequence[str],
    seeds: Sequence[int],
    *,
    epochs: int | None = None,
    resume: Path | None = None,
    limit_batches: int | None = None,
    max_val_batches: int | None = None,
    trust_checkpoint: bool = False,
) -> list[dict[str, Any]]:
    """Train every requested family and seed, one run directory each.

    Each run gets its own directory under ``outputs/runs`` with its own log,
    configuration snapshot, checkpoints and figures, so one family failing does
    not take the others' results with it.

    Returns:
        One result dictionary per run.
    """
    from src.cli import finish_run, start_run  # noqa: PLC0415 - avoids an import cycle

    results: list[dict[str, Any]] = []
    for family in families:
        for seed in seeds:
            context = start_run(cfg, f"stage2-{family}")
            try:
                result = train_family(
                    family,
                    seed,
                    cfg,
                    context.logger,
                    context.run_dir,
                    resume=resume,
                    epochs=epochs,
                    limit_batches=limit_batches,
                    max_val_batches=max_val_batches,
                    trust_checkpoint=trust_checkpoint,
                )
            except Exception as exc:  # noqa: BLE001 - recorded, then re-raised
                finish_run(context, {"error": str(exc)}, ok=False)
                raise
            finish_run(context, result)
            results.append(result)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    """Run the configured grid, one run directory per family and seed."""
    from src.cli import read_config  # noqa: PLC0415 - avoids an import cycle

    args = parse_args(argv)
    cfg = read_config(args)
    families = (args.family,) if args.family else tuple(cfg.stage2.restoration.families)
    seeds = (args.seed,) if args.seed is not None else tuple(cfg.stage2.restoration.seeds)
    run_grid(
        cfg,
        families,
        seeds,
        epochs=args.epochs,
        resume=args.resume,
        limit_batches=args.limit_batches,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
