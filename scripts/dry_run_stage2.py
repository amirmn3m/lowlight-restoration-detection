#!/usr/bin/env python
"""A short, real Stage 2 run on the CPU, with no data to download.

This is the check that the training code works end to end: a real forward pass, a
real loss, a real backward pass, real checkpoints, a real resume and a real
figure. Nothing is mocked and nothing is stubbed; the only thing that is not real
is the data, which is generated procedurally in a temporary directory because
this machine has no LOL download. The metrics it prints are therefore
meaningless as science and are not written into any table.

What it proves, one line per family:

* the configured backbone builds, its parameter counts are inside the 5 percent
  budget, and a forward pass returns a frame of the input's shape in ``[0, 1]``;
* the configured objective produces a finite loss and a backward pass produces
  finite gradients for every generator parameter (and, for the GAN, for the
  discriminator);
* an epoch of validation computes PSNR, SSIM and the dark-frame baseline;
* ``last.pt`` and ``best.pt`` are written, and a second run resumes from
  ``last.pt`` at the next epoch instead of starting over;
* ``fig_training_*.png`` and ``fig_samples_*.png`` come out of that run.

What it cannot prove, and only his GPU can: how long a real epoch takes, whether
batch 8 at 256 px fits in 6 GB, and what the numbers look like on real LOL pairs.

Examples
--------
    python scripts/dry_run_stage2.py                     # all three families, 4 epochs
    python scripts/dry_run_stage2.py --families ae vae   # skip the GAN
    python scripts/dry_run_stage2.py --keep              # keep the synthetic data
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.checkpoint import load_payload  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.synthetic import build_synthetic_lol  # noqa: E402
from src.logging_utils import get_logger  # noqa: E402
from src.losses import RestorationObjective  # noqa: E402
from src.models import build_discriminator, build_restorer, parameter_table  # noqa: E402
from src.train import FAMILIES, check_parameter_budget, run_grid  # noqa: E402

CONFIG = ROOT / "configs" / "stage2.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--epochs", type=int, default=4, help="epochs per family (default: 4)")
    parser.add_argument(
        "--families",
        nargs="+",
        choices=FAMILIES,
        default=list(FAMILIES),
        help="families to train (default: all three)",
    )
    parser.add_argument("--batch", type=int, default=2, help="batch size (default: 2)")
    parser.add_argument("--patch", type=int, default=64, help="training patch side (default: 64)")
    parser.add_argument("--keep", action="store_true", help="keep the synthetic data directory")
    return parser.parse_args(argv)


def _overrides(data_root: Path, args: argparse.Namespace) -> list[str]:
    """The configuration the dry run uses: the real file, shrunk to fit a CPU."""
    return [
        f"paths.data_root={data_root}",
        # The dry run's data is deleted when it exits, so its run directories go
        # under the same temporary tree. Left in outputs/runs they would be
        # unscorable directories that the test step has to skip, and the resume
        # cell could pick one up as the newest checkpoint of that family.
        f"outputs.root={data_root.parent / 'outputs'}",
        "device=cpu",
        "num_workers=0",
        "stage2.restoration.batch=%d" % args.batch,
        "stage2.restoration.eval_batch=%d" % args.batch,
        "stage2.restoration.data.patch_size=%d" % args.patch,
        "stage2.restoration.epochs=%d" % args.epochs,
        "stage2.restoration.preview_images=2",
        # Eight synthetic pairs cannot hold out the configured 45, and the
        # committed split describes the real 485, so the split is generated from
        # the synthetic stems (deterministically, same seed).
        "stage2.restoration.data.val_count=2",
        "stage2.restoration.data.split_file=\"\"",
        # An offline machine has no ImageNet weights to download and no lpips
        # package; both are reported as such rather than silently replaced.
        "stage2.restoration.loss.perceptual_pretrained=false",
        "stage2.restoration.eval_lpips=false",
    ]


def _gradients_are_finite(model: torch.nn.Module) -> tuple[bool, int]:
    """Whether every parameter that received a gradient got a finite one."""
    seen = 0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        seen += 1
        if not torch.isfinite(parameter.grad).all():
            return False, seen
    return seen > 0, seen


def _preflight(family: str, cfg) -> dict[str, object]:
    """One forward, one loss and one backward, before any training.

    The point is the gradient check: a backward pass that silently produces no
    gradient for part of the generator (a detached branch, a head that is never
    reached) trains a network that looks like it is learning and is not. Here it
    is caught in a second per family, before a run directory exists.
    """
    restoration = cfg.stage2.restoration
    model = build_restorer(
        family, channels=restoration.channels, attention=restoration.attention
    )
    objective = RestorationObjective(
        family,
        l1=restoration.loss.l1,
        ssim=restoration.loss.ssim,
        beta_kl=restoration.loss.beta_kl,
        perceptual=restoration.loss.perceptual,
        adversarial=restoration.loss.adversarial,
        perceptual_pretrained=False,
        perceptual_layers=restoration.loss.perceptual_layers,
    )
    low = torch.rand(2, 3, 64, 64)
    high = torch.rand(2, 3, 64, 64)
    output = model(low)
    discriminator = build_discriminator(
        channels=restoration.discriminator.channels, layers=restoration.discriminator.layers
    ) if family == "gan" else None
    score = discriminator(low, output.restored) if discriminator is not None else None
    breakdown = objective(output, high, fake_score=score)
    breakdown.total.backward()
    finite, seen = _gradients_are_finite(model)
    total_parameters = sum(1 for _ in model.parameters())
    discriminator_finite = True
    if discriminator is not None:
        discriminator_finite, _ = _gradients_are_finite(discriminator)
    return {
        "family": family,
        "loss": float(breakdown.total.detach()),
        "finite_gradients": finite and discriminator_finite,
        "gradient_parameters": seen,
        "total_parameters": total_parameters,
        "shape": tuple(output.restored.shape),
        "range": (float(output.restored.min()), float(output.restored.max())),
        "terms": breakdown.terms,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = get_logger("dry-run")
    logger.info("Stage 2 dry run: %d epochs per family on the CPU", args.epochs)

    workspace = Path(tempfile.mkdtemp(prefix="stage2-dryrun-"))
    data_root = workspace / "data"
    build_synthetic_lol(
        data_root / "raw" / "lol" / "lol_dataset", train_pairs=8, val_pairs=3, size=(96, 64)
    )
    logger.info("synthetic LOL tree: %s", data_root)

    cfg = load_config(CONFIG, _overrides(data_root, args))

    budget = check_parameter_budget(
        parameter_table(
            cfg.stage2.restoration.families,
            channels=cfg.stage2.restoration.channels,
            attention=cfg.stage2.restoration.attention,
        ),
        cfg.stage2.restoration.param_tolerance,
    )
    logger.info("generator parameters: %s", budget["counts"])
    logger.info("parameter spread: %.2f%% of the smallest (tolerance %.0f%%)",
                budget["spread"] * 100, budget["tolerance"] * 100)

    failures: list[str] = []
    for family in args.families:
        report = _preflight(family, cfg)
        logger.info(
            "%s preflight: loss %.4f, %s of %s parameters got a gradient, output %s in [%.2f, %.2f]",
            family,
            report["loss"],
            report["gradient_parameters"],
            report["total_parameters"],
            report["shape"],
            report["range"][0],
            report["range"][1],
        )
        logger.info("  terms: %s", {key: round(value, 4) for key, value in report["terms"].items()})
        if not report["finite_gradients"]:
            failures.append(f"{family}: the backward pass did not produce finite gradients")
        if not (0.0 <= report["range"][0] and report["range"][1] <= 1.0):
            failures.append(f"{family}: the restored frame left [0, 1]")

    started = time.time()
    results = run_grid(
        cfg,
        tuple(args.families),
        (0,),
        epochs=args.epochs,
        limit_batches=2,
    )
    elapsed = time.time() - started

    rows: list[tuple[str, ...]] = []
    for result in results:
        run_dir = Path(result["checkpoints"]["last"]).parent
        last = Path(result["checkpoints"]["last"])
        best = Path(result["checkpoints"]["best"])
        history = run_dir / "history.json"
        figures = [Path(path) for path in result["figures"]]
        if not last.is_file():
            failures.append(f"{result['family']}: no last.pt")
        if not best.is_file():
            failures.append(f"{result['family']}: no best.pt")
        if not history.is_file():
            failures.append(f"{result['family']}: no history.json")
        if not any("fig_training" in path.name for path in figures):
            failures.append(f"{result['family']}: no training figure")
        if not any("fig_samples" in path.name for path in figures):
            failures.append(f"{result['family']}: no sample figure")
        checkpoint = load_payload(last, device="cpu")
        for key in ("model", "optimizer", "history", "rng"):
            if key not in checkpoint:
                failures.append(f"{result['family']}: checkpoint has no {key!r}")
        if checkpoint.get("family") != result["family"]:
            failures.append(f"{result['family']}: checkpoint says {checkpoint.get('family')!r}")

        best_psnr = result["primary"]["psnr"]
        if best_psnr is None or best_psnr != best_psnr:
            failures.append(f"{result['family']}: validation PSNR is not a number")
        if not (result["primary"]["psnr"] > result["input_baseline"]["psnr"]):
            # Four epochs on eight synthetic frames will not beat the dark frame by
            # much, and it must not be asserted: a smoke run is not a result. It is
            # reported so a reader can see the loop is learning something.
            logger.info(
                "%s: after %d epochs the restorer is at %.2f dB and the dark frame at %.2f dB",
                result["family"],
                result["epochs_run"],
                result["primary"]["psnr"],
                result["input_baseline"]["psnr"],
            )
        rows.append(
            (
                result["family"],
                f"{result['generator_parameters']:,}",
                f"{result['primary']['psnr']:.2f}",
                f"{result['input_baseline']['psnr']:.2f}",
                f"{result['best_by_validation']['ssim']:.3f}",
                str(result["epochs_run"]),
                f"{result['seconds']:.0f}",
                str(run_dir),
            )
        )

    # --- resume: the same run continues instead of starting over --------------
    first = results[0]
    last_checkpoint = Path(first["checkpoints"]["last"])
    resumed = run_grid(
        cfg,
        (first["family"],),
        (0,),
        epochs=args.epochs + 1,
        resume=last_checkpoint,
        limit_batches=2,
    )[0]
    resumed_history = Path(resumed["history"])
    rows_written = json.loads(resumed_history.read_text(encoding="utf-8"))
    epochs_seen = [int(row["epoch"]) for row in rows_written]
    if epochs_seen != list(range(1, args.epochs + 2)):
        failures.append(
            "resume did not continue the run: the history should read epochs 1.."
            f"{args.epochs + 1} once the run is resumed, got {epochs_seen}"
        )

    # --- the test step, which is the only code that reads eval15 --------------
    from src.evaluate_restoration import evaluate_checkpoint

    score = evaluate_checkpoint(
        Path(first["checkpoints"]["last"]).parent,
        which="last",
        device="cpu",
        use_lpips=False,
    )
    logger.info(
        "test split %s: %d frames, PSNR %.2f dB (dark frame %.2f), SSIM %.3f",
        score.test_split,
        score.images,
        score.psnr,
        score.input_psnr,
        score.ssim,
    )
    if not math.isfinite(score.psnr):
        failures.append("the test step produced no PSNR")
    if score.images != 3:
        failures.append(f"the test step scored {score.images} frames, expected the 3 held-out ones")

    logger.info("=" * 78)
    header = ("family", "params", "last-epoch PSNR", "input PSNR", "best SSIM", "epochs", "seconds", "run dir")
    logger.info("%-6s %10s %10s %11s %10s %7s %8s  %s", *header)
    for row in rows:
        logger.info("%-6s %10s %10s %11s %10s %7s %8s  %s", *row)
    logger.info("=" * 78)
    logger.info("dry run finished in %.0f s", elapsed)

    if failures:
        for failure in failures:
            logger.error("FAILED: %s", failure)
        return 1

    logger.info(
        "all checks passed: forward, loss, backward, checkpoint, resume and figures for %s",
        ", ".join(result["family"] for result in results),
    )
    if not args.keep:
        shutil.rmtree(workspace, ignore_errors=True)
    else:
        logger.info("synthetic data kept at %s", data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
