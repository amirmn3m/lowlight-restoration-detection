#!/usr/bin/env python
"""Train the Stage 2 restoration families (AE, VAE, GAN).

One command per run directory. Everything it needs comes from
``configs/stage2.yaml``: the three families, the three seeds, the patch size, the
loss weights, the optimiser, early stopping and the discriminator.

Examples
--------
    # the whole grid the thesis reports (3 families x 3 seeds, 100 epochs each)
    python scripts/train_restoration.py

    # one family, one seed
    python scripts/train_restoration.py --family ae --seed 0

    # continue a run that a Colab or Kaggle session cut short
    python scripts/train_restoration.py --family gan --seed 0 \\
        --resume outputs/runs/20261212-101500_stage2-gan/last.pt

    # a two-minute check that the pipeline works on this machine
    python scripts/train_restoration.py --family ae --epochs 2 --limit-batches 3 --device cpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, read_config  # noqa: E402
from src.train import FAMILIES, run_grid  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage2.yaml"))
    parser.add_argument(
        "--family",
        nargs="+",
        choices=FAMILIES,
        default=None,
        help="subset of families to train (default: all configured)",
    )
    parser.add_argument(
        "--seed",
        nargs="+",
        type=int,
        default=None,
        help="subset of seeds to train (default: all configured)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="override the configured epoch count (a short run, or extending one)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="checkpoint to continue from, usually <run_dir>/last.pt",
    )
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help=(
            "read a Stage 2 checkpoint with weights_only=False. Only for this project's own "
            "checkpoints written before the RNG state was stored in plain form (before "
            "2026-12-15): a checkpoint is a pickle, so this runs whatever the file contains"
        ),
    )
    parser.add_argument(
        "--limit-batches",
        type=int,
        default=None,
        help="stop each epoch after this many training batches (a smoke run)",
    )
    parser.add_argument(
        "--limit-val-batches",
        type=int,
        default=None,
        help="stop each validation pass after this many batches (a smoke run). Off by default: "
        "a capped validation reports a score on a fraction of the split and says so in the log",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="override the configured device: cuda, cuda:0 or cpu",
    )
    parser.add_argument(
        "--beta-kl",
        type=float,
        default=None,
        help="VAE ablation: override the KL weight (the configured sweep is "
        "stage2.restoration.ablation.beta_kl; nothing is swept unless asked)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.device:
        args.override = [*args.override, f"device={args.device}"]
    if args.beta_kl is not None:
        if args.family and "vae" not in args.family:
            print("error: --beta-kl only applies to the vae family", file=sys.stderr)
            return 2
        args.override = [*args.override, f"stage2.restoration.loss.beta_kl={args.beta_kl}"]
    cfg = read_config(args)
    families = tuple(args.family) if args.family else tuple(cfg.stage2.restoration.families)
    seeds = tuple(args.seed) if args.seed else tuple(cfg.stage2.restoration.seeds)
    if args.resume is not None and (len(families) != 1 or len(seeds) != 1):
        print(
            "error: --resume continues one run, so pass exactly one --family and one --seed",
            file=sys.stderr,
        )
        return 2
    run_grid(
        cfg,
        families,
        seeds,
        epochs=args.epochs,
        resume=args.resume,
        trust_checkpoint=args.trust_checkpoint,
        limit_batches=args.limit_batches,
        max_val_batches=args.limit_val_batches,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
