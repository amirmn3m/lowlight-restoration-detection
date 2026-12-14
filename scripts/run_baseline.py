#!/usr/bin/env python
"""Run the Stage 1 baseline: frozen COCO detectors on the raw ExDark test split.

Protocol A of the proposal. Nothing is trained and no threshold is tuned: each
detector is loaded from its published COCO weights and scored on the untouched
ExDark images, with the twelve ExDark classes mapped into COCO label space.

Examples
--------
    python scripts/run_baseline.py
    python scripts/run_baseline.py --models yolo26s
    python scripts/run_baseline.py --device cpu          # slow, but works without a GPU
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.evaluate import evaluate_baseline  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="NAME",
        help="subset of configured models to evaluate (default: all)",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        metavar="NAME",
        help="subset of configured preprocessing variants to evaluate (default: all)",
    )
    parser.add_argument(
        "--no-cross-check",
        action="store_true",
        help="skip the comparison pass against Ultralytics' own evaluator",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="override the configured device: cuda, cuda:0 or cpu",
    )
    parser.add_argument(
        "--force-dataset",
        action="store_true",
        help="rebuild the COCO-space dataset before evaluating",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "baseline")
    logger = context.logger

    try:
        payload = evaluate_baseline(
            cfg,
            logger,
            context.run_dir,
            models=args.models,
            variants=args.variants,
            device=args.device,
            force_dataset=args.force_dataset,
            cross_check=not args.no_cross_check,
            provenance=context.metadata.get("provenance"),
        )
    except (RuntimeError, FileNotFoundError) as exc:
        logger.error("baseline failed: %s", exc)
        finish_run(context, {"error": str(exc)}, ok=False)
        return 1

    for model in payload["models"]:
        logger.info(
            "%-10s mAP@0.5 %.4f | mAP@0.5:0.95 %.4f | %.1f ms/image",
            model["model"],
            model["map50"],
            model["map50_95"],
            model["speed"].get("inference", float("nan")),
        )
    logger.info("results written to %s", context.run_dir)
    finish_run(context, {"models": [model["model"] for model in payload["models"]]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
