#!/usr/bin/env python
"""Convert ExDark annotations to YOLO labels and draw visual samples.

Writes ``data/processed/exdark_yolo`` (12-class YOLO dataset, official split) and
``data/processed/exdark_yolo_coco80`` (the same images with labels remapped into
COCO label space, which is what the Stage 1 baseline is scored on).

Examples
--------
    python scripts/convert_labels.py
    python scripts/convert_labels.py --force --samples 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.data.exdark_to_yolo import (  # noqa: E402
    ConversionError,
    build_coco_space_dataset,
    convert_exdark_to_yolo,
    write_visual_samples,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--force", action="store_true", help="rebuild even if the converted dataset exists")
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="number of annotated sample images to write (default: conversion.sample_count)",
    )
    parser.add_argument("--no-samples", action="store_true", help="skip the visual samples")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "convert")
    logger = context.logger

    try:
        report = convert_exdark_to_yolo(cfg, logger, force=args.force)
        coco_report = build_coco_space_dataset(cfg, logger, force=args.force)
        samples: list[Path] = []
        if not args.no_samples:
            samples = write_visual_samples(
                cfg,
                logger,
                context.run_dir / "figures" / "label_samples",
                count=args.samples,
            )
    except ConversionError as exc:
        logger.error("conversion failed: %s", exc)
        finish_run(context, {"error": str(exc)}, ok=False)
        return 1

    summary = {
        "images_per_split": report["images_per_split"],
        "boxes_per_split": report["boxes_per_split"],
        "boxes_total": report["boxes_total"],
        "clipped_boxes": report["clipped_boxes"],
        "dropped_boxes": report["dropped_boxes"],
        "images_without_boxes": len(report["images_without_boxes"]),
        "coco_instances": coco_report["total_instances"],
        "samples": [str(path) for path in samples],
        "data_yaml": report["data_yaml"],
    }
    logger.info("next step: python scripts/make_data_card.py, then python scripts/run_baseline.py")
    finish_run(context, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
