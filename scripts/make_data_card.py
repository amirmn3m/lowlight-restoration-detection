#!/usr/bin/env python
"""Build the data card: per-class counts, brightness and image sizes.

Writes CSV files plus figures into the run directory (``outputs/runs/<time>_datacard``)
so the numbers can go straight into the thesis and the figures into an appendix.

Examples
--------
    python scripts/make_data_card.py
    python scripts/make_data_card.py --dataset lol
    python scripts/make_data_card.py --limit 200      # quick look at 200 images per split
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.data.exclusions import split_frame_stems  # noqa: E402
from src.datacard import build_exdark_data_card, build_lol_data_card, write_lighting_distribution  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--dataset", choices=("all", "exdark", "lol"), default="all")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="cap images per split for a quick look (0 = all, the default)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "datacard")
    logger = context.logger

    summaries: dict[str, dict] = {}
    try:
        if args.dataset in ("all", "exdark"):
            classlist = cfg.paths.exdark_raw / cfg.data.exdark.classlist_filename
            membership = None
            if classlist.is_file():
                membership = split_frame_stems(
                    classlist,
                    cfg.data.split_map,
                    cfg.project_root,
                    cfg.data.exdark.exclusions_file,
                )
            else:
                logger.warning(
                    "no %s, so the card cannot check its frames against the split; its counts "
                    "are of the converted tree as it stands",
                    classlist,
                )
            result = build_exdark_data_card(
                cfg.paths.exdark_yolo,
                context.run_dir / "exdark",
                class_names=cfg.data.classes,
                sample_size=cfg.data_card.sample_size,
                brightness_bins=cfg.data_card.brightness_bins,
                seed=cfg.seed,
                logger=logger,
                limit_per_split=args.limit,
                membership=membership,
            )
            summaries["exdark"] = result.summary
            lighting = write_lighting_distribution(
                classlist,
                context.run_dir / "exdark",
                cfg.data.split_map,
                logger,
                project_root=cfg.project_root,
                exclusions_file=cfg.data.exdark.exclusions_file,
            )
            if lighting is not None:
                summaries["lighting"] = {"per_split": lighting["per_split"]}
        if args.dataset in ("all", "lol"):
            result = build_lol_data_card(
                cfg.paths.lol_root,
                context.run_dir / "lol",
                sample_size=cfg.data_card.sample_size,
                seed=cfg.seed,
                logger=logger,
            )
            summaries["lol"] = result.summary
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        logger.error("run scripts/convert_labels.py first if the converted dataset is missing")
        finish_run(context, {"error": str(exc)}, ok=False)
        return 1

    logger.info("data card ready in %s", context.run_dir)
    finish_run(context, {"datasets": list(summaries)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
