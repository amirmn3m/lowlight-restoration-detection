#!/usr/bin/env python
"""Download LOL and ExDark into the paths configured for this project.

Examples
--------
    python scripts/download_data.py
    python scripts/download_data.py --dataset exdark --force

Both downloads are idempotent: an existing, complete copy is left alone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.data.download import DownloadError, download_exdark, download_lol  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument(
        "--dataset",
        choices=("all", "lol", "exdark"),
        default="all",
        help="which dataset to download (default: all)",
    )
    parser.add_argument("--force", action="store_true", help="download again even if the data is present")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "download")
    logger = context.logger

    try:
        roots: dict[str, Path] = {}
        if args.dataset in ("all", "lol"):
            roots["lol"] = download_lol(cfg, logger, force=args.force)
        if args.dataset in ("all", "exdark"):
            roots["exdark"] = download_exdark(cfg, logger, force=args.force)
    except DownloadError as exc:
        logger.error("download failed: %s", exc)
        finish_run(context, {"error": str(exc)}, ok=False)
        return 1

    summary = {name: str(path) for name, path in roots.items()}
    logger.info("data ready: %s", summary)
    logger.info("next step: python scripts/verify_data.py")
    finish_run(context, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
