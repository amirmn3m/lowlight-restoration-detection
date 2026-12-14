#!/usr/bin/env python
"""Write or check the SHA-256 manifest of the downloaded data.

The manifest is what lets a run name the exact files behind its numbers. Build it
once after downloading, commit nothing (the data itself is ignored), and check it
whenever the data might have changed.

Examples:
    python scripts/make_manifest.py
    python scripts/make_manifest.py --verify
    python scripts/make_manifest.py --scope raw --limit 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.logging_utils import write_json  # noqa: E402
from src.manifest import (  # noqa: E402
    build_manifest,
    load_manifest,
    verify_manifest,
    write_manifest,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SCOPES = {
    "raw": ("raw", IMAGE_SUFFIXES),
    "processed": ("processed", IMAGE_SUFFIXES),
    "all": ("", None),
}


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--scope", choices=sorted(SCOPES), default="raw", help="which data to hash (default: raw)")
    parser.add_argument("--verify", action="store_true", help="check the data against an existing manifest")
    parser.add_argument("--limit", type=int, default=None, help="hash at most this many files (quick check)")
    return parser.parse_args()


def main() -> int:
    """Build or verify the manifest and return a process exit code."""
    args = parse_args()
    cfg = read_config(args)
    context = start_run(cfg, "manifest")
    logger = context.logger
    manifest_path = cfg.paths.manifest
    subdir, suffixes = SCOPES[args.scope]
    root = cfg.paths.data_root / subdir if subdir else cfg.paths.data_root

    if args.verify:
        if not manifest_path.is_file():
            logger.error("no manifest at %s; run without --verify first", manifest_path)
            finish_run(context, {"ok": False}, ok=False)
            return 2
        manifest = load_manifest(manifest_path)
        report = verify_manifest(root, manifest)
        write_json(context.run_dir / "manifest_check.json", report)
        logger.info(
            "checked %d files: %d missing, %d changed, %d extra",
            report["checked"],
            len(report["missing"]),
            len(report["changed"]),
            len(report["extra"]),
        )
        for name in ("missing", "changed", "extra"):
            for item in report[name][:10]:
                logger.warning("%s: %s", name, item)
        finish_run(context, {"ok": report["ok"], **{key: len(report[key]) for key in ("missing", "changed", "extra")}}, ok=report["ok"])
        return 0 if report["ok"] else 1

    manifest = build_manifest(root, suffixes=suffixes, label=args.scope, limit=args.limit)
    write_manifest(manifest_path, manifest)
    logger.info(
        "manifest: %d files, %.1f MB, written to %s",
        manifest["file_count"],
        manifest["total_bytes"] / 1e6,
        manifest_path,
    )
    finish_run(context, {"files": manifest["file_count"], "bytes": manifest["total_bytes"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
