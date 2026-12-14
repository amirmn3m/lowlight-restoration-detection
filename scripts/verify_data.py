#!/usr/bin/env python
"""Verify the downloaded data and the converted labels.

Checks the LOL pairs, the ExDark image and box counts against the official
totals, the official split, and the converted YOLO dataset. Exits with status 1
when anything that matters is wrong, so a bad download can never feed a training
run.

Examples
--------
    python scripts/verify_data.py
    python scripts/verify_data.py --no-official-totals   # for a deliberate subset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.data.verify import verify_all  # noqa: E402
from src.logging_utils import write_json  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument(
        "--no-official-totals",
        action="store_true",
        help="skip the comparison with the published ExDark totals (only for a deliberate subset)",
    )
    parser.add_argument(
        "--skip-converted",
        action="store_true",
        help="verify only the raw downloads, not the converted YOLO dataset",
    )
    return parser.parse_args(argv)


def _split_line(report: dict) -> str:
    """The split counts, taken from the checks themselves so the line cannot disagree."""
    parts = [
        f"{check['name']} {check['detail']}"
        for check in report["checks"]
        if check["name"].startswith("lol.our485.pairs")
    ]
    return "; ".join(parts)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "verify")
    logger = context.logger

    if args.no_official_totals:
        logger.warning(
            "official ExDark totals are not being checked; this is only valid for a "
            "deliberately partial copy of the dataset"
        )

    report = verify_all(
        cfg,
        logger,
        check_official_totals=not args.no_official_totals,
        include_converted=not args.skip_converted,
    )
    write_json(context.run_dir / "verification.json", report)

    for check in report["checks"]:
        marker = "ok  " if check["ok"] else check["severity"].upper()
        logger.info("[%s] %-32s %s", marker, check["name"], check["detail"])
        # Every failed check on stdout too. The notebook cell shows stdout, and an
        # exit code alone does not say which check failed or why.
        if not check["ok"]:
            print(f"[{marker}] {check['name']}: {check['detail']}")

    logger.info(
        "%d check(s), %d error(s), %d warning(s)",
        len(report["checks"]),
        report["errors"],
        report["warnings"],
    )
    # The one line that says whether the data is usable, where the cell can see it:
    # counts and the split sizes, not just an exit code.
    print(
        f"{len(report['checks'])} check(s), {report['errors']} error(s), "
        f"{report['warnings']} warning(s); passed={report['passed']}"
    )
    split_line = _split_line(report)
    if split_line:
        print(split_line)
    finish_run(context, {"passed": report["passed"], "errors": report["errors"]}, ok=report["passed"])

    if not report["passed"]:
        logger.error("verification failed; fix the data before continuing")
        return 1
    logger.info("next step: python scripts/convert_labels.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
