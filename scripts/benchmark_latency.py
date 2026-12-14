#!/usr/bin/env python
"""Measure per-image latency and throughput, on GPU and on CPU.

Writes benchmark.csv, benchmark.md, benchmark.json and a figure into a fresh run
directory, and records the hardware the numbers came from.

Examples:
    python scripts/benchmark_latency.py
    python scripts/benchmark_latency.py --models yolo26s --override benchmark.images=20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark import benchmark_models  # noqa: E402
from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--models", nargs="+", default=None, help="subset of configured model names")
    return parser.parse_args()


def main() -> int:
    """Run the benchmark and return a process exit code."""
    args = parse_args()
    cfg = read_config(args)
    context = start_run(cfg, "benchmark")
    try:
        payload = benchmark_models(cfg, context.logger, context.run_dir, models=args.models)
    except Exception as exc:  # noqa: BLE001 - reported, then re-raised for the traceback
        context.logger.error("benchmark failed: %s", exc)
        finish_run(context, {"error": str(exc)}, ok=False)
        raise
    measured = [row for row in payload["rows"] if row.get("status") == "ok"]
    finish_run(context, {"measured": len(measured), "hardware": payload["hardware"].get("gpu")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
