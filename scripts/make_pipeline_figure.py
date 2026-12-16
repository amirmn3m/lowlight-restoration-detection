#!/usr/bin/env python
"""Draw the one figure that says what the whole project is for.

The thesis has four stages and two datasets, and a reader who opens the
repository cannot see from the code what any of it is aiming at. This script
writes that picture: the problem, the two datasets, the four stages with the
question each one answers underneath it, the two detection protocols side by
side, and the three things the result says at the end.

It draws nothing from a run, so it needs no data and no GPU: the figure is the
design, not a result. Running it again rewrites the same file.

Examples:
    python scripts/make_pipeline_figure.py
    python scripts/make_pipeline_figure.py --out /tmp/pipeline.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plots import plot_pipeline_diagram  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "figures" / "pipeline.png"


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="where to write the PNG (default: docs/figures/pipeline.png)",
    )
    return parser.parse_args()


def main() -> int:
    """Draw the figure and report where it landed."""
    args = parse_args()
    path = plot_pipeline_diagram(args.out, view="thesis")
    size_kb = path.stat().st_size / 1024
    print(f"wrote {path} ({size_kb:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
