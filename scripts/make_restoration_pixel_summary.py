#!/usr/bin/env python
"""What each restoration arm did to the pixels: a read-only summary of a finished run.

The Stage 3 row says an arm changed 2,557 of 2,557 frames and how long it took. It does not say
whether the arm lifted the exposure, denoised in place, or did both unevenly, so two arms that
are different treatments and two arms that are the same treatment under different names look
alike in the table. This reads the checkpoints a Stage 2 run already wrote and the split the run
already measured, restores each frame through the same pixel path the detector saw, and reports
per arm and seed:

  shift_mean / shift_sd       mean luminance change over the frame, and its spread across frames
  moved_mean                  share of pixels changed by more than --threshold
  dark_shift_mean             the same two, restricted to the frame's dark pixels
  dark_moved_mean

Nothing is written except this run's own directory, and no checkpoint, cache or split is
modified, so it can be run on a finished grid afterwards.

Examples
--------
    python scripts/make_restoration_pixel_summary.py --runs-root outputs/runs
    python scripts/make_restoration_pixel_summary.py --limit 200        # a quick look
    python scripts/make_restoration_pixel_summary.py --threshold 0.02 --dark-cut 0.2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.logging_utils import write_frame_csv, write_json, write_text  # noqa: E402
from src.pixel_summary import (  # noqa: E402
    DEFAULT_DARK_CUT,
    DEFAULT_THRESHOLD,
    measure_frames,
    summarise_shifts,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="the tree holding the Stage 2 run directories (default: the configured runs root)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="measure the first N frames of the split per arm (0 = all of it, the default)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"a pixel counts as moved above this luminance change (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--dark-cut",
        type=float,
        default=DEFAULT_DARK_CUT,
        help=f"pixels below this source luminance are the dark strata (default: {DEFAULT_DARK_CUT})",
    )
    parser.add_argument(
        "--which",
        choices=("last", "best"),
        default="last",
        help="which checkpoint of each run to measure (default: last, what Stage 3 measured)",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="restore on the CPU. Slow; without this the run refuses a CPU device",
    )
    return parser.parse_args(argv)


def _rows_markdown(rows: Sequence[dict[str, Any]], threshold: float, dark_cut: float) -> str:
    """The summary as a markdown table a reader can paste into a document."""
    lines = [
        "# What each arm did to the pixels",
        "",
        f"- A pixel counts as moved when its luminance changes by more than {threshold:.3f}.",
        f"- The dark strata are the source pixels below {dark_cut:.2f} luminance.",
        "- Spread is the standard deviation across frames, not across pixels.",
        "",
        "| arm | seed | frames | shift mean | shift sd | moved | dark shift | dark moved |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['arm']} | {row['seed']} | {row['frames']} | "
            f"{row['shift_mean']:+.4f} | {row['shift_sd']:.4f} | {row['moved_mean']:.3f} | "
            f"{_signed(row.get('dark_shift_mean'))} | {_share(row.get('dark_moved_mean'))} |"
        )
    lines += [
        "",
        "A positive shift means the arm made the frame brighter. An arm that leaves the pixels",
        "alone reports a shift of 0.0000 and a moved share of 0.000, which is a treatment that",
        "did nothing rather than a treatment that failed.",
        "",
    ]
    return "\n".join(lines)


def _signed(value: Any) -> str:
    """A luminance shift, which has a direction."""
    return "n/a" if value is None else f"{float(value):+.4f}"


def _share(value: Any) -> str:
    """A fraction of pixels, which does not."""
    return "n/a" if value is None else f"{float(value):.3f}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "pixel-summary")
    logger = context.logger

    import torch

    from src.evaluate import _read_image, build_ground_truth
    from src.stage3 import (
        RestorerTransform,
        discover_restoration_runs,
        load_restoration,
    )

    runs_root = Path(args.runs_root) if args.runs_root is not None else Path(cfg.outputs.runs_root)
    runs = discover_restoration_runs(runs_root, logger=logger)
    if not runs:
        logger.error(
            "no Stage 2 run directory with a checkpoint under %s. Point --runs-root at the tree "
            "the grid wrote (it holds <stamp>_stage2-<family> directories), or copy that tree "
            "back from the Drive folder it was carried to.",
            runs_root,
        )
        finish_run(context, {"error": "no stage2 runs"}, ok=False)
        return 2

    gt = build_ground_truth(cfg, logger)
    paths = list(gt.image_paths)
    if args.limit > 0:
        paths = paths[: args.limit]
        logger.info("measuring the first %d frame(s) of the split per arm", len(paths))
    if not paths:
        logger.error(
            "the %r split holds no frames under %s; run scripts/convert_labels.py first",
            cfg.baseline.split,
            cfg.paths.exdark_coco,
        )
        finish_run(context, {"error": "no frames"}, ok=False)
        return 2

    def frames():
        """One frame at a time: decoding the whole split would cost gigabytes for nothing."""
        for path in paths:
            path = Path(path)
            yield path.stem, _read_image(path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        logger.error(
            "no GPU is visible, and restoring %d frame(s) per arm on the CPU is slow. Pass "
            "--allow-cpu to do it anyway.",
            len(paths),
        )
        finish_run(context, {"error": "cpu without --allow-cpu"}, ok=False)
        return 2
    logger.info("restoring %d frame(s) per arm on %s", len(paths), device)

    rows: list[dict[str, Any]] = []
    per_frame: list[dict[str, Any]] = []
    for run_dir in runs:
        model, checkpoint = load_restoration(run_dir, which=args.which, device=device, logger=logger)
        transform = RestorerTransform(
            model,
            device,
            amp=False,
            max_pixels=int(getattr(cfg.stage3, "max_restore_pixels", 0) or 0),
        )
        shifts = measure_frames(transform, frames(), threshold=args.threshold, dark_cut=args.dark_cut)
        summary = summarise_shifts(shifts)
        row = {
            "run": run_dir.name,
            "arm": f"{checkpoint.family}(seed={checkpoint.seed})",
            "family": checkpoint.family,
            "seed": int(checkpoint.seed),
            "checkpoint": args.which,
            "weights_sha256": checkpoint.weights_sha256,
            **{key: value for key, value in summary.items() if key != "frames"},
            "frames": summary["frames"],
            "threshold": args.threshold,
            "dark_cut": args.dark_cut,
        }
        rows.append(row)
        for shift in shifts:
            per_frame.append({"run": run_dir.name, "arm": row["arm"], "seed": row["seed"], **shift.as_row()})
        logger.info(
            "%s: shift %+.4f (sd %.4f), %.1f%% of pixels moved, dark shift %s over %d frame(s)",
            row["arm"],
            row["shift_mean"],
            row["shift_sd"],
            100.0 * row["moved_mean"],
            "n/a" if row.get("dark_shift_mean") is None else f"{row['dark_shift_mean']:+.4f}",
            row["frames"],
        )

    if not rows:
        logger.error("no arm produced a row; nothing was written")
        finish_run(context, {"error": "no rows"}, ok=False)
        return 2

    import pandas as pd

    frame = pd.DataFrame(rows)
    write_frame_csv(frame, context.run_dir / "pixel_summary.csv")
    write_frame_csv(pd.DataFrame(per_frame), context.run_dir / "pixel_summary_frames.csv")
    write_text(
        context.run_dir / "pixel_summary.md",
        _rows_markdown(rows, args.threshold, args.dark_cut),
    )
    write_json(
        context.run_dir / "pixel_summary.json",
        {
            "stage": "pixel-summary",
            "runs_root": str(runs_root),
            "split": cfg.baseline.split,
            "frames_measured": len(paths),
            "threshold": args.threshold,
            "dark_cut": args.dark_cut,
            "checkpoint": args.which,
            "device": device,
            "rows": rows,
        },
    )
    finish_run(context, {"arms": len(rows), "frames": len(paths)})
    logger.info("pixel summary written to %s", context.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
