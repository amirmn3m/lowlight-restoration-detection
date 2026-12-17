#!/usr/bin/env python
"""Write protocol B's per-image records, so Stage 4 can test it frame by frame.

Stage 6 trains one detector per arm and scores it on the test split, but it keeps only the
aggregate tables: the per-image detections are dropped when the row is scored. Stage 3 keeps
them - one cached chunk per ``stage3.chunk_images`` frames plus a ``per_image.json`` index -
and that is what makes ``scripts/run_stats.py`` pair frames instead of seeds. This script runs
that same measurement again for the detectors a Stage 6 run already trained, over the same
frames, and writes the same index and the same chunks into a run directory of its own. Nothing
in the Stage 6 run is modified, and no model is trained: inference only, one pass per arm.

Examples
--------
    # the newest Stage 6 run under outputs/runs, all of its arms
    python scripts/run_stage6_images.py

    # a named run, and the statistics it feeds, once this finishes
    python scripts/run_stage6_images.py --stage6-run outputs/runs/20261216-202422_stage6
    python scripts/run_stats.py --stage3-run outputs/runs/<the run this printed>

    # the first 50 frames only, to see the plumbing work before the full pass
    python scripts/run_stage6_images.py --limit 50

The pass is resumable: a chunk that exists is never recomputed, and a finished arm is reused
whole, so an interrupted session continues where it stopped. ``--force`` measures every arm
again from the first chunk.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.evaluate import build_ground_truth  # noqa: E402
from src.logging_utils import write_frame_csv, write_json, write_text  # noqa: E402
from src.paths import record_path  # noqa: E402
from src.runtime import resolve_device, seed_everything  # noqa: E402
from src.stage3 import frames_sha256, ground_truth_sha256, slice_ground_truth  # noqa: E402
from src.stage6_images import (  # noqa: E402
    arm_cache_dir,
    arm_entries,
    arm_fingerprint,
    cached_row,
    index,
    measure_arm,
    newest_stage6_run,
    row_frame,
    run_notes,
    spec_by_name,
    table_markdown,
    table_rows,
    trained_arms,
    write_row,
)

#: The run directory's stage name: protocol B, per image. Registered in ``src/runs.py`` as a
#: run type of its own, so a pass in progress is reported as partial rather than as a Stage 6
#: run that lost its table.
STAGE = "stage6b"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage6.yaml"))
    parser.add_argument(
        "--stage6-run",
        type=Path,
        default=None,
        metavar="RUN_DIR",
        help=(
            "the Stage 6 run whose trained detectors are re-measured (default: the newest "
            "finished one under outputs/runs)"
        ),
    )
    parser.add_argument("--device", default=None, help="cuda, cuda:0 or cpu")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help=(
            "measure the first N test frames only. Every row and the index are marked as a "
            "subset, so a smoke pass cannot be read as a result"
        ),
    )
    parser.add_argument(
        "--chunk-images",
        type=int,
        default=None,
        help="images per cached chunk (default: stage3.chunk_images, 512)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-measure arms that already finished in this run directory",
    )
    return parser.parse_args(argv)


def describe_device(device: Any, logger: Any) -> str:
    """One line naming the device the pass will run on, and failing loudly without CUDA.

    :func:`src.runtime.resolve_device` refuses a CUDA request when torch cannot see a GPU, so
    the failure happens before any frame is read. This adds the name of the card, because
    "cuda:0" is not a device a reader can check a timing against.
    """
    if device.type != "cuda":
        logger.warning(
            "device: %s - the CPU. Every number is still correct and the pass takes roughly "
            "20-40x longer than on the RTX 3060.",
            device,
        )
        return f"{device} (cpu, {torch.get_num_threads()} threads)"
    index = device.index or 0
    name = torch.cuda.get_device_name(index)
    total = torch.cuda.get_device_properties(index).total_memory / 1024**3
    line = f"{device} ({name}, {total:.1f} GB, CUDA {torch.version.cuda})"
    logger.info("device: %s", line)
    return line


def main(argv: Sequence[str] | None = None) -> int:
    """Re-measure every trained detector of one Stage 6 run, and write the per-image index."""
    args = parse_args(argv)
    overrides = list(args.override)
    if args.device is not None:
        overrides.append(f"device={args.device}")
    cfg = read_config(_with_overrides(args, overrides))

    context = start_run(cfg, STAGE)
    logger = context.logger
    run_dir = context.run_dir
    device = resolve_device(cfg.device, logger)
    print(f"device: {describe_device(device, logger)}")
    seed_everything(int(cfg.seed))

    source_run = args.stage6_run or newest_stage6_run(cfg.outputs.runs_root)
    if source_run is None:
        logger.error(
            "no Stage 6 run with a trained detector under %s. Train one first "
            "(python scripts/run_stage6.py); without it there is nothing to re-measure.",
            cfg.outputs.runs_root,
        )
        finish_run(context, {"error": "no Stage 6 run"}, ok=False)
        return 2
    source_run = Path(source_run)
    if not source_run.is_dir():
        logger.error("--stage6-run %s is not a directory", source_run)
        finish_run(context, {"error": "missing Stage 6 run"}, ok=False)
        return 2
    logger.info("re-measuring the trained detectors of %s", source_run)
    print(f"source run: {source_run}")

    arms = trained_arms(source_run, cfg, logger)
    gt = build_ground_truth(cfg, logger)
    subset = False
    if args.limit:
        if args.limit < 1:
            logger.error("--limit must be at least 1, got %d", args.limit)
            finish_run(context, {"error": "bad --limit"}, ok=False)
            return 2
        gt = slice_ground_truth(gt, 0, int(args.limit))
        subset = True
        logger.warning(
            "--limit %d: this pass measures the first %d test frames, not the split. Its rows "
            "are marked as a subset and no number in them is a result.",
            args.limit,
            len(gt.image_paths),
        )
    chunk_images = int(args.chunk_images or cfg.stage3.chunk_images)
    gt_sha256 = ground_truth_sha256(gt)
    frames = frames_sha256(gt, cfg, logger)

    print(f"writing to: {run_dir}")
    print(f"row caches: {Path(cfg.outputs.runs_root).parent / 'cache' / 'stage6b' / source_run.name}")
    print(f"{len(arms)} arm(s) x {len(gt.image_paths)} frame(s), chunk {chunk_images}")
    logger.info(
        "%d arm(s) over %d frame(s), %d image(s) per chunk",
        len(arms),
        len(gt.image_paths),
        chunk_images,
    )

    rows: list[dict[str, Any]] = []
    frame_tables: list[Any] = []
    strata_tables: list[Any] = []
    started = time.perf_counter()
    for position, arm in enumerate(arms, start=1):
        row_dir = arm_cache_dir(cfg, source_run, arm, limit=int(args.limit or 0))
        fingerprint = arm_fingerprint(
            cfg, spec_by_name(cfg, arm.detector), arm, chunk_images,
            gt_sha256=gt_sha256,
            frames=frames,
        )
        logger.info("=" * 78)
        logger.info("arm %d/%d: %s (%s)", position, len(arms), arm.label, arm.kind)
        logger.info("=" * 78)
        print(f"[{position}/{len(arms)}] {arm.label}: {row_dir}")
        row = None
        if cfg.stage3.resume and not args.force:
            row = cached_row(row_dir / "row.json", fingerprint, len(gt.image_paths))
            if row is not None:
                logger.info("arm %s: reusing the row already in %s", arm.label, row_dir)
        if row is None:
            result, row = measure_arm(
                arm,
                cfg,
                gt,
                str(device),
                row_dir,
                logger,
                chunk_images=chunk_images,
                fingerprint=fingerprint,
                resume=bool(cfg.stage3.resume) and not args.force,
                subset=subset,
                stage6_run=source_run,
            )
            write_row(result, row, row_dir)
        logger.info(
            "arm %s: mAP@0.5 %.4f [%.4f, %.4f], mAP@0.5:0.95 %.4f over %d frames",
            arm.label,
            row["map50"],
            row["map50_ci"][0],
            row["map50_ci"][1],
            row["map50_95"],
            row["images"],
        )
        print(
            f"    mAP@0.5 {row['map50']:.4f}, mAP@0.5:0.95 {row['map50_95']:.4f}, "
            f"{row['images']} frames"
        )
        rows.append(row)
        frame_tables.append(row_frame(row, cfg.project_root))
        strata_path = Path(row_dir) / "results_strata.csv"
        if strata_path.is_file():
            strata_tables.append(pd.read_csv(strata_path))

    results_csv = run_dir / "results.csv"
    write_frame_csv(pd.concat(frame_tables, ignore_index=True), results_csv)
    if strata_tables:
        write_frame_csv(pd.concat(strata_tables, ignore_index=True), run_dir / "results_strata.csv")

    entries = arm_entries(rows, cfg)
    write_json(run_dir / "per_image.json", index(entries))
    # The row records, under the name scripts/run_stats.py reads them by. It is written by this
    # pass and says so: a reader who finds it here must not conclude that Stage 3 measured
    # these rows. Without it run_stats falls back to each row's own row.json and cannot tell
    # that the frames are a prefix of the split.
    write_json(
        run_dir / "stage3.json",
        {
            "stage": STAGE,
            "protocol": "B",
            "note": (
                "these are protocol B's rows, re-measured from a Stage 6 run's trained "
                "detectors; scripts/run_stats.py reads its row records from this name"
            ),
            "source_run": record_path(source_run, cfg.project_root),
            "subset": bool(subset),
            "rows": rows,
        },
    )

    table = table_rows(rows)
    notes = run_notes(rows, source_run=source_run, subset=subset)
    write_frame_csv(table, run_dir / "stage6b_table.csv")
    write_text(run_dir / "stage6b_table.md", table_markdown(table, notes=notes))

    summary = {
        "stage": STAGE,
        "protocol": "B",
        "source_run": record_path(source_run, cfg.project_root),
        "arms": [arm.label for arm in arms],
        "rows": len(rows),
        "images": len(gt.image_paths),
        "chunk_images": chunk_images,
        "subset": bool(subset),
        "seconds": round(time.perf_counter() - started, 1),
        "per_image": record_path(run_dir / "per_image.json", cfg.project_root),
        "results": [
            {
                "arm": row.get("preprocessing"),
                "kind": row.get("arm_kind"),
                "map50": row.get("map50"),
                "map50_95": row.get("map50_95"),
                "images": row.get("images"),
                "stage6_map50": row.get("map50_source"),
            }
            for row in rows
        ],
    }
    write_json(run_dir / "stage6b.json", summary)
    finish_run(context, summary)

    print()
    print(table_markdown(table, notes=notes))
    print(f"per-image records: {run_dir / 'per_image.json'}")
    print("statistics for these rows:")
    print(f"  python scripts/run_stats.py --stage3-run {run_dir}")
    return 0


def _with_overrides(args: argparse.Namespace, overrides: list[str]) -> argparse.Namespace:
    """A copy of the arguments carrying the effective override list."""
    clone = argparse.Namespace(**vars(args))
    clone.override = overrides
    return clone


if __name__ == "__main__":  # pragma: no cover - entry point
    raise SystemExit(main())
