#!/usr/bin/env python
"""Write the per-image scores behind a Stage 3 run as one table a reader can re-analyse.

Every comparison in ``stats.md`` is paired on images or on training runs, and the numbers it
prints are means and intervals over units that existed only in memory. This writes those
units out: one row per frame, detector, arm, seed and class, with the per-image AP the
report's own functions compute, the ground-truth and detection counts behind it, and the
frame's brightness and area so the size and brightness strata can be rebuilt. A reader with a
spreadsheet can then recompute an interval instead of taking ours.

It reads an existing run directory - ``per_image.json`` and the chunks it points at - and
never re-runs anything, so it can be run on a finished grid.

The scoring is not reimplemented here: ``src.stats.per_image_scores`` and
``src.metrics.match_predictions``/``score_dataset`` are the functions the paired tests use, so
this table and those tests cannot disagree about what a frame scored. A row whose cache is
missing, unreadable, or holds a different number of frames than the row measured stops the
run rather than shortening the table: a shorter table is the one failure that matters,
because a reader would recompute an interval over a sample nobody chose.

Examples
--------
    python scripts/make_per_image_table.py --stage3-run outputs/runs/<stamp>_stage3
    python scripts/make_per_image_table.py            # the newest run with per_image.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.constants import EXDARK_TO_COCO_ID  # noqa: E402
from src.logging_utils import write_frame_csv, write_json  # noqa: E402
from src.metrics import COCO_IOU_THRESHOLDS, match_predictions, score_dataset  # noqa: E402
from src.stage3 import (  # noqa: E402
    load_per_image_index,
    newest_stage3_run,
    read_cached_records,
    recorded_cache,
)
from src.stats import per_image_scores  # noqa: E402

#: The class ids every row is scored in, the same set the report scores.
CLASSES: tuple[int, ...] = tuple(sorted(set(EXDARK_TO_COCO_ID.values())))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.add_argument(
        "--stage3-run",
        default=None,
        help="the Stage 3 run to read (default: the newest with per_image.json)",
    )
    return parser.parse_args(argv)


def rows_for_frame(record, entry: dict, frame_scores: dict) -> list[dict]:
    """One row per class this frame holds ground truth for, from the report's own matcher."""
    match = match_predictions([record], list(CLASSES), list(COCO_IOU_THRESHOLDS))
    scored = score_dataset(match)
    by_id = {coco_id: name for name, coco_id in EXDARK_TO_COCO_ID.items()}
    rows: list[dict] = []
    for coco_id in sorted(match.classes):
        ground_truth = int(match.n_ground_truth.get(coco_id, 0) or 0)
        if ground_truth == 0:
            continue
        # A ground-truth box is matched by at most one detection, so the distinct matched
        # indices are the objects this frame found.
        matched_indices = {int(value) for value in match.matched_gt.get(coco_id, np.zeros(0)) if value >= 0}
        ap50, ap95 = scored.get(coco_id, (float("nan"), float("nan")))
        rows.append(
            {
                "frame": record.image_id,
                "detector": entry.get("detector"),
                "arm": entry.get("preprocessing"),
                "seed": int(entry["seed"]) if entry.get("seed") is not None else "",
                "class": by_id.get(coco_id, str(coco_id)),
                "coco_id": int(coco_id),
                "ap50": float(ap50),
                "ap50_95": float(ap95),
                "ground_truth": ground_truth,
                "detections": int(len(match.image_index.get(coco_id, np.zeros(0)))),
                "matched": len(matched_indices),
                "missed": ground_truth - len(matched_indices),
                "brightness": float(record.brightness),
                "image_area": float(record.image_area),
                # The frame's own mAP over the classes it holds, the number the paired tests
                # pair on: src.stats.per_image_scores, not a second implementation.
                "frame_map50": float(frame_scores["map50"][0]),
                "frame_map50_95": float(frame_scores["map50_95"][0]),
            }
        )
    return rows


def duplicate_frames(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The rows whose frame appears more than once under the same arm and class.

    Two chunks that both hold one frame would put it in the table twice, and every interval a
    reader recomputes from the CSV would then count it twice with nothing in the file saying
    so. Returns up to five offending keys, empty when the table is clean.
    """
    keys = ["detector", "arm", "seed", "frame", "coco_id"]
    if frame.empty:
        return []
    repeated = frame.duplicated(subset=keys, keep=False)
    if not bool(repeated.any()):
        return []
    return frame.loc[repeated, keys].drop_duplicates().head(5).to_dict("records")


class _Refused(Exception):
    """The run cannot be turned into a table, and the message says why.

    Every way a cache can be absent, short or unreadable raises this and ends in the same
    place: one sentence in the log, no CSV, exit 2. Before, two of the six shapes were named
    and the rest came out as tracebacks - a reader on a damaged run is exactly the person who
    needs the sentence.
    """


def _records_for(entry: dict[str, Any], project_root: Path) -> tuple[str, list[Any]]:
    """The cached frames of one recorded row, or a refusal naming the row.

    Raises:
        _Refused: when the row records no cache, the cache is not there, a chunk in it cannot
            be read, or the frames it holds are fewer than the row measured.
    """
    label = f"{entry.get('detector')}/{entry.get('preprocessing')}/seed{entry.get('seed')}"
    try:
        cache = recorded_cache(entry, project_root)
    except KeyError:
        raise _Refused(
            f"the per-image record for {label} names no cache, so its frames cannot be found. "
            "Nothing is written: a table that silently lost frames is worse than no table."
        ) from None
    if not cache.is_dir():
        raise _Refused(
            f"the per-image records for {label} are not there ({cache}). This table is every "
            "frame of the run or nothing: a table missing frames would let a reader recompute "
            "an interval over a sample nobody chose. Restore that row's cache, or point "
            "--stage3-run at a run whose cache is intact."
        )
    try:
        records = read_cached_records(cache)
    except (OSError, ValueError) as exc:
        raise _Refused(
            f"the cached records for {label} cannot be read ({cache}): {exc}. Nothing is "
            "written, because a table built from the chunks that did read would be short and "
            "would not say so."
        ) from exc
    expected = int(entry.get("images") or 0)
    if expected and len(records) != expected:
        raise _Refused(
            f"{cache} holds {len(records)} frame(s) but the row measured {expected}. Nothing is "
            "written: a table that silently lost frames is worse than no table."
        )
    return label, records


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "per_image_table")
    logger = context.logger

    run_dir = Path(args.stage3_run) if args.stage3_run else newest_stage3_run(cfg.outputs.runs_root)
    if run_dir is None or not run_dir.is_dir():
        logger.error(
            "no Stage 3 run with per_image.json under %s. This table is read from the per-image "
            "records a Stage 3 run writes, so there is nothing to rebuild it from until the grid "
            "has run.",
            cfg.outputs.runs_root,
        )
        finish_run(context, {"error": "no Stage 3 run"}, ok=False)
        return 2

    try:
        index = load_per_image_index(run_dir)
    except (OSError, ValueError) as exc:
        logger.error(
            "%s holds a per_image.json that cannot be read (%s). Nothing is written: the rows it "
            "records are the only account of which frames were measured.",
            run_dir,
            exc,
        )
        finish_run(context, {"error": "unreadable per_image.json"}, ok=False)
        return 2
    entries = [entry for entry in index.get("rows") or [] if isinstance(entry, dict)]
    if not entries:
        logger.error("%s records no rows, so there is no per-image data to write", run_dir)
        finish_run(context, {"error": "no rows"}, ok=False)
        return 2

    rows: list[dict] = []
    frames_per_arm: dict[str, int] = {}
    for entry in entries:
        try:
            label, records = _records_for(entry, cfg.project_root)
        except _Refused as refusal:
            logger.error("%s", refusal)
            finish_run(context, {"error": str(refusal)}, ok=False)
            return 2
        scores = per_image_scores(records, classes=list(CLASSES))
        for position, record in enumerate(records):
            frame_scores = {
                "map50": scores["map50"][position : position + 1],
                "map50_95": scores["map50_95"][position : position + 1],
            }
            rows.extend(rows_for_frame(record, entry, frame_scores))
        frames_per_arm[label] = len(records)
        logger.info("%s: %d frame(s) scored", label, len(records))

    if not rows:
        logger.error(
            "no frame in %s holds a ground-truth object in the scored classes, so the table would "
            "be empty rather than short",
            run_dir,
        )
        finish_run(context, {"error": "no scorable frames"}, ok=False)
        return 2

    frame = pd.DataFrame(rows)
    repeated = duplicate_frames(frame)
    if repeated:
        logger.error(
            "the cached records hold the same frame more than once, so the table would count it "
            "twice: %s. Nothing is written. Delete the affected row's cache and re-run it.",
            repeated,
        )
        finish_run(context, {"error": "duplicate frames"}, ok=False)
        return 2
    frame = frame.sort_values(["detector", "arm", "seed", "frame", "coco_id"])
    csv_path = write_frame_csv(frame, context.run_dir / "per_image_scores.csv")
    summary = {
        "stage3_run": str(run_dir),
        "rows": int(len(frame)),
        "frames_per_arm": frames_per_arm,
        "classes": sorted(frame["class"].unique().tolist()),
        "csv": str(csv_path),
        "scored_with": "src.stats.per_image_scores and src.metrics.match_predictions/score_dataset",
    }
    write_json(context.run_dir / "per_image_scores.json", summary)
    logger.info(
        "per-image table: %d row(s) over %d arm(s) -> %s", len(frame), len(frames_per_arm), csv_path
    )
    finish_run(context, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
