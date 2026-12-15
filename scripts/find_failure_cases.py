#!/usr/bin/env python
"""The frames where restoration loses detections the unenhanced frame found.

A null result that only prints a number is a weak paper. This script finds the opposite
tail of the same measurement: for every restoration arm, the frames on which it found
fewer of the annotated objects than the raw frame did, ranked by how many it lost, with
the path to each frame so a figure can be drawn from the table.

What a "lost detection" is, exactly
    The number of annotated objects the detector matched at IoU 0.5 on the raw frame minus
    the number it matched on the restored frame, both scored by the same matcher the mAP
    uses (:func:`src.metrics.match_predictions`). It is a count of objects, not of boxes:
    a restorer that moves a box slightly still matches the object, and one that erases it
    does not. Per-image AP@0.5 is reported beside it, because a frame can lose an object
    and still score the same AP when it holds several.

What it writes
    ``failure_cases.csv``      the ranked frames, one row per arm per frame (top N per arm)
    ``failure_cases_all.csv``  every frame that lost at least one object, for any arm
    ``failure_cases.md``       the per-arm summary and the worst ten of each, with paths
    ``failure_cases.json``     the same, machine-readable

The frames are resolved by stem in the converted test split. A row whose frame is not on
disk keeps its image id and says so: the results live in a Drive folder and the dataset
may not be beside them, and a path that is silently empty is worse than a path that is
honestly absent.

Examples:
    python scripts/find_failure_cases.py
    python scripts/find_failure_cases.py --top 10 --baseline none
    python scripts/find_failure_cases.py --stage3-run outputs/runs/<stamp>_stage3 --arm "ae(seed=0)"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.constants import EXDARK_TO_COCO_ID  # noqa: E402
from src.logging_utils import write_json, write_text  # noqa: E402
from src.metrics import match_predictions  # noqa: E402
from src.stage3 import read_cached_records, recorded_cache, require_same_frames  # noqa: E402
from src.stats import per_image_ap  # noqa: E402

#: The IoU the lost-detection count is taken at, the headline threshold of the paper.
IOU = 0.5


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage3.yaml"))
    parser.add_argument(
        "--stage3-run",
        type=Path,
        default=None,
        help="the Stage 3 run to read (default: the newest with per_image.json)",
    )
    parser.add_argument(
        "--baseline",
        default="none",
        help="the arm every restoration row is compared against (default: none, the raw frame)",
    )
    parser.add_argument(
        "--detector", action="append", default=None, help="only this detector (repeatable)"
    )
    parser.add_argument(
        "--arm",
        action="append",
        default=None,
        help="only this row label, e.g. \"ae(seed=0)\" (repeatable; default: every row)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=25,
        help="how many frames per arm go into the ranked table (default 25)",
    )
    return parser.parse_args(argv)


def newest_stage3_run(runs_root: Path) -> Path | None:
    """The newest Stage 3 run directory that carries a per-image index."""
    candidates = [
        path
        for path in sorted(Path(runs_root).glob("*_stage3"))
        if (path / "per_image.json").is_file()
    ]
    return candidates[-1] if candidates else None


def matched_instances(records: Sequence[Any], classes: Sequence[int]) -> np.ndarray:
    """How many annotated objects each frame's detections matched, at IoU 0.5.

    One call per frame, so the count is the same matcher the mAP is computed from and
    not a second implementation of it.
    """
    counts = np.zeros(len(records), dtype=np.int64)
    for position, record in enumerate(records):
        match = match_predictions([record], list(classes), [IOU])
        counts[position] = int(
            sum(int(np.asarray(match.true_positive[cls])[:, 0].sum()) for cls in classes)
        )
    return counts


def frame_index(cfg: Any) -> dict[str, Path]:
    """The converted test split, indexed by file stem, so a row can name its frame.

    ExDark's file names carry mixed extensions (``.jpg``, ``.JPG``, ``.jpeg``), so the
    stem is the only key that resolves them all. An absent tree gives an empty index
    rather than an error: the numbers and the dataset do not always travel together.
    """
    root = Path(cfg.paths.exdark_coco) / "images" / str(cfg.baseline.split)
    if not root.is_dir():
        return {}
    return {path.stem: path for path in sorted(root.iterdir()) if path.is_file()}


def arm_failures(
    label: str,
    detector: str,
    baseline_label: str,
    baseline_records: Sequence[Any],
    records: Sequence[Any],
    *,
    classes: Sequence[int],
    frames: dict[str, Path],
) -> dict[str, Any]:
    """Every frame's lost and gained objects for one arm, ranked worst first."""
    require_same_frames({baseline_label: baseline_records, label: records})
    baseline_matched = matched_instances(baseline_records, classes)
    restored_matched = matched_instances(records, classes)
    baseline_ap = per_image_ap(baseline_records, classes=classes, thresholds=(IOU,))
    restored_ap = per_image_ap(records, classes=classes, thresholds=(IOU,))

    rows: list[dict[str, Any]] = []
    for position, record in enumerate(records):
        net = int(restored_matched[position] - baseline_matched[position])
        # Lost and gained are counts, so neither can be negative; the signed change is `net`.
        # Reporting "gained -333" would be a sign error in a table a reader is meant to
        # check at a glance.
        lost = max(0, -net)
        gained = max(0, net)
        frame = frames.get(str(record.image_id))
        rows.append(
            {
                "arm": label,
                "detector": detector,
                "image_id": str(record.image_id),
                "frame_path": str(frame) if frame is not None else "",
                "frame_on_disk": frame is not None,
                "gt_instances": int(len(record.gt_boxes)),
                "baseline_matched": int(baseline_matched[position]),
                "restored_matched": int(restored_matched[position]),
                "lost": lost,
                "gained": gained,
                "net": net,
                "delta_ap50": float(restored_ap[position] - baseline_ap[position])
                if np.isfinite(restored_ap[position]) and np.isfinite(baseline_ap[position])
                else None,
                "brightness": float(record.brightness),
            }
        )
    rows.sort(key=lambda row: (-row["lost"], row["delta_ap50"] if row["delta_ap50"] is not None else 0.0))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    lost_total = int(sum(row["lost"] for row in rows))
    gained_total = int(sum(row["gained"] for row in rows))
    summary = {
        "arm": label,
        "detector": detector,
        "images": len(rows),
        "images_losing": int(sum(1 for row in rows if row["lost"] > 0)),
        "images_gaining": int(sum(1 for row in rows if row["gained"] > 0)),
        "instances_lost": lost_total,
        "instances_gained": gained_total,
        "instances_net": gained_total - lost_total,
        "worst_image": rows[0]["image_id"] if rows else None,
        "worst_lost": rows[0]["lost"] if rows else 0,
        "mean_delta_ap50": float(
            np.mean([row["delta_ap50"] for row in rows if row["delta_ap50"] is not None])
        )
        if any(row["delta_ap50"] is not None for row in rows)
        else None,
        "frames_missing": int(sum(1 for row in rows if not row["frame_on_disk"])),
    }
    return {"summary": summary, "rows": rows}


def arm_records(
    entry: dict[str, Any], root: Path, label: str, notes: list[str]
) -> list[Any] | None:
    """One row's cached per-image records, or ``None`` with a note saying why there are none.

    The cache directory is resolved against the project root, the rule ``run_stats.py``
    follows: the index records it relative to the root, so opening the record as a plain path
    finds it only from the project root, and from any other directory this table came out
    empty with a note that read like a missing measurement.

    Args:
        entry: One ``per_image.json`` row.
        root: Project root the recorded path is relative to.
        label: How the row is named in a note, such as ``yolo26s/ae(seed=0)``.
        notes: The report's notes, appended to when the records cannot be read.

    Returns:
        The row's records, or ``None`` when the row has no per-image data here.
    """
    try:
        return read_cached_records(recorded_cache(entry, root))
    except FileNotFoundError as exc:
        notes.append(f"{label}: {exc}")
        return None


def failures_markdown(
    summaries: Sequence[dict[str, Any]],
    top: dict[str, list[dict[str, Any]]],
    *,
    run_dir: Path | None,
    baseline_label: str,
    limit: int,
    notes: Sequence[str],
) -> str:
    """The report: what was lost, where, and what the table does not say."""
    lines: list[str] = []
    lines.append("# Frames where restoration loses objects the raw frame found")
    lines.append("")
    lines.append(
        f"An object is counted as lost when the detector matched it at IoU {IOU} on the "
        f"`{baseline_label}` frame and did not match it on the restored frame, using the same "
        "matcher the mAP is computed from. Objects, not boxes: a box that moved still counts, "
        "one that vanished does not."
    )
    lines.append("")
    if run_dir is not None:
        lines.append(f"Read from `{run_dir}`.")
        lines.append("")
    if not summaries:
        lines.append("No arm could be compared, so there is no table.")
        lines.append("")
        for note in notes:
            lines.append(f"* {note}")
        return "\n".join(lines) + "\n"
    lines.append("## Per arm")
    lines.append("")
    lines.append(
        "| arm | frames | frames losing | frames gaining | objects lost | objects gained | "
        "net | mean delta AP@0.5 |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in summaries:
        mean = entry["mean_delta_ap50"]
        lines.append(
            f"| {entry['arm']} | {entry['images']} | {entry['images_losing']} | "
            f"{entry['images_gaining']} | {entry['instances_lost']} | "
            f"{entry['instances_gained']} | {entry['instances_net']:+d} | "
            f"{'-' if mean is None else f'{mean:+.4f}'} |"
        )
    lines.append("")
    lines.append(
        f"## The worst {limit} frames of each arm, and where the frames are"
    )
    lines.append("")
    for label, rows in top.items():
        lines.append(f"### `{label}`")
        lines.append("")
        lines.append(
            "| rank | image | objects lost | objects gained | gt objects | delta AP@0.5 | frame |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in rows:
            delta = row["delta_ap50"]
            frame = row["frame_path"] or "(frame not on disk)"
            lines.append(
                f"| {row['rank']} | `{row['image_id']}` | {row['lost']} | {row['gained']} | "
                f"{row['gt_instances']} | {'-' if delta is None else f'{delta:+.3f}'} | "
                f"{frame} |"
            )
        lines.append("")
    lines.append("## What this table does not say")
    lines.append("")
    lines.append(
        "* **Why the object was lost.** A lost object is consistent with the restorer erasing "
        "it, blurring it, changing its colour, or moving the frame's statistics away from "
        "what the frozen detector was trained on. This table locates the damage; it does not "
        "attribute it. The quality axis (BRISQUE, LPIPS) is the only measurement here that "
        "speaks to the restorer's output, and `scripts/run_stats.py` reports it."
    )
    lines.append(
        "* **That these frames are representative.** They are the tail. The mean over all "
        "frames is in the Stage 4 report, and a paper that showed only this table would be "
        "showing its worst case as if it were its result."
    )
    lines.append(
        "* **That a lost object is a lost detection of interest.** At confidence 0.001 the "
        "detector returns many boxes per frame; an object matched on the raw frame and "
        "unmatched on the restored one is a real change in the ranking, which is what mAP "
        "measures, and not necessarily a box a person would have drawn."
    )
    lines.append("")
    for note in notes:
        lines.append(f"* {note}")
    if notes:
        lines.append("")
    return "\n".join(lines) + "\n"


#: The precision the artifact set prints a measurement at: the data card rounds a luminance to
#: four decimals and the Stage 4 tables round to four, so the CSV carries the number the table
#: beside it carries instead of the full float repr.
DECIMALS = 4


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """One CSV, in the column order the report prints."""
    import csv

    columns = [
        "arm",
        "detector",
        "rank",
        "image_id",
        "frame_path",
        "frame_on_disk",
        "gt_instances",
        "baseline_matched",
        "restored_matched",
        "lost",
        "gained",
        "net",
        "delta_ap50",
        "brightness",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            record = {key: row.get(key, "") for key in columns}
            for key in ("delta_ap50", "brightness"):
                value = record[key]
                if isinstance(value, float):
                    record[key] = round(value, DECIMALS)
            writer.writerow(record)


def main(argv: list[str] | None = None) -> int:
    """Rank the frames, write the table, and return a process exit code."""
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "failure_cases")
    logger = context.logger
    run_dir = args.stage3_run or newest_stage3_run(Path(cfg.outputs.runs_root))
    if run_dir is None or not Path(run_dir).is_dir():
        logger.error(
            "no Stage 3 run with per_image.json under %s. This table is read from the "
            "per-image detections behind the detection table, so it cannot exist before "
            "the grid has run.",
            cfg.outputs.runs_root,
        )
        finish_run(context, {"error": "no Stage 3 run"}, ok=False)
        return 2
    run_dir = Path(run_dir)
    index = json.loads((run_dir / "per_image.json").read_text(encoding="utf-8"))
    entries = list(index.get("rows") or [])
    detectors = sorted({str(entry.get("detector")) for entry in entries})
    if args.detector:
        detectors = [name for name in detectors if name in set(args.detector)]
    classes = list(EXDARK_TO_COCO_ID.values())
    frames = frame_index(cfg)
    if not frames:
        logger.warning(
            "no frames under %s, so the table will carry image ids and no paths. The table is "
            "still correct; only the figure has nothing to open.",
            Path(cfg.paths.exdark_coco) / "images" / str(cfg.baseline.split),
        )

    summaries: list[dict[str, Any]] = []
    top: dict[str, list[dict[str, Any]]] = {}
    everything: list[dict[str, Any]] = []
    notes: list[str] = []
    for detector in detectors:
        mine = [entry for entry in entries if str(entry.get("detector")) == detector]
        reference = [
            entry
            for entry in mine
            if entry.get("kind") == "baseline" and str(entry.get("preprocessing")) == args.baseline
        ]
        if not reference:
            notes.append(
                f"{detector}: no per-image row for the `{args.baseline}` baseline, so nothing "
                "can be compared with it. Re-run Stage 3 without --no-baseline-per-image."
            )
            continue
        baseline_records = arm_records(
            reference[0], cfg.project_root, f"{detector}/{args.baseline}", notes
        )
        if baseline_records is None:
            continue
        wanted = set(args.arm) if args.arm else None
        for entry in mine:
            if entry.get("kind") != "restoration":
                continue
            label = str(entry["preprocessing"])
            if wanted is not None and label not in wanted:
                continue
            records = arm_records(entry, cfg.project_root, f"{detector}/{label}", notes)
            if records is None:
                continue
            try:
                result = arm_failures(
                    label,
                    detector,
                    str(reference[0]["preprocessing"]),
                    baseline_records,
                    records,
                    classes=classes,
                    frames=frames,
                )
            except ValueError as exc:
                notes.append(f"{detector}/{label}: {exc}")
                continue
            summary = result["summary"]
            summaries.append(summary)
            top[label] = result["rows"][: max(int(args.top), 1)]
            everything.extend(row for row in result["rows"] if row["lost"] > 0)
            logger.info(
                "%s | %s: %d of %d frames lose an object, %d objects lost against %d gained, "
                "worst %s (lost %d)",
                detector,
                label,
                summary["images_losing"],
                summary["images"],
                summary["instances_lost"],
                summary["instances_gained"],
                summary["worst_image"],
                summary["worst_lost"],
            )
            del records

    ranked = [row for rows in top.values() for row in rows]
    payload = {
        "stage": "failure_cases",
        "stage3_run": str(run_dir),
        "baseline": args.baseline,
        "iou": IOU,
        "top": int(args.top),
        "arms": summaries,
        "worst": ranked,
        "all_losing": everything,
        "notes": notes,
    }
    write_json(context.run_dir / "failure_cases.json", payload)
    _write_csv(context.run_dir / "failure_cases.csv", ranked)
    _write_csv(context.run_dir / "failure_cases_all.csv", everything)
    write_text(
        context.run_dir / "failure_cases.md",
        failures_markdown(
            summaries,
            top,
            run_dir=run_dir,
            baseline_label=args.baseline,
            limit=int(args.top),
            notes=notes,
        ),
    )
    if not summaries:
        logger.error(
            "no arm could be compared. The notes above name what was missing; the report is "
            "written anyway so the reason travels with the run."
        )
        finish_run(context, {"arms": 0, "notes": notes}, ok=False)
        return 1
    finish_run(
        context,
        {
            "arms": len(summaries),
            "frames_losing": int(sum(entry["images_losing"] for entry in summaries)),
            "stage3_run": str(run_dir),
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
