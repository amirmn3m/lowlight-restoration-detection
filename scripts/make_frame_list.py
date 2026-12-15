#!/usr/bin/env python
"""Write the frames a Stage 3 run measured, one list per row, each frame with its sha256.

A Stage 3 row records how many frames it measured, whether the split's membership was
checked, and one combined ``frames_sha256`` over the whole split. A reader can therefore
confirm the count and the digest of the tree, but not the thing they usually want: whether
the frame they care about was in the set, and how one run's membership differs from another's.

This writes that list out, from an existing run directory, without re-running anything:

* one CSV per row, sorted by frame name, so two runs' lists for the same row diff directly;
* a combined CSV with a ``row`` column, so a diff over it shows a frame missing from one arm;
* ``frames.json``, which says for each row how many frames it measured, how many the split
  holds, whether those agree, the row's own list digest, and the combined ``frames_sha256``
  the run recorded, so the two can be compared rather than trusted.

A frame the cache holds but the split does not stops the run rather than being dropped: a
list that quietly lost a frame would be a list a reader cannot use to check membership.

Examples
--------
    python scripts/make_frame_list.py --stage3-run outputs/runs/<stamp>_stage3
    python scripts/make_frame_list.py            # the newest run with per_image.json
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.logging_utils import write_frame_csv, write_json  # noqa: E402
from src.stage3 import (  # noqa: E402
    PerImageCacheError,
    frame_manifest,
    load_per_image_index,
    newest_stage3_run,
    read_row_records,
)

#: Columns of every frame list, in the order they are written.
COLUMNS = ("frame", "file", "index", "sha256", "bytes")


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


def list_digest(rows: list[dict]) -> str:
    """One digest over a row's frame list, so two lists compare by one value.

    Built from the frame name and its sha256 in name order: it changes when a frame joins,
    leaves or changes, and not when the measurement order does.
    """
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["frame"]):
        digest.update(f"{row['frame']}:{row['sha256']}\n".encode())
    return digest.hexdigest()


def row_slug(entry: dict) -> str:
    """A readable file name for one row's list: detector, arm and seed, made path-safe."""
    parts = [entry.get("detector"), entry.get("preprocessing"), f"seed{entry.get('seed')}"]
    name = "__".join(str(part) for part in parts if part is not None)
    safe = "".join(
        character if (character.isalnum() or character in "._-") else "-" for character in name
    )
    return safe.strip("-")


def rows_for_row(label: str, records, by_stem: dict) -> tuple[list[dict], list[str]]:
    """One list entry per measured frame, and the frame ids the split does not hold.

    Args:
        label: The row's label, for the error message.
        records: The row's cached records, in the order the measurement used.
        by_stem: The split's manifest entries keyed by file stem.

    Returns:
        ``(rows, missing)`` where ``rows`` is sorted by frame name and ``missing`` names the
        measured frames that are not in the split, which is a refusal.
    """
    rows: list[dict] = []
    missing: list[str] = []
    for position, record in enumerate(records):
        frame = str(record.image_id)
        entry = by_stem.get(frame)
        if entry is None:
            missing.append(frame)
            continue
        rows.append(
            {
                "frame": frame,
                "file": entry["frame"],
                "index": position,
                "sha256": entry["sha256"],
                "bytes": int(entry["bytes"]),
            }
        )
    return sorted(rows, key=lambda item: item["frame"]), missing


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "frame_list")
    logger = context.logger

    run_dir = Path(args.stage3_run) if args.stage3_run else newest_stage3_run(cfg.outputs.runs_root)
    if run_dir is None or not run_dir.is_dir():
        logger.error(
            "no Stage 3 run with per_image.json under %s. This list is read from the per-image "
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
        logger.error("%s records no rows, so there are no measured frames to list", run_dir)
        finish_run(context, {"error": "no rows"}, ok=False)
        return 2

    images_dir = cfg.paths.exdark_coco / "images" / cfg.baseline.split
    if not images_dir.is_dir():
        logger.error(
            "the COCO-space %s split is not on this machine (%s), so a measured frame cannot be "
            "matched to a file. Run scripts/convert_labels.py, or point --stage3-run at a run "
            "whose split is here.",
            cfg.baseline.split,
            images_dir,
        )
        finish_run(context, {"error": "split missing"}, ok=False)
        return 2
    manifest = frame_manifest(images_dir, cfg, logger)
    by_stem = {Path(entry["frame"]).stem: entry for entry in manifest["frames"]}

    combined: list[dict] = []
    summaries: list[dict] = []
    lists_dir = context.run_dir / "frames"
    for entry in entries:
        try:
            label, records = read_row_records(entry, cfg.project_root)
        except PerImageCacheError as refusal:
            logger.error("%s", refusal)
            finish_run(context, {"error": str(refusal)}, ok=False)
            return 2
        rows, missing = rows_for_row(label, records, by_stem)
        if missing:
            logger.error(
                "%s measured %d frame(s) the %s split does not hold (%s). Nothing is written: a "
                "list that dropped them would say the row was measured on fewer frames than it "
                "was. The split and the run were made from different trees.",
                label,
                len(missing),
                cfg.baseline.split,
                ", ".join(missing[:5]),
            )
            finish_run(context, {"error": f"frames not in the split for {label}"}, ok=False)
            return 2
        measured = {row["frame"] for row in rows}
        unmeasured = sorted(stem for stem in by_stem if stem not in measured)
        list_path = lists_dir / f"{row_slug(entry)}.csv"
        list_path.parent.mkdir(parents=True, exist_ok=True)
        write_frame_csv(pd.DataFrame(rows, columns=list(COLUMNS)), list_path)
        for row in rows:
            combined.append({"row": label, **row})
        summaries.append(
            {
                "row": label,
                "detector": entry.get("detector"),
                "preprocessing": entry.get("preprocessing"),
                "seed": entry.get("seed"),
                "kind": entry.get("kind"),
                "frames_measured": len(rows),
                "frames_in_split": len(by_stem),
                "recorded_images": int(entry.get("images") or 0),
                "count_matches_record": int(entry.get("images") or 0) == len(rows),
                "subset_of_split": bool(unmeasured),
                "unmeasured_frames": len(unmeasured),
                "list_sha256": list_digest(rows),
                "list": str(list_path),
            }
        )
        logger.info(
            "%s: %d frame(s) listed, %d of %d in the split measured",
            label,
            len(rows),
            len(rows),
            len(by_stem),
        )

    combined_csv = write_frame_csv(
        pd.DataFrame(combined, columns=["row", *COLUMNS]), context.run_dir / "frames.csv"
    )
    summary = {
        "stage3_run": str(run_dir),
        "split": str(cfg.baseline.split),
        "images_dir": str(images_dir),
        # The run's own combined digest over the whole split, kept beside the per-frame list so
        # the two can be compared rather than either being taken on trust.
        "frames_sha256": manifest["frames_sha256"],
        "frames_in_split": manifest["count"],
        "rows": summaries,
        "csv": str(combined_csv),
    }
    write_json(context.run_dir / "frames.json", summary)
    logger.info("frame list: %d row(s) over %d frame(s) -> %s", len(summaries), len(by_stem), combined_csv)
    finish_run(context, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
