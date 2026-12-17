#!/usr/bin/env python
"""Collect the frames that show the story, for a live demo.

The app can show any frame, but a demo needs a short list chosen for what it
demonstrates: the frames where restoration cost the most objects, the frames where
it gained objects back, and the frames it left alone. This script reads the
failure-case table a Stage 3 run already wrote (``failure_cases_all.csv``), picks
those frames, copies them into ``demo/images/`` and writes ``demo/demo_set.json``
with one line per frame saying why it is in the set and what each arm did on it.

It measures nothing: every count comes from the table, which came from the run.
The images are copied for the demo and are not redistributed with the repository -
ExDark permits scholarly publication of results, not redistribution of the
photographs, so ``demo/images/`` is git-ignored and the JSON is the record.

Examples:
    python scripts/make_demo_set.py
    python scripts/make_demo_set.py --failure-cases outputs/runs/<stamp>_failure_cases/failure_cases_all.csv
    python scripts/make_demo_set.py --count 6 --out demo
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUT = ROOT / "demo"
#: Extensions the converted ExDark tree can carry. The release mixes cases.
IMAGE_SUFFIXES = (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--failure-cases",
        type=Path,
        default=None,
        help="the failure_cases_all.csv of a Stage 3 run (default: the newest under outputs/runs)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="demo folder (default: demo)")
    parser.add_argument("--count", type=int, default=8, help="how many frames to pick (default: 8)")
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=None,
        help="where the converted test frames are, when the table's paths are from another machine",
    )
    return parser.parse_args(argv)


def newest_failure_table(root: Path) -> Path | None:
    """The newest ``*_failure_cases/failure_cases_all.csv`` under the runs root."""
    if not root.is_dir():
        return None
    candidates = sorted(root.glob("*_failure_cases/failure_cases_all.csv"), reverse=True)
    return candidates[0] if candidates else None


def read_rows(path: Path) -> list[dict[str, Any]]:
    """The table, with the numeric columns as numbers."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} holds no rows")
    for row in rows:
        for key in ("gt_instances", "baseline_matched", "restored_matched", "lost", "gained", "net"):
            row[key] = int(float(row.get(key) or 0))
        for key in ("delta_ap50", "brightness"):
            value = row.get(key)
            row[key] = float(value) if value not in (None, "") else None
    return rows


def find_frame(row: dict[str, Any], frames_root: Path | None) -> Path | None:
    """The frame on this machine: the recorded path first, then the converted tree by stem."""
    recorded = Path(str(row.get("frame_path") or ""))
    if recorded.is_file():
        return recorded
    if frames_root is None or not frames_root.is_dir():
        return None
    for suffix in IMAGE_SUFFIXES:
        candidate = frames_root / f"{row['image_id']}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def pick(rows: list[dict[str, Any]], count: int) -> list[tuple[str, str]]:
    """The frames to show, as ``(image_id, why)``, worst first, then gains, then unchanged.

    One frame per arm per category, so the set covers all three families instead of
    eight views of the GAN, and a frame is never listed twice.
    """
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_arm.setdefault(str(row["arm"]), []).append(row)

    chosen: list[tuple[str, str]] = []
    seen: set[str] = set()

    def take(row: dict[str, Any], why: str) -> None:
        image_id = str(row["image_id"])
        if image_id in seen or len(chosen) >= count:
            return
        seen.add(image_id)
        chosen.append((image_id, why))

    for arm, arm_rows in sorted(by_arm.items()):
        worst = max(arm_rows, key=lambda row: (row["lost"], -(row["delta_ap50"] or 0.0)))
        if worst["lost"] > 0:
            take(worst, f"{arm} lost the most objects on this frame ({worst['lost']} lost)")
    for arm, arm_rows in sorted(by_arm.items()):
        best = max(arm_rows, key=lambda row: (row["gained"], -(row["delta_ap50"] or 0.0)))
        if best["gained"] > 0:
            take(best, f"{arm} gained objects back on this frame ({best['gained']} gained)")
    for arm, arm_rows in sorted(by_arm.items()):
        steady = [row for row in arm_rows if row["lost"] == 0 and row["gained"] == 0]
        if steady:
            take(max(steady, key=lambda row: row["gt_instances"]),
                 f"{arm} left every matched object alone here")
    for arm, arm_rows in sorted(by_arm.items()):
        for row in sorted(arm_rows, key=lambda item: -(item["gt_instances"])):
            take(row, f"busy frame, {row['gt_instances']} annotated objects")
    return chosen


def main(argv: list[str] | None = None) -> int:
    """Build the demo folder and print what went into it."""
    args = parse_args(argv)
    table = args.failure_cases or newest_failure_table(ROOT / "outputs" / "runs")
    if table is None or not Path(table).is_file():
        print(
            "no failure-case table found. Produce one first:\n"
            "  python scripts/find_failure_cases.py --stage3-run outputs/runs/<stamp>_stage3\n"
            "then run this script again.",
            file=sys.stderr,
        )
        return 2
    rows = read_rows(Path(table))
    frames_root = args.frames_root or (ROOT / "data" / "processed" / "exdark_yolo" / "images" / "test")
    picks = pick(rows, max(int(args.count), 1))

    out = Path(args.out)
    images_dir = out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    missing: list[str] = []
    for image_id, why in picks:
        arms = [row for row in rows if str(row["image_id"]) == image_id]
        frame = find_frame(arms[0], Path(frames_root))
        copied = None
        if frame is not None:
            copied = images_dir / f"{image_id}{frame.suffix}"
            shutil.copyfile(frame, copied)
        else:
            missing.append(image_id)
        entries.append(
            {
                "image_id": image_id,
                "why": why,
                "file": str(copied.relative_to(out)) if copied is not None else None,
                "arms": [
                    {
                        "arm": row["arm"],
                        "annotated": row["gt_instances"],
                        "matched_on_raw": row["baseline_matched"],
                        "matched_on_arm": row["restored_matched"],
                        "lost": row["lost"],
                        "gained": row["gained"],
                        "net": row["net"],
                        "delta_ap50": row["delta_ap50"],
                    }
                    for row in sorted(arms, key=lambda item: str(item["arm"]))
                ],
            }
        )

    document = {
        "source": str(Path(table)),
        "frames": len(entries),
        "images_copied": len(entries) - len(missing),
        "missing_frames": missing,
        "entries": entries,
    }
    (out / "demo_set.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"{len(entries)} frames from {table}; {len(entries) - len(missing)} images copied to {images_dir}")
    if missing:
        print(f"{len(missing)} frames were not on this machine: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
