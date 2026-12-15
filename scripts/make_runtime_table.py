#!/usr/bin/env python
"""What the grid cost: wall clock and GPU hours per run, read from each run's own metadata.

A paper that states its compute has to state it from a record, not from memory. Every run
directory this project writes holds a ``metadata.json`` with its start and finish, the
device it asked for, the GPU it found and the outcome, and the training and measurement
stages hold their own per-epoch and per-frame timings beside it. This script reads those
files and writes the table, so the numbers are the runs' own and a reader can go back to
the run they came from.

What it reads, and what it will not invent
    * ``metadata.json``: ``started_at``, ``finished_at``, ``duration_seconds``, ``ok``,
      ``command``, ``config_file``, the requested device, the GPU name and VRAM, the
      torch version.
    * ``results.json``/``row.json``/``stats.json``: the device a run *actually* used where
      the run recorded one, and the count of rows it produced. A run whose device is only
      known from its request is marked as such rather than reported as a GPU run.
    * ``history.json`` (Stage 2): epochs and the seconds per epoch, so the training time is
      separable from the rest of the run.
    * A run with no ``metadata.json``, or one that never finished, is listed with what is
      missing and is not counted in the totals. A missing duration is not zero.

What "GPU hours" means here, stated plainly
    A run's wall clock while its device was a GPU. It is not utilisation-weighted: a run
    that spent half its time waiting on the disk counts all of it as GPU time. That is the
    honest reading of a run directory, and the report says so, because the alternative is
    an estimate of utilisation this project never recorded.

Examples:
    python scripts/make_runtime_table.py
    python scripts/make_runtime_table.py --runs-root "/content/drive/My Drive/<your results folder>"
    python scripts/make_runtime_table.py --stage stage2-ae --stage stage3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.logging_utils import write_frame_csv, write_json, write_text  # noqa: E402

#: The order stages are listed in, so the table reads like the pipeline.
STAGE_ORDER = (
    "download",
    "verify",
    "convert",
    "datacard",
    "manifest",
    "baseline",
    "benchmark",
    "detection_grid",
    "stage2",
    "stage2-test",
    "stage3",
    "stage4",
    "stage3-grid",
    "capacity",
    "mde",
    "failure_cases",
    "runtime",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="where the run directories are (default: outputs.runs_root from the config)",
    )
    parser.add_argument(
        "--stage",
        action="append",
        default=None,
        help=(
            "only runs whose stage name starts with this, e.g. --stage stage2 or "
            "--stage stage2-ae (repeatable; default: every run)"
        ),
    )
    return parser.parse_args(argv)


def read_json(path: Path) -> dict[str, Any]:
    """One JSON file, or an empty dict when it is absent or unreadable."""
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def stage_of(name: str) -> str:
    """The stage part of a run directory name, ``<stamp>_<stage>``."""
    _, _, stage = name.partition("_")
    return stage or name


def actual_device(run_dir: Path) -> tuple[str | None, str | None]:
    """The device a run actually used, and where that was read from.

    ``metadata.json`` records the device the run was *asked* for. Where a stage also wrote
    the device it resolved, that is the better fact, and which one was used is recorded so
    a reader can tell a measurement from a request.
    """
    for filename, keys in (
        ("results.json", ("settings", "device")),
        ("results.json", ("device",)),
        ("row.json", ("device",)),
        ("stage3.json", ("settings", "device")),
        ("stats.json", ("device",)),
    ):
        payload = read_json(run_dir / filename)
        node: Any = payload
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                node = None
                break
            node = node[key]
        if isinstance(node, str) and node:
            return node, filename
    return None, None


def training_detail(run_dir: Path) -> dict[str, Any]:
    """Epochs and their seconds, from a Stage 2 run's own history."""
    history = read_json(run_dir / "results.json")
    rows = read_json(run_dir / "history.json")
    entries = rows if isinstance(rows, list) else rows.get("history") if isinstance(rows, dict) else []
    entries = [entry for entry in (entries or []) if isinstance(entry, dict)]
    seconds = [
        float(entry["seconds"])
        for entry in entries
        if isinstance(entry.get("seconds"), (int, float))
    ]
    detail: dict[str, Any] = {}
    if entries:
        detail["epochs"] = len(entries)
    if seconds:
        detail["epoch_seconds_total"] = round(sum(seconds), 1)
        detail["epoch_seconds_mean"] = round(sum(seconds) / len(seconds), 1)
    if history:
        for key in ("budget_epochs", "budget_completed"):
            if key in history:
                detail[key] = history[key]
    return detail


def _whole_number(cell: str) -> int | None:
    """A CSV cell read as a whole number, or ``None`` when it is not one.

    ``results.csv`` is written by pandas, and an integer column with any empty cell in it - the
    per-class rows of a measurement table carry no image count - comes back as a float, so the
    overall row's ``images`` cell reads ``32.0``. ``int("32.0")`` raises, and this table is built
    from every run directory the grid wrote, so one such cell stopped the compute artifact from
    being written at all.

    A value that is not a whole number is ``None``, not a truncation: ``int(float("32.7"))`` is
    ``32``, and an image count quietly short by a fraction of an image is the kind of number
    this table exists to report correctly.
    """
    try:
        value = float(cell)
    except (TypeError, ValueError):
        return None
    if not value.is_integer():
        return None
    return int(value)


def measurement_detail(run_dir: Path) -> dict[str, Any]:
    """Rows, images and comparisons a measurement run produced, from its own files."""
    detail: dict[str, Any] = {}
    results = run_dir / "results.csv"
    if results.is_file():
        import csv

        with results.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        overall = [row for row in rows if str(row.get("level") or "").lower() != "class"]
        if overall:
            detail["rows"] = len(overall)
            images = {
                str(row.get("images"))
                for row in overall
                if str(row.get("images") or "").strip()
            }
            if len(images) == 1:
                counted = _whole_number(images.pop())
                if counted is not None:
                    detail["images_per_row"] = counted
    stats = read_json(run_dir / "stats.json")
    if stats:
        comparisons = stats.get("comparisons")
        if isinstance(comparisons, list):
            detail["comparisons"] = len(comparisons)
        if "holm_tests_corrected" in stats:
            detail["holm_tests_corrected"] = stats["holm_tests_corrected"]
    return detail


def run_record(run_dir: Path) -> dict[str, Any]:
    """Everything the table says about one run directory."""
    metadata = read_json(run_dir / "metadata.json")
    stage = str(metadata.get("stage") or stage_of(run_dir.name))
    environment = metadata.get("environment") if isinstance(metadata.get("environment"), dict) else {}
    gpu = environment.get("gpu") if isinstance(environment.get("gpu"), dict) else {}
    devices = gpu.get("devices") if isinstance(gpu.get("devices"), list) else []
    first_gpu = devices[0] if devices and isinstance(devices[0], dict) else {}
    used, source = actual_device(run_dir)
    duration = metadata.get("duration_seconds")
    duration = float(duration) if isinstance(duration, (int, float)) else None
    device = used or metadata.get("device")
    if used is None and metadata.get("device"):
        source = "metadata.json (the device the run was asked for)"
    on_gpu = bool(device) and str(device).startswith("cuda")
    detail: dict[str, Any] = {}
    if stage.startswith("stage2") and stage != "stage2-test":
        detail.update(training_detail(run_dir))
    detail.update(measurement_detail(run_dir))
    return {
        "run": run_dir.name,
        "stage": stage,
        "started_at": metadata.get("started_at"),
        "finished_at": metadata.get("finished_at"),
        "duration_seconds": duration,
        "duration_hours": round(duration / 3600.0, 4) if duration is not None else None,
        "gpu_hours": round(duration / 3600.0, 4) if duration is not None and on_gpu else 0.0,
        "on_gpu": on_gpu,
        "device": device,
        "device_source": source,
        "gpu_name": first_gpu.get("name"),
        "gpu_vram_gb": first_gpu.get("total_memory_gb"),
        "torch": (environment.get("packages") or {}).get("torch")
        if isinstance(environment.get("packages"), dict)
        else None,
        "ok": metadata.get("ok"),
        "command": metadata.get("command"),
        "config_file": metadata.get("config_file"),
        "complete": bool(metadata.get("finished_at")),
        "detail": detail,
    }


def collect(
    runs_root: Path,
    wanted: Sequence[str] | None,
    *,
    exclude: Path | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Every run under ``runs_root``, plus a note for every directory that had to be skipped.

    ``exclude`` is this script's own run directory. It is created before the scan and has no
    ``finished_at`` yet, so counting it put an unfinished run of this very table into the table,
    printed a note saying it never finished, and - because the list was then never empty - made
    the "no run directory held a metadata.json" refusal unreachable: a tree with nothing in it
    was reported as a table with one row rather than as a run root to point somewhere else.
    """
    records: list[dict[str, Any]] = []
    notes: list[str] = []
    skip = Path(exclude).resolve() if exclude is not None else None
    if not Path(runs_root).is_dir():
        return [], [f"{runs_root} does not exist, so there is no run to read"]
    for path in sorted(Path(runs_root).iterdir()):
        if not path.is_dir():
            continue
        if skip is not None and path.resolve() == skip:
            continue
        stage = stage_of(path.name)
        if wanted and not any(stage.startswith(prefix) for prefix in wanted):
            continue
        if not (path / "metadata.json").is_file():
            notes.append(
                f"{path.name}: no metadata.json, so it has no recorded duration and is not in "
                "the table"
            )
            continue
        record = run_record(path)
        if not record["complete"]:
            notes.append(
                f"{path.name}: never finished (no finished_at), so its duration is unknown and "
                "it is not counted in the totals"
            )
        records.append(record)
    records.sort(key=lambda record: (str(record.get("started_at") or ""), record["run"]))
    return records, notes


def _order(stage: str) -> tuple[int, str]:
    for position, name in enumerate(STAGE_ORDER):
        if stage == name or stage.startswith(name):
            return position, stage
    return len(STAGE_ORDER), stage


def runtime_markdown(
    records: Sequence[dict[str, Any]],
    *,
    runs_root: Path,
    notes: Sequence[str],
) -> str:
    """The table, the totals, and what the numbers do and do not include."""
    lines: list[str] = []
    lines.append("# What the grid cost: wall clock and GPU hours per run")
    lines.append("")
    lines.append(f"Read from the `metadata.json` of every run under `{runs_root}`.")
    lines.append("")
    if not records:
        lines.append("No run directory held a `metadata.json`, so there is nothing to report.")
        lines.append("")
        for note in notes:
            lines.append(f"* {note}")
        return "\n".join(lines) + "\n"
    lines.append("| run | stage | device | wall clock | GPU hours | outcome | what it did |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for record in sorted(records, key=lambda item: (_order(item["stage"]), str(item.get("started_at")))):
        duration = record["duration_seconds"]
        wall = _clock(duration) if duration is not None else "not recorded"
        device = str(record["device"] or "unknown")
        if record["gpu_name"]:
            device = f"{device} ({record['gpu_name']})"
        elif str(record.get("device_source") or "").startswith("metadata.json"):
            # The run only ever recorded what it was asked for. Saying so in the cell keeps
            # a request from being read as a measurement.
            device += " (asked for, not confirmed)"
        hours = f"{record['gpu_hours']:.2f}" if record["on_gpu"] else "-"
        outcome = "-" if record["ok"] is None else ("ok" if record["ok"] else "failed")
        lines.append(
            f"| `{record['run']}` | {record['stage']} | {device} | {wall} | {hours} | "
            f"{outcome} | {_describe(record['detail'])} |"
        )
    lines.append("")
    lines.append("## Totals")
    lines.append("")
    complete = [record for record in records if record["duration_seconds"] is not None]
    total_wall = sum(record["duration_seconds"] for record in complete)
    total_gpu = sum(record["gpu_hours"] for record in complete)
    lines.append(
        f"* **{len(complete)} run(s)** with a recorded duration, **{_clock(total_wall)}** of wall "
        f"clock in all, of which **{total_gpu:.2f} GPU hours**."
    )
    by_stage: dict[str, list[dict[str, Any]]] = {}
    for record in complete:
        by_stage.setdefault(record["stage"], []).append(record)
    for stage in sorted(by_stage, key=_order):
        group = by_stage[stage]
        wall = sum(record["duration_seconds"] for record in group)
        gpu = sum(record["gpu_hours"] for record in group)
        lines.append(
            f"* `{stage}`: {len(group)} run(s), {_clock(wall)} wall clock, {gpu:.2f} GPU hours"
        )
    lines.append("")
    lines.append("## What these numbers are, and what they are not")
    lines.append("")
    lines.append(
        "* **GPU hours are wall clock on a GPU.** They are not utilisation-weighted: a run "
        "that waited on the disk or on a download while holding the GPU counts all of it. "
        "Nothing in a run directory records utilisation, so nothing here estimates it."
    )
    lines.append(
        "* **The device comes from the run itself.** Where a stage recorded the device it "
        "resolved, that is used and the column says so; otherwise the device the run was "
        "*asked* for is used and is labelled as a request. A run that was asked for a GPU and "
        "ran on the CPU would be counted as GPU time by the request alone, which is why the "
        "source is printed with it."
    )
    lines.append(
        "* **Wall clock includes everything.** Data loading, evaluation, figure drawing and "
        "the CPU parts of a GPU run. The per-stage training detail (epochs and seconds per "
        "epoch) is in the JSON, and it is what separates the training from the rest."
    )
    lines.append(
        "* **A machine-specific number.** Two GPUs of the same model still differ by a few "
        "percent, and a different card differs by much more. The table is a statement about "
        "the hardware named in it, which is why the GPU name and VRAM are columns."
    )
    lines.append("")
    for note in notes:
        lines.append(f"* {note}")
    if notes:
        lines.append("")
    return "\n".join(lines) + "\n"


def _clock(seconds: float | None) -> str:
    """A duration a reader can take in at a glance."""
    if seconds is None:
        return "not recorded"
    seconds = int(round(float(seconds)))
    if seconds < 60:
        return f"{seconds} s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {seconds:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


def _describe(detail: dict[str, Any]) -> str:
    """One line of what a run did, from its own detail fields."""
    parts: list[str] = []
    if "epochs" in detail:
        text = f"{detail['epochs']} epoch(s)"
        if "epoch_seconds_mean" in detail:
            text += f", {detail['epoch_seconds_mean']:.1f} s each"
        parts.append(text)
    if "rows" in detail:
        parts.append(f"{detail['rows']} row(s)")
    if "comparisons" in detail:
        parts.append(f"{detail['comparisons']} comparison(s)")
    return "; ".join(parts) if parts else "-"


def _write_csv(path: Path, records: Sequence[dict[str, Any]]) -> None:
    """The table as a CSV, with the detail flattened into columns, written atomically."""
    import pandas as pd

    columns = [
        "run",
        "stage",
        "started_at",
        "finished_at",
        "duration_seconds",
        "duration_hours",
        "gpu_hours",
        "on_gpu",
        "device",
        "device_source",
        "gpu_name",
        "gpu_vram_gb",
        "torch",
        "ok",
        "epochs",
        "epoch_seconds_mean",
        "epoch_seconds_total",
        "rows",
        "comparisons",
        "command",
    ]
    rows = []
    for record in records:
        row = {key: record.get(key) for key in columns}
        for key, value in (record.get("detail") or {}).items():
            if key in row:
                row[key] = value
        rows.append(row)
    frame = pd.DataFrame(rows, columns=columns)
    # Counts stay whole numbers: a column holding a missing value would otherwise be promoted to
    # float and the CSV would read "5.0" beside a markdown table that prints "5".
    for key in ("epochs", "rows", "comparisons"):
        frame[key] = frame[key].astype("Int64")
    write_frame_csv(frame, path)


def main(argv: list[str] | None = None) -> int:
    """Read the run directories, write the table, and return a process exit code."""
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "runtime")
    logger = context.logger
    runs_root = Path(args.runs_root) if args.runs_root is not None else Path(cfg.outputs.runs_root)
    logger.info("reading run directories under %s", runs_root)
    records, notes = collect(runs_root, args.stage, exclude=context.run_dir)
    if not records:
        for note in notes:
            logger.warning("%s", note)
        write_text(
            context.run_dir / "runtime.md",
            runtime_markdown([], runs_root=runs_root, notes=notes),
        )
        finish_run(context, {"runs": 0, "notes": notes}, ok=False)
        logger.error(
            "no run directory under %s held a metadata.json. Point --runs-root at the tree "
            "the grid wrote, or at the Drive folder it was copied to.",
            runs_root,
        )
        return 2
    complete = [record for record in records if record["duration_seconds"] is not None]
    total_wall = sum(record["duration_seconds"] for record in complete)
    total_gpu = sum(record["gpu_hours"] for record in complete)
    logger.info(
        "%d run(s), %d with a duration: %s wall clock, %.2f GPU hours",
        len(records),
        len(complete),
        _clock(total_wall),
        total_gpu,
    )
    payload = {
        "stage": "runtime",
        "runs_root": str(runs_root),
        "runs": records,
        "totals": {
            "runs": len(records),
            "runs_with_duration": len(complete),
            "wall_clock_seconds": round(total_wall, 1),
            "wall_clock_hours": round(total_wall / 3600.0, 3),
            "gpu_hours": round(total_gpu, 3),
        },
        "gpu_hours_note": (
            "wall clock of each run whose device was a GPU; not utilisation-weighted"
        ),
        "notes": notes,
    }
    write_json(context.run_dir / "runtime.json", payload)
    _write_csv(context.run_dir / "runtime.csv", records)
    write_text(
        context.run_dir / "runtime.md",
        runtime_markdown(records, runs_root=runs_root, notes=notes),
    )
    finish_run(
        context,
        {
            "runs": len(records),
            "wall_clock_hours": round(total_wall / 3600.0, 3),
            "gpu_hours": round(total_gpu, 3),
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
