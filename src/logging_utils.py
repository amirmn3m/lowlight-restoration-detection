"""Logging setup and run directories.

Every entry point follows the same pattern:

1. build a run directory ``outputs/runs/<timestamp>_<stage>/``;
2. send the log to both the console and ``<run_dir>/run.log``;
3. copy the effective configuration into the run directory;
4. write a ``metadata.json`` with the hardware and package versions.

A run directory is never reused: two runs in the same second get ``-01``,
``-02`` suffixes, so a result can never be overwritten by accident.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

__all__ = [
    "configure_logging",
    "copy_config_into_run",
    "create_run_dir",
    "get_logger",
    "replace_file",
    "write_csv_table",
    "write_frame_csv",
    "jsonable",
    "write_json",
    "write_text",
]

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

#: Third-party loggers that are noisy at INFO level.
_QUIET_LOGGERS = (
    "urllib3",
    "httpx",
    "httpx2",
    "httpcore",
    "huggingface_hub",
    "matplotlib",
    "PIL",
    "filelock",
)

_configured = False


def configure_logging(
    level: str = "INFO",
    log_file: Path | None = None,
    console: bool = True,
) -> None:
    """Configure the root logger once per process.

    Calling this again (for example from a script that imports a module which
    already configured logging) replaces the handlers instead of stacking
    duplicates, so a message is never printed twice.
    """
    global _configured

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    numeric_level = getattr(logging, str(level).upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"unknown logging level {level!r}")
    root.setLevel(numeric_level)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    if console:
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        root.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(max(numeric_level, logging.WARNING))

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger, configuring console logging if nothing did it yet."""
    if not _configured:
        configure_logging()
    return logging.getLogger(name)


def create_run_dir(runs_root: Path, stage: str, when: datetime | None = None) -> Path:
    """Create a fresh, never-reused run directory and return it.

    Args:
        runs_root: Directory that holds all runs, usually ``outputs/runs``.
        stage: Short stage name used in the directory name, e.g. ``baseline``.
        when: Timestamp to use; defaults to now.

    Returns:
        The created directory.
    """
    timestamp = (when or datetime.now()).strftime("%Y%m%d-%H%M%S")
    runs_root.mkdir(parents=True, exist_ok=True)
    candidate = runs_root / f"{timestamp}_{stage}"
    counter = 1
    while candidate.exists():
        candidate = runs_root / f"{timestamp}_{stage}-{counter:02d}"
        counter += 1
    candidate.mkdir(parents=True)
    return candidate


def copy_config_into_run(config: Any, run_dir: Path) -> Path:
    """Write the effective configuration and the original stage file into a run.

    ``config.yaml`` is the merged, resolved configuration that the run actually
    used; ``config.source.yaml`` is the untouched file the user pointed at.
    """
    merged_path = run_dir / "config.yaml"
    merged_path.write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    source_path = run_dir / "config.source.yaml"
    shutil.copyfile(config.source_path, source_path)
    return merged_path


def replace_file(source: Path, target: Path, *, attempts: int = 20, delay: float = 0.05) -> Path:
    """Move ``source`` over ``target``, retrying for a moment when the system refuses.

    ``os.replace`` is atomic on both platforms, but on Windows it raises ``PermissionError``
    while any other process holds the destination open: Windows Defender scanning a checkpoint
    the run just wrote, the Streamlit browser reading ``history.csv``, an editor with
    ``results.json`` open, a Drive or OneDrive client syncing the folder. That refusal clears in
    milliseconds, and without a retry it ends a run that is hours in for a reason that has
    nothing to do with the run. A refusal that outlasts the retries is raised, with the file
    named, rather than swallowed.
    """
    source, target = Path(source), Path(target)
    for attempt in range(1, attempts + 1):
        try:
            os.replace(source, target)
            return target
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(delay)
    return target


def jsonable(payload: Any) -> Any:
    """``payload`` with every non-finite float replaced by ``None``.

    ``json.dumps`` writes a bare ``NaN`` or ``Infinity`` for a float that is not a number,
    which is not JSON: Python reads it back, jq reads it, and JavaScript's ``JSON.parse``,
    Go's ``encoding/json`` and Rust's ``serde`` refuse the whole document. A Stage 3 row with
    an interval it could not compute, and a Stage 4 comparison with a rank-biserial it could
    not evaluate, are ordinary and expected - so those artifacts were unreadable to anything
    but Python. A value that is not a number is written as ``null``: absent, and visibly so,
    rather than a token only one language accepts.
    """
    if isinstance(payload, float):
        return payload if math.isfinite(payload) else None
    if isinstance(payload, dict):
        return {key: jsonable(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [jsonable(value) for value in payload]
    return payload


def write_json(path: Path, payload: Any) -> Path:
    """Write ``payload`` as UTF-8 JSON with a trailing newline, atomically.

    There used to be two of these, one of them a plain in-place write, and twenty callers -
    metadata.json, results.json and every report among them - picked the in-place one. A crash
    mid-write left a truncated file that is present and unparsable, and the next reader raised
    on it or treated the run as absent. This is now the atomic one under the name every caller
    already uses.
    """
    return write_json_atomic(path, payload)


def write_json_atomic(path: Path, payload: Any) -> Path:
    """Write JSON through a ``.part`` file and a rename.

    A sidecar is read back by the next session, which decides from its presence whether the
    work beside it can be reused. ``Path.write_text`` interrupted halfway leaves a truncated
    file that is present and unparsable: the next run then raises on it, and the only way
    forward is to delete it by hand. The rename is atomic, so a reader sees the old file or
    the whole new one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(
        json.dumps(jsonable(payload), indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    replace_file(part, path)
    return path


def read_json_or_none(path: Path) -> Any:
    """Read a JSON file, treating a missing or unparsable one as absent.

    A file that is there but cannot be parsed is not evidence that the work it describes was
    done; it is evidence that something was interrupted. The caller's job is then to redo the
    work, which is what a missing sidecar already means.
    """
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_csv_table(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    *,
    decimals: int = 4,
) -> Path:
    """Write ``rows`` as a CSV in ``columns``, every float at the precision the report prints.

    Each artifact script carried its own copy of this writer and each spelled its own precision:
    the MDE table wrote a standard deviation as ``0.3012345678901`` beside a markdown column of
    ``0.3012``, and the failure-case table wrote a brightness at full float precision beside a
    data card that rounds luminance to four decimals. A reader comparing a CSV with the table
    above it was comparing two different numbers.

    Args:
        path: The CSV to write.
        rows: The rows, keyed by column name. A missing column is written empty.
        columns: The column order, which is also the order the report prints.
        decimals: Decimal places for a float cell. Four is what the artifact set uses.

    Returns:
        ``path``, written.
    """
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            record = {key: row.get(key, "") for key in columns}
            for key, value in record.items():
                if isinstance(value, float):
                    record[key] = round(value, decimals)
            writer.writerow(record)
    return path


def write_frame_csv(frame: Any, path: Path) -> Path:
    """Write a DataFrame as CSV through a temporary file and a rename.

    ``DataFrame.to_csv`` truncates the target in place. A run that dies mid-write therefore
    leaves a table that parses: pandas reads it without an error either as one row fewer or as
    a last row whose missing fields are NaN, so the artifact looks complete. ``results.csv`` is
    what every later stage parses - run_stats, make_mde and find_failure_cases all build their
    report from it - so the missing row reaches a report that reads as normal.

    Written beside the target and renamed, a reader sees the previous table or the whole new
    one, and a crash leaves the previous one in place.

    Args:
        frame: The DataFrame to write.
        path: Where the finished table must end up.

    Returns:
        ``path``, written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    try:
        frame.to_csv(part, index=False)
        replace_file(part, path)
    finally:
        # A failed write leaves nothing behind: a .part beside the table would be a file no
        # reader picks up and no one deletes, and the next write would overwrite it anyway.
        part.unlink(missing_ok=True)
    return path


def write_text(path: Path, text: str) -> Path:
    """Write ``text`` as UTF-8, atomically.

    The same story as :func:`write_json`: the in-place version sat beside an atomic one and
    callers picked it for files a reader comes back to (summary.md). Both names are now atomic.
    """
    return write_text_atomic(path, text)


def write_text_atomic(path: Path, text: str) -> Path:
    """Write ``text`` through a ``.part`` file and a rename, like :func:`write_json_atomic`.

    A file that is rewritten every epoch - ``history.csv`` is - can be read by something else at
    the moment it is being replaced: a notebook carrying the tree to a Drive, a monitor, a second
    look. Written in place, a reader can catch it empty or half a line long, and the rename means
    a reader sees the previous version or the whole new one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(text, encoding="utf-8")
    replace_file(part, path)
    return path


def log_mapping(logger: logging.Logger, title: str, values: Mapping[str, Any]) -> None:
    """Log a mapping as aligned ``key: value`` lines under a title."""
    logger.info("%s", title)
    width = max((len(str(key)) for key in values), default=0)
    for key, value in values.items():
        logger.info("  %-*s : %s", width, key, value)
