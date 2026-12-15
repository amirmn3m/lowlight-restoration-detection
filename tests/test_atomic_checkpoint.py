"""A checkpoint is renamed into place, never written under its own name.

The trainer writes ``last.pt`` after every epoch, and something else may be reading the run
directory at that moment: a notebook carrying the tree to a Drive, a monitor, a second look at the
file. A plain save onto the real name leaves a window where the file is truncated, and a session
that dies inside that window leaves a ``last.pt`` that no later resume can load.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pytest

from src.train import save_atomically


def test_a_failed_save_leaves_no_checkpoint_behind(tmp_path: Path) -> None:
    target = tmp_path / "last.pt"

    def saver(path: Path) -> None:
        path.write_bytes(b"half a checkpoint")
        raise RuntimeError("the save died halfway")

    with pytest.raises(RuntimeError):
        save_atomically(saver, target)
    assert not target.exists(), "a half-written checkpoint must never appear under the real name"
    assert not list(tmp_path.glob("*.part")), "the temporary file must be cleaned up"


def test_a_finished_save_lands_under_its_own_name(tmp_path: Path) -> None:
    target = tmp_path / "best.pt"
    written: dict[str, Path] = {}

    def saver(path: Path) -> None:
        written["temporary"] = path
        path.write_bytes(b"complete")

    returned = save_atomically(saver, target)

    assert returned == target
    assert target.read_bytes() == b"complete"
    assert written["temporary"] != target, "the write must go somewhere else and then be renamed"
    assert written["temporary"].parent == target.parent, "the rename has to stay on one filesystem"
    assert not list(tmp_path.glob("*.part"))


def test_the_temporary_name_carries_the_process_id(tmp_path: Path) -> None:
    target = tmp_path / "last.pt"
    written: dict[str, Path] = {}

    def saver(path: Path) -> None:
        written["temporary"] = path
        path.write_bytes(b"complete")

    save_atomically(saver, target)
    assert str(os.getpid()) in written["temporary"].name


def test_the_parent_directory_is_created(tmp_path: Path) -> None:
    target = tmp_path / "outputs" / "runs" / "run" / "last.pt"

    def saver(path: Path) -> None:
        path.write_bytes(b"complete")

    save_atomically(saver, target)
    assert target.read_bytes() == b"complete"


def test_a_rename_the_system_refuses_for_a_moment_is_retried(tmp_path: Path) -> None:
    """Windows refuses the rename while another process holds the file open.

    Windows Defender scanning the checkpoint a run just wrote, a Drive or OneDrive client
    syncing the folder, the Streamlit browser reading history.csv: each of those raises
    PermissionError from os.replace for a few milliseconds, and without a retry that ends a run
    hours in. A refusal that outlasts the retries is still raised, with nothing swallowed.
    """
    from src.logging_utils import replace_file

    source = tmp_path / "new.json"
    target = tmp_path / "results.json"
    source.write_text("{}", encoding="utf-8")
    target.write_text("old", encoding="utf-8")

    real_replace = os.replace
    calls = {"count": 0}

    def refuses_twice(src, dst):
        calls["count"] += 1
        if calls["count"] <= 2:
            raise PermissionError(13, "The process cannot access the file", str(dst))
        return real_replace(src, dst)

    with mock.patch("src.logging_utils.os.replace", side_effect=refuses_twice):
        replace_file(source, target, delay=0.0)

    assert calls["count"] == 3
    assert target.read_text(encoding="utf-8") == "{}"


def test_a_rename_that_is_refused_every_time_is_raised(tmp_path: Path) -> None:
    """The other half: the retry must not turn a real refusal into a silent success."""
    from src.logging_utils import replace_file

    source = tmp_path / "new.json"
    target = tmp_path / "results.json"
    source.write_text("{}", encoding="utf-8")

    with mock.patch(
        "src.logging_utils.os.replace",
        side_effect=PermissionError(13, "The process cannot access the file", str(target)),
    ):
        with pytest.raises(PermissionError):
            replace_file(source, target, attempts=3, delay=0.0)


def test_a_csv_write_that_dies_leaves_the_previous_table(tmp_path: Path) -> None:
    """results.csv is what every later stage parses, and a truncated one reads as complete.

    pandas reads a half-written CSV without an error, either as one row fewer or as a last row
    whose missing fields are NaN, so the artifact looks like a finished table. Written beside
    the target and renamed, a crash leaves the previous table in place instead.
    """
    import pandas as pd

    from src.logging_utils import write_frame_csv

    target = tmp_path / "results.csv"
    write_frame_csv(pd.DataFrame({"a": [1, 2]}), target)
    before = target.read_text(encoding="utf-8")

    def dies(frame, path, **kwargs):
        Path(path).write_text("a\n1\n", encoding="utf-8")  # half a table, as a crash leaves it
        raise OSError("no space left on device")

    with mock.patch.object(pd.DataFrame, "to_csv", dies):
        with pytest.raises(OSError):
            write_frame_csv(pd.DataFrame({"a": [1, 2, 3]}), target)

    assert target.read_text(encoding="utf-8") == before
    assert not (tmp_path / "results.csv.part").exists()


def test_the_two_names_for_a_text_or_json_write_are_both_atomic(tmp_path: Path) -> None:
    """The in-place versions sat beside the atomic ones and callers picked them for run files.

    metadata.json, results.json and summary.md are all written through these two names, so a
    crash mid-write used to leave a truncated file that the next reader raised on or treated as
    an absent run. Both names now go through replace_file, which is what this pins.
    """
    from src import logging_utils

    calls = []
    real = logging_utils.replace_file

    def counting(source, target, **kwargs):
        calls.append(Path(target).name)
        return real(source, target, **kwargs)

    with mock.patch.object(logging_utils, "replace_file", counting):
        logging_utils.write_text(tmp_path / "summary.md", "# summary\n")
        logging_utils.write_json(tmp_path / "results.json", {"ok": True})

    assert calls == ["summary.md", "results.json"]
