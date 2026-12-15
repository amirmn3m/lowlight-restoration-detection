"""A checkpoint is renamed into place, never written under its own name.

The trainer writes ``last.pt`` after every epoch, and something else may be reading the run
directory at that moment: a notebook carrying the tree to a Drive, a monitor, a second look at the
file. A plain save onto the real name leaves a window where the file is truncated, and a session
that dies inside that window leaves a ``last.pt`` that no later resume can load.
"""

from __future__ import annotations

import os
from pathlib import Path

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
