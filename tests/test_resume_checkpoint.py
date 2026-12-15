"""What a resumed run keeps, and how it writes the file it rewrites every epoch.

Two defects this covers, both found by reading a run directory rather than the code:

* A run that resumed from another directory's ``last.pt`` had no ``best.pt`` of its own, and if
  the remaining epochs never beat the loaded best, the loop never wrote one - while
  ``results.json`` and ``summary.md`` named it.
* ``history.csv`` was rewritten in place every epoch, so anything reading the run directory at
  that moment could copy it empty or half a line long.
"""

from __future__ import annotations

import json
from pathlib import Path

import src.logging_utils
from src.logging_utils import get_logger
from src.train import train_family

from tests.test_stage2 import stage2_config  # noqa: F401  (the fixture)


def test_a_resumed_run_keeps_the_best_checkpoint_its_results_name(
    stage2_config, tmp_path: Path
) -> None:
    first = tmp_path / "first"
    train_family("ae", 0, stage2_config, get_logger("test"), first, epochs=1)
    assert (first / "best.pt").is_file()

    # A different directory, continuing from the first one's last.pt: it has no best.pt of its
    # own, and one more epoch is not certain to improve on the loaded best.
    second = tmp_path / "second"
    result = train_family(
        "ae", 0, stage2_config, get_logger("test"), second, resume=first / "last.pt", epochs=2
    )

    assert (second / "best.pt").is_file(), "the directory results.json names must hold a best.pt"
    assert Path(result["checkpoints"]["best"]).is_file()
    assert Path(result["best_by_validation"]["checkpoint"]).is_file()
    written = json.loads((second / "results.json").read_text(encoding="utf-8"))
    assert Path(written["best_by_validation"]["checkpoint"]).is_file()
    assert "not in this directory" not in (second / "summary.md").read_text(encoding="utf-8")


def test_the_history_is_rewritten_through_a_temporary(stage2_config, tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "run"
    renamed: list[tuple[str, str]] = []
    real_replace = src.logging_utils.os.replace

    def recording_replace(source, target):
        renamed.append((Path(source).name, Path(target).name))
        return real_replace(source, target)

    monkeypatch.setattr(src.logging_utils.os, "replace", recording_replace)
    train_family("ae", 0, stage2_config, get_logger("test"), run_dir, epochs=2)

    # Written every epoch, so the rename is what keeps a reader from catching it half-written.
    assert ("history.csv.part", "history.csv") in renamed, renamed
    assert ("history.json.part", "history.json") in renamed, renamed
    assert not list(run_dir.glob("*.part")), "no temporary may be left behind"
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    lines = (run_dir / "history.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(history) + 1, "a header and one line per epoch"
    assert len(history) == 2
