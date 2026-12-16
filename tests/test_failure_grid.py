"""The curated grid: the frames a failure-case table ranks worst, drawn once each.

The Stage 3 grid draws a random sample of scenes, which answers "what usually happens".
A null result needs the other figure - the frames where restoration cost the most - so
the grid takes its frame list from the failure-case table when it is given one. The
ranking is arithmetic over a CSV and is checked here, because a figure that draws the
wrong frames makes a different claim than the one the paper makes.
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def load(name: str):
    """Import a script by path, the way the grid invokes it."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_failure_table(path: Path, rows: list[dict[str, str]]) -> Path:
    """A failure-case table with the columns the ranking reads, and one it does not."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["arm", "image_id", "frame_path", "gained", "lost", "delta_ap50"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "arm": row["arm"],
                    "image_id": row["image_id"],
                    "frame_path": "",
                    "gained": row.get("gained", "0"),
                    "lost": row["lost"],
                    "delta_ap50": "0.0",
                }
            )
    return path


def test_a_frame_that_loses_under_two_arms_is_summed_not_listed_twice(tmp_path: Path) -> None:
    """The figure draws a frame once, so its rows are summed across the arms that lost on it."""
    module = load("make_stage3_grid")
    table = write_failure_table(
        tmp_path / "failure_cases_all.csv",
        [
            {"arm": "ae(seed=0)", "image_id": "2015_00001", "lost": "1"},
            {"arm": "vae(seed=0)", "image_id": "2015_00001", "lost": "2"},
            {"arm": "gan(seed=0)", "image_id": "2015_00002", "lost": "2"},
        ],
    )
    ranked = module.frames_from_failure_cases(table, top=5)
    assert ranked == [("2015_00001", 3), ("2015_00002", 2)], (
        "the frame that lost three objects across two arms has to rank above the one that "
        "lost two in one, and each frame is drawn once"
    )


def test_a_frame_that_lost_nothing_is_not_drawn(tmp_path: Path) -> None:
    """A figure of frames where restoration cost nothing shows nothing."""
    module = load("make_stage3_grid")
    table = write_failure_table(
        tmp_path / "failure_cases.csv",
        [
            {"arm": "ae(seed=0)", "image_id": "2015_00001", "lost": "0"},
            {"arm": "ae(seed=0)", "image_id": "2015_00002", "lost": "3"},
        ],
    )
    assert module.frames_from_failure_cases(table, top=10) == [("2015_00002", 3)]


def test_the_number_of_frames_drawn_is_the_number_asked_for(tmp_path: Path) -> None:
    """``--scenes`` bounds the figure, however long the table is."""
    module = load("make_stage3_grid")
    table = write_failure_table(
        tmp_path / "failure_cases_all.csv",
        [
            {"arm": "ae(seed=0)", "image_id": f"2015_0000{index}", "lost": str(index)}
            for index in range(1, 6)
        ],
    )
    assert len(module.frames_from_failure_cases(table, top=2)) == 2


def test_a_table_with_no_lost_column_is_refused(tmp_path: Path) -> None:
    """A table that cannot be ranked is refused rather than read as an empty one."""
    module = load("make_stage3_grid")
    path = tmp_path / "wrong.csv"
    path.write_text("arm,image_id\n ae(seed=0),2015_00001\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no lost column"):
        module.frames_from_failure_cases(path, top=3)


def test_a_table_where_nothing_was_lost_is_refused(tmp_path: Path) -> None:
    """No lost object means there is no failure figure to draw, and that is said, not drawn."""
    module = load("make_stage3_grid")
    table = write_failure_table(
        tmp_path / "failure_cases_all.csv",
        [{"arm": "ae(seed=0)", "image_id": "2015_00001", "lost": "0"}],
    )
    with pytest.raises(SystemExit, match="nothing to draw"):
        module.frames_from_failure_cases(table, top=3)
