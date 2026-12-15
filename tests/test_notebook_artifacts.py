"""The four paper artifacts the notebook runs, and the refusal it has to tell apart.

Two traps this file guards, both of them silent:

* the four scripts that turn the grid's measurements into the capacity table, the minimum
  detectable effect, the failure cases and the compute table are in the tree, and nothing in
  the notebook runs them - so a run produces the grid and not the paper's tables. The cells
  and the zip cell are checked here, on the notebook's own source.
* a restorer that changes no frame makes ``run_stage3`` exit 1, and ``run_grid``'s advice for a
  status-1 Stage 3 is "run this command again", which is exactly wrong: the chunks are cached,
  so the second run refuses again in seconds. The grid cell has to read that refusal off the
  tree and say what it means, so both halves are checked here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "colab_full_grid.ipynb"
sys.path.insert(0, str(ROOT))

import run_grid  # noqa: E402  (after the path, like the notebook's own cells)

ARTIFACTS = (
    ("make_capacity_table.py", "capacity.md"),
    ("make_mde.py", "mde.md"),
    ("find_failure_cases.py", "failure_cases.md"),
    ("make_runtime_table.py", "runtime.md"),
)


def cells() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"]]


def code_cells() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def cell_with(needle: str) -> str:
    for source in code_cells():
        if needle in source:
            return source
    raise AssertionError(f"no code cell mentions {needle}")


@pytest.mark.parametrize("script,marker", ARTIFACTS)
def test_the_notebook_runs_each_artifact_script_in_its_own_cell(script: str, marker: str) -> None:
    """One cell per artifact, so each is a place to stop, and none of them silently disappears."""
    owners = [source for source in code_cells() if script in source]
    assert len(owners) == 1, f"{script} is named in {len(owners)} code cells, not one"
    source = owners[0]
    assert "run_grid.artifact_step(" in source, "the script has to go through the shared step"
    assert f'marker="{marker}"' in source, f"the cell has to look for {marker}"
    # A failed artifact must not end the run: the cell says so and carries on to the zip.
    assert "except run_grid.StepFailed" in source
    assert "raise" not in source.split("except run_grid.StepFailed")[1].split("else:")[0]


def test_the_zip_cell_packs_all_four_artifacts_under_clear_names() -> None:
    source = cell_with("lowlight-grid-results-")
    for name in (
        "capacity_table.md",
        "mde_table.md",
        "failure_cases.md",
        "failure_cases.csv",
        "runtime_table.md",
    ):
        assert f'"{name}"' in source, f"the zip cell does not name {name}"
    for marker in ("capacity.md", "mde.md", "failure_cases.md", "runtime.md"):
        assert f'"{marker}"' in source
    assert 'OUT / "numbers"' in source


def test_the_zip_cell_says_what_it_cannot_reproduce() -> None:
    source = cell_with("lowlight-grid-results-")
    assert "per_image.json" in source
    assert "cannot" in source, "the manifest has to say which two artifacts the zip cannot rebuild"


def test_the_grid_cell_recognises_a_refusal_instead_of_repeating_the_retry_advice() -> None:
    source = cell_with("no_change_refusal")
    assert "restore_changed" in source, "the refusal is read from the row's timings sidecar"
    assert "row.json" in source, "a row that wrote no row.json is the refused one"
    assert "Do not run it again" in source
    # The phrase is quoted in the comment that explains why it is dropped, so the check is on the
    # code the cell runs: a runner must never be told to retry a deterministic refusal.
    code = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))
    assert "run this command again" not in code, (
        "the cell must not repeat run_grid's retry advice for a status-1 Stage 3"
    )


class FakeChild:
    """Stands in for run_grid.child: writes one run directory and returns a chosen code."""

    def __init__(self, runs: Path, code: int, *, write: bool = True) -> None:
        self.runs = runs
        self.code = code
        self.write = write
        self.calls: list[tuple[str, list[str]]] = []

    def __call__(self, script: str, argv: list[str], *, args=None, step: str = "") -> int:
        self.calls.append((script, list(argv)))
        if self.write:
            run = self.runs / "20261215-090000_capacity"
            run.mkdir(parents=True, exist_ok=True)
            (run / "capacity.md").write_text("# Capacity\n", encoding="utf-8")
        return self.code


def step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child: FakeChild) -> tuple[Path, int]:
    runs = tmp_path / "outputs" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(run_grid, "runs_root", lambda args: runs)
    monkeypatch.setattr(run_grid, "child", child)
    return run_grid.artifact_step(
        run_grid.parse_args([]),
        script="make_capacity_table.py",
        suffix="_capacity",
        name="the capacity table",
        marker="capacity.md",
        advice="nothing the grid measured is lost.",
    )


def test_an_artifact_that_writes_its_table_and_exits_zero_is_a_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, code = step(tmp_path, monkeypatch, FakeChild(tmp_path / "outputs" / "runs", 0))
    assert code == 0
    assert (run_dir / "capacity.md").is_file()


def test_an_artifact_that_exits_one_still_wrote_its_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """make_capacity_table exits 1 when the capacity claim does not hold: that is a finding."""
    run_dir, code = step(tmp_path, monkeypatch, FakeChild(tmp_path / "outputs" / "runs", 1))
    assert code == 1
    assert (run_dir / "capacity.md").is_file()


def test_an_artifact_that_refuses_to_start_is_a_named_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exit 2 is a refusal - no Stage 3 run, no run root - and that is what raises."""
    with pytest.raises(run_grid.StepFailed) as raised:
        step(tmp_path, monkeypatch, FakeChild(tmp_path / "outputs" / "runs", 2))
    assert raised.value.code == 2
    assert raised.value.advice == "nothing the grid measured is lost."


def test_an_artifact_that_exits_zero_without_a_table_is_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(run_grid.StepFailed):
        step(tmp_path, monkeypatch, FakeChild(tmp_path / "outputs" / "runs", 0, write=False))


def test_every_script_the_notebook_runs_exists_and_takes_the_flags_it_is_given() -> None:
    """The command line is written once, in run_grid, and the scripts have to accept it."""
    import re

    for script, _ in ARTIFACTS:
        path = ROOT / "scripts" / script
        assert path.is_file(), f"the notebook names {script}, which is not in the tree"
        text = path.read_text(encoding="utf-8") + (ROOT / "src" / "cli.py").read_text(
            encoding="utf-8"
        )
        declared = set(re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', text))
        assert {"--override", "--config"} <= declared, f"{script} does not take the shared flags"


def test_the_four_scripts_run_where_the_docs_say_they_do() -> None:
    """docs/PAPER_ARTIFACTS.md is the checklist; it has to name the section that runs them."""
    docs = (ROOT / "docs" / "PAPER_ARTIFACTS.md").read_text(encoding="utf-8")
    assert "colab_full_grid.ipynb" in docs
    assert "artifact_step" in docs


#: The post-hoc tables: each reads a finished run and writes a run directory of its own. They are
#: not grid steps, so a hand run is the only way they are produced - and a table nobody can find
#: is the same as one that does not exist.
POST_HOC = (
    ("make_per_image_table.py", "per_image_scores.csv"),
    ("make_frame_list.py", "frames.csv"),
    ("make_claim_index.py", "claims.csv"),
    ("make_restoration_pixel_summary.py", "pixel_summary.csv"),
)


@pytest.mark.parametrize("script,table", POST_HOC)
def test_the_post_hoc_tables_are_documented_with_their_command(
    script: str, table: str
) -> None:
    """The run notes name the script, the command line and the file it writes."""
    notes = (ROOT / "RUN_STAGE3.md").read_text(encoding="utf-8")
    assert f"scripts/{script}" in notes, f"RUN_STAGE3.md does not name {script}"
    assert table in notes, f"RUN_STAGE3.md does not name the {table} it writes"
    assert (ROOT / "scripts" / script).is_file()


def test_the_post_hoc_scripts_are_not_grid_steps() -> None:
    """They read what the grid measured; running them inside it would make them part of a run."""
    grid = (ROOT / "run_grid.py").read_text(encoding="utf-8")
    for script, _ in POST_HOC:
        assert script not in grid, f"run_grid.py runs {script}, which is post-hoc analysis"


def test_the_zip_cell_packs_the_post_hoc_tables() -> None:
    """A hand run writes a run directory; the packing cell has to know those file names."""
    source = cell_with("lowlight-grid-results-")
    for _, table in POST_HOC:
        assert f'"{table}"' in source, f"the zip cell does not pack {table}"
    for companion in ("per_image_scores.json", "frames.json", "claims.json", "pixel_summary.md"):
        assert f'"{companion}"' in source, f"the zip cell does not pack {companion}"


def test_the_zip_cell_carries_the_row_level_files_the_reports_read() -> None:
    """quality.json is the input behind the transfer coefficient, and it sits four levels down."""
    source = cell_with("lowlight-grid-results-")
    assert '"quality.json"' in source, "the zip cell does not pack each row's quality.json"
    assert "ROW_FILES" in source, "the row-level rule has to be named, not inlined in the condition"
    assert "baseline_reproduction_" in source, "the per-variant baseline rows do not travel"
    assert "per_variant" in source


def test_the_packing_rule_takes_a_row_file_and_leaves_a_checkpoint(tmp_path: Path) -> None:
    """Run the notebook's own copy loop: it must reach four levels down and stop at the binaries."""
    import shutil

    source = cell_with("lowlight-grid-results-")
    start = source.index("# What each run directory contributes")
    end = source.index("if STAGE3_RUN is not None:")
    runs = tmp_path / "runs"
    out = tmp_path / "out"
    out.mkdir()

    def touch(relative: str) -> None:
        path = runs / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")

    touch("20261215-090000_stage3/stage3.json")
    touch("20261215-090000_stage3/baseline_reproduction_yolo26s_gamma.csv")
    touch("20261215-090000_stage3/cache/chunk_0.npz")
    touch("20261215-090010_stage2-ae/stage3/yolo26s__last/quality.json")
    touch("20261215-090010_stage2-ae/stage3/yolo26s__last/row.json")
    touch("20261215-090100_per_image_table/per_image_scores.csv")
    touch("20261215-090200_frame_list/frames.csv")
    touch("20261215-090300_claim_index/claims.csv")
    touch("20261215-090400_pixel-summary/pixel_summary.csv")

    exec(source[start:end], {"RUNS": runs, "OUT": out, "shutil": shutil, "Path": Path})
    copied = {str(path.relative_to(out)) for path in (out / "runs").rglob("*") if path.is_file()}
    for wanted in (
        "runs/20261215-090000_stage3/baseline_reproduction_yolo26s_gamma.csv",
        "runs/20261215-090010_stage2-ae/stage3/yolo26s__last/quality.json",
        "runs/20261215-090100_per_image_table/per_image_scores.csv",
        "runs/20261215-090200_frame_list/frames.csv",
        "runs/20261215-090300_claim_index/claims.csv",
        "runs/20261215-090400_pixel-summary/pixel_summary.csv",
    ):
        assert wanted in copied, f"the packing cell did not copy {wanted}"
    for unwanted in (
        "runs/20261215-090000_stage3/cache/chunk_0.npz",
        "runs/20261215-090010_stage2-ae/stage3/yolo26s__last/row.json",
    ):
        assert unwanted not in copied, f"the packing cell copied {unwanted}"
