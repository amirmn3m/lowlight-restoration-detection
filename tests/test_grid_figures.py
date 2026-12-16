"""The grid draws the paper's figures, and it draws them where the results are.

``run_grid.py`` produced every number in the paper's tables and none of its figures, because
nothing on its path called the figure scripts. The tree held them and the driver never ran them,
so a complete grid run left the paper's most quoted picture - the same scene raw, restored and
with the detector's boxes on it - unproduced.

These tests are the gate. They read the driver rather than run it: a full grid needs a GPU and
two datasets, so what is checked here is that each figure script is on the path, that the two
grids run after the statistics they draw from, that the Stage 3 grid is given the checkpoints
the Stage 3 run measured, and that the data card - which describes the whole dataset - stays
behind the same gate the download and the verification are behind, so ``--smoke`` still works
on a machine with no data.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "run_grid.py"


def driver_source() -> str:
    """The driver, as text."""
    return DRIVER.read_text(encoding="utf-8")


def function_source(name: str) -> str:
    """The body of one function in the driver, from its ``def`` to the next top-level ``def``.

    Read as text rather than imported: importing the driver would import torch, which the test
    suite does not need for a question about which script is called where.
    """
    source = driver_source()
    start = source.index(f"def {name}(")
    rest = source[start + 1 :]
    end = rest.find("\ndef ")
    return source[start:] if end < 0 else source[start : start + 1 + end]


def test_every_figure_script_is_run_by_the_grid() -> None:
    """The three figure scripts that need a run of their own are all called as children."""
    source = driver_source()
    for script in ("make_data_card.py", "make_detection_grid.py", "make_stage3_grid.py"):
        assert (ROOT / "scripts" / script).is_file(), f"scripts/{script} is missing"
        assert f'"{script}"' in source, f"run_grid.py never runs scripts/{script}"


def test_the_figures_run_after_the_statistics() -> None:
    """The two grids draw from a Stage 3 run, so the figure step comes after the statistics."""
    main = function_source("main")
    assert main.index("stats_step(") < main.index("figures_step("), (
        "run_grid.py draws the figures before the statistics, so the Stage 3 grid would draw "
        "from a run the statistics have not analysed"
    )
    assert "figures_step(args, stage3_run)" in main, (
        "the figure step is not given the Stage 3 run it describes"
    )


def test_the_stage3_grid_is_given_the_checkpoints_the_run_measured() -> None:
    """A column of the Stage 3 grid is a checkpoint the Stage 3 run measured, not a newer run."""
    body = function_source("figures_step")
    assert "measured_checkpoints(stage3_run)" in body, (
        "the Stage 3 grid does not read its checkpoints from the Stage 3 run's own index"
    )
    assert '"--checkpoints"' in body, "the Stage 3 grid is run without --checkpoints"


def test_the_data_card_is_gated_like_the_download() -> None:
    """It describes the whole dataset, so a smoke run must skip it and still exit 0.

    The data card moved from the figure step to the Stage 1 step: it describes the dataset the
    baseline is scored on, and a run that dies in training should still have its dataset figures.
    The gate moved with it, and this holds the gate where the card now is.
    """
    body = function_source("stage1_step")
    assert "if args.smoke:" in body, "the Stage 1 step has no smoke gate"
    assert body.index("if args.smoke:") < body.index("make_data_card.py"), (
        "the data card is not behind the smoke gate: a smoke run has four synthetic frames and "
        "no dataset to describe"
    )
    figures = function_source("figures_step")
    assert "make_data_card.py" not in figures, (
        "the figure step draws the data card again, so a run would hold two of them"
    )


def test_the_figure_output_paths_are_reported() -> None:
    """A figure the report cannot point at is a figure nobody finds."""
    body = function_source("draw_step")
    assert "_figure_paths(" in body and "say(" in body, (
        "the figure step does not print the files it wrote"
    )
    summary = function_source("summarise")
    assert "figures" in summary, "the closing summary does not list the figures"
