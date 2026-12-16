"""The recipe table: what each run recorded, and where two runs disagree.

The paper reports its training recipe, and the only record of what a run used is the
``config.yaml`` that run wrote into its own directory - the stage file on disk is what the
next run will use. These tests pin the two things the table has to do: leave the machine
out, and name the settings two runs do not share instead of smoothing them over.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def load(name: str):
    """Import a script by path, the way the grid invokes it."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_recipe_leaves_out_where_the_run_happened(tmp_path: Path) -> None:
    """Paths, outputs and logging describe the machine; the recipe is everything else."""
    module = load("make_recipe_table")
    flat = module.flatten(
        {
            "seed": 0,
            "paths": {"data_root": "/data"},
            "outputs": {"runs_root": "/runs"},
            "logging": {"level": "INFO"},
            "stage2": {"epochs": 100, "restoration": {"families": ["ae", "vae"], "amp": False}},
        }
    )
    assert flat == {
        "seed": "0",
        "stage2.epochs": "100",
        "stage2.restoration.families": "ae, vae",
        "stage2.restoration.amp": "false",
    }, "a machine-specific block reached the recipe table, or a nested setting lost its path"


def test_two_runs_that_disagree_produce_a_row_that_differs() -> None:
    """The table's whole point: a setting two runs do not share is named, not averaged."""
    module = load("make_recipe_table")
    names = ["20261215-010101_stage2-ae", "20261215-020202_stage2-vae"]
    rows, differing = module.build_rows(
        names,
        [
            {"seed": "0", "stage2.restoration.families": "ae"},
            {"seed": "0", "stage2.restoration.families": "vae"},
        ],
    )
    assert rows[0] == {"setting": "seed", names[0]: "0", names[1]: "0"}
    assert differing == ["stage2.restoration.families"]


def test_a_run_without_a_config_is_not_a_run_this_project_wrote(tmp_path: Path) -> None:
    """A directory with no config.yaml is skipped, not given the current file's recipe."""
    module = load("make_recipe_table")
    for name, write in (
        ("20261215-010101_stage2-ae", True),
        ("20261215-020202_stage3", True),
        ("20261215-030303_stage2-vae", False),
    ):
        directory = tmp_path / name
        directory.mkdir()
        if write:
            (directory / "config.yaml").write_text("stage: stage2\nseed: 7\n", encoding="utf-8")
    found = [path.name for path in module.discover(tmp_path, "stage2")]
    assert found == ["20261215-010101_stage2-ae"]


def test_the_recipe_of_a_run_is_the_config_that_run_wrote(tmp_path: Path) -> None:
    """Read from the run's own copy, so an override the file never saw is still in the table."""
    import yaml

    from src.config import load_config

    module = load("make_recipe_table")
    run_dir = tmp_path / "20261215-010101_stage2-ae"
    run_dir.mkdir()
    # What src.cli.start_run leaves in a run directory: the merged, resolved config, with
    # the override the run was given already applied.
    resolved = load_config(ROOT / "configs" / "stage1.yaml", overrides=("seed=7",))
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(resolved.to_dict(), sort_keys=False), encoding="utf-8"
    )
    recipe = module.recipe_of(run_dir)
    assert recipe["seed"] == "7", "the run's own copy was not the one read"
    assert recipe["stage"] == "stage1"


def test_the_markdown_names_the_settings_that_differ() -> None:
    """A reader has to be told which rows are the design and which are an override."""
    module = load("make_recipe_table")
    text = module.render_markdown(
        ["run-a", "run-b"],
        [
            {"setting": "seed", "run-a": "0", "run-b": "1"},
            {"setting": "stage2.epochs", "run-a": "100", "run-b": "100"},
        ],
        ["seed"],
        stage="stage2",
        planned=False,
    )
    assert "## stage2" in text and "`epochs`" in text
    assert "## Where the runs differ" in text and "* `seed`" in text


def test_a_planned_table_says_it_is_not_a_record() -> None:
    """A recipe with no run behind it is a plan, and the report says so above the table."""
    module = load("make_recipe_table")
    text = module.render_markdown(
        ["stage2_strong_stable (planned)"],
        [{"setting": "seed", "stage2_strong_stable (planned)": "0"}],
        [],
        stage="stage2",
        planned=True,
    )
    assert "planned, not measured" in text
    assert "not a record of any number" in text
