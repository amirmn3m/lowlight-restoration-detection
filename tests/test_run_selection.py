"""A partial run directory must never be mistaken for the newest run.

The trap this file guards: an interrupted session leaves
``outputs/runs/20261213-140029_stage2-ae`` behind with checkpoints, history, a
config and no ``results.json``. Its timestamped name sorts *newer* than the run
that finished 100 epochs, so every "take the newest" selector silently picks the
abandoned run. These tests build exactly that tree and check every selector.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.runs import (
    FINISHED,
    PARTIAL,
    classify,
    summarise_runs,
    finished_runs,
    newest_finished,
    partial_runs,
    report_partials,
    why_partial,
)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def _run(
    root: Path,
    name: str,
    *,
    family: str = "ae",
    seed: int = 0,
    finished: bool = True,
    budget_completed: bool = True,
    epochs: int = 100,
) -> Path:
    """A run directory: checkpoints and history always, results.json if finished."""
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "last.pt").write_bytes(b"checkpoint")
    (run_dir / "best.pt").write_bytes(b"checkpoint")
    (run_dir / "history.csv").write_text("epoch,train_loss\n1,0.5\n2,0.4\n", encoding="utf-8")
    (run_dir / "config.yaml").write_text("stage: stage2\n", encoding="utf-8")
    (run_dir / "run.log").write_text("log\n", encoding="utf-8")
    if finished:
        (run_dir / "results.json").write_text(
            json.dumps(
                {
                    "family": family,
                    "seed": seed,
                    "budget_completed": budget_completed,
                    "epochs_run": epochs,
                }
            ),
            encoding="utf-8",
        )
    return run_dir


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A finished run, and an interrupted one with a newer name."""
    runs = tmp_path / "outputs" / "runs"
    runs.mkdir(parents=True)
    _run(runs, "20261213-090000_stage2-ae")
    _run(runs, "20261213-140029_stage2-ae", finished=False)
    return runs


def test_a_newer_partial_run_is_never_chosen(tree: Path) -> None:
    """The whole point: the newer name must lose to the finished run."""
    newest = newest_finished(tree)
    assert newest is not None
    assert newest.name == "20261213-090000_stage2-ae"
    assert not (newest / "results.json").read_text() == ""


def test_classification_names_both_states(tree: Path) -> None:
    assert classify(tree / "20261213-090000_stage2-ae") == FINISHED
    assert classify(tree / "20261213-140029_stage2-ae") == PARTIAL


def test_a_partial_run_is_reported_with_a_reason(tree: Path, capsys) -> None:
    lines = report_partials(tree)
    assert len(lines) == 1
    assert "20261213-140029_stage2-ae" in lines[0]
    assert "no results.json" in lines[0]
    assert "not a result" in lines[0]
    # Printed, not whispered: the notebook and the test step both see it.
    printed = capsys.readouterr().out
    assert "20261213-140029_stage2-ae" in printed


def test_why_partial_says_what_it_holds_and_how_to_resume_it(tree: Path) -> None:
    reason = why_partial(tree / "20261213-140029_stage2-ae")
    assert "last.pt" in reason and "history.csv" in reason
    assert "--resume" in reason


def test_with_only_a_partial_run_nothing_is_selected(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    _run(runs, "20261213-140029_stage2-ae", finished=False)
    assert newest_finished(runs) is None
    assert finished_runs(runs) == []
    assert [path.name for path in partial_runs(runs)] == ["20261213-140029_stage2-ae"]


def test_a_run_of_another_seed_is_not_resumed(tmp_path: Path) -> None:
    """Resuming seed 1's checkpoint while asking for seed 0 reports the wrong run."""
    runs = tmp_path / "runs"
    runs.mkdir()
    _run(runs, "20261213-090000_stage2-ae", seed=1)
    assert newest_finished(runs, family="ae", seed=0) is None
    assert newest_finished(runs, family="ae", seed=1) is not None


def test_a_completed_run_beats_one_the_guard_stopped(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    _run(runs, "20261213-090000_stage2-ae", budget_completed=True)
    _run(runs, "20261213-150000_stage2-ae", budget_completed=False, epochs=37)
    assert newest_finished(runs, family="ae").name == "20261213-090000_stage2-ae"


def test_the_family_filter_ignores_other_families(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    _run(runs, "20261213-090000_stage2-vae", family="vae")
    assert newest_finished(runs, pattern="*_stage2-ae", family="ae") is None


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_test_step_discovers_only_finished_runs(tree: Path, capsys) -> None:
    """S6 scores finished runs and says out loud what it refused to score."""
    evaluate = _load_script("evaluate_stage2")
    found = evaluate._discover(tree)
    assert [path.name for path in found] == ["20261213-090000_stage2-ae"]
    out = capsys.readouterr().out
    assert "20261213-140029_stage2-ae" in out
    assert "no results.json" in out


def test_the_table_never_lists_a_partial_run(tree: Path, capsys) -> None:
    """One row per family and seed, and the partial is not one of them."""
    evaluate = _load_script("evaluate_stage2")
    kept = evaluate._newest_per_model(evaluate._discover(tree), evaluate.logging.getLogger("t"))
    assert [path.name for path in kept] == ["20261213-090000_stage2-ae"]


def test_the_example_in_the_test_step_docstring_is_the_primary_checkpoint() -> None:
    """The default and the config make the last epoch the reported result.

    The example in the docstring passed ``--checkpoint best``, so the first thing a reader
    copied scored the alternative, and the tables it wrote would not have been the thesis's
    primary numbers. Any example showing the alternative has to say what it is.
    """
    evaluate = _load_script("evaluate_stage2")
    lines = (evaluate.__doc__ or "").splitlines()
    assert evaluate.parse_args([]).checkpoint == "last"
    primary = [line for line in lines if "evaluate_stage2.py --family ae" in line]
    assert primary, "the docstring has to show the primary path"

    for index, line in enumerate(lines):
        if "--checkpoint best" not in line:
            continue
        assert "not the primary" in lines[index - 1], line


def _load_notebook_helper(name: str):
    if str(NOTEBOOKS) not in sys.path:
        sys.path.insert(0, str(NOTEBOOKS))
    import importlib

    return importlib.import_module(name)


@pytest.mark.parametrize("helper", ["colab_helpers", "kaggle_helpers"])
def test_the_notebook_resume_helper_returns_the_finished_run(
    helper: str, tree: Path, capsys
) -> None:
    """S5 uses the same rule as the scripts, not its own glob."""
    module = _load_notebook_helper(helper)
    project = tree.parent.parent
    chosen = module.newest_resumable("ae", 0, project=project)
    assert chosen is not None
    assert chosen.name == "20261213-090000_stage2-ae"
    out = capsys.readouterr().out
    assert "20261213-140029_stage2-ae" in out
    assert "no results.json" in out


@pytest.mark.parametrize("helper", ["colab_helpers", "kaggle_helpers"])
def test_the_notebook_resume_helper_refuses_a_tree_of_partials(
    helper: str, tmp_path: Path
) -> None:
    runs = tmp_path / "outputs" / "runs"
    runs.mkdir(parents=True)
    _run(runs, "20261213-140029_stage2-ae", finished=False)
    module = _load_notebook_helper(helper)
    assert module.newest_resumable("ae", 0, project=tmp_path) is None


# -- a finished run of another recipe is not the run being asked for (audit 4) ------


def test_a_finished_run_of_another_recipe_is_not_resumed(tmp_path: Path) -> None:
    """The audit's case: the base amp-on run finished, and the new recipe must still train.

    The training cell skipped a family whenever any finished run of that family and
    seed existed. The base mixed-precision run was exactly such a run, so the
    approved recipe would have been skipped without a single epoch.
    """
    runs = tmp_path / "runs"
    runs.mkdir()
    run_dir = _run(runs, "20261213-090000_stage2-ae")
    summary = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    summary["recipe_fingerprint"] = "a" * 64
    (run_dir / "results.json").write_text(json.dumps(summary), encoding="utf-8")
    assert newest_finished(runs, family="ae", seed=0, recipe="b" * 64) is None
    assert newest_finished(runs, family="ae", seed=0, recipe="a" * 64) is not None
    # Without a recipe asked for, the old behaviour is unchanged: any finished run.
    assert newest_finished(runs, family="ae", seed=0) is not None


def test_a_truncated_results_json_is_not_a_finished_run(tmp_path: Path) -> None:
    """A session killed mid-write leaves a partial results.json, not a result."""
    runs = tmp_path / "runs"
    runs.mkdir()
    run_dir = _run(runs, "20261213-090000_stage2-ae")
    (run_dir / "results.json").write_text('{"family": "ae", "seed": 0, "epochs_', encoding="utf-8")
    assert classify(run_dir) == PARTIAL
    assert newest_finished(runs, family="ae", seed=0) is None


# ---------------------------------------------------------------------------
# a finished baseline-only pass is a result, not an interrupted run
# ---------------------------------------------------------------------------


def _baseline_pass(root: Path, name: str, *, ok: bool = True, incomplete=None, baseline_only: bool = True) -> Path:
    """A Stage 3 ``--baseline-only`` directory, as ``finish_run`` writes it."""
    run_dir = root / name
    run_dir.mkdir(parents=True)
    summary = {"stage": "stage3", "rows": {"yolo26s|none": {"images": 2557}}}
    if baseline_only:
        summary["baseline_only"] = True
    if incomplete is not None:
        summary["incomplete"] = incomplete
    (run_dir / "metadata.json").write_text(
        json.dumps({"stage": "stage3", "ok": ok, "summary": summary}), encoding="utf-8"
    )
    return run_dir


def test_a_finished_baseline_only_pass_is_not_reported_as_interrupted(tmp_path: Path) -> None:
    """The pass writes no stage3.json, and used to read as a run that never finished.

    Every later preflight said "a Stage 3 run with no stage3.json, so it never finished",
    which is the sentence the project uses for a directory that must not be trusted - so a
    completed twenty-minute measurement was reported as lost work.
    """
    run_dir = _baseline_pass(tmp_path, "20261215-101500_stage3", incomplete=[])

    assert classify(run_dir) == FINISHED
    assert run_dir not in partial_runs(tmp_path)
    assert summarise_runs(tmp_path)["analysis_complete"] == [run_dir]


def test_a_baseline_pass_with_a_row_missing_is_still_not_a_result(tmp_path: Path) -> None:
    run_dir = _baseline_pass(tmp_path, "20261215-101500_stage3", incomplete=["vae"])

    assert classify(run_dir) == PARTIAL


def test_a_failed_baseline_pass_is_not_a_result(tmp_path: Path) -> None:
    run_dir = _baseline_pass(tmp_path, "20261215-101500_stage3", ok=False)

    assert classify(run_dir) == PARTIAL


def test_a_restoration_stage3_run_still_needs_its_own_stage3_json(tmp_path: Path) -> None:
    """The baseline exemption must not make an interrupted Stage 3 run look finished."""
    run_dir = _baseline_pass(tmp_path, "20261215-101500_stage3", baseline_only=False)

    assert classify(run_dir) == PARTIAL
