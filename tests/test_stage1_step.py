"""Stage 1 is a step of the pipeline, and it measures the split the config names.

The baseline the paper subtracts every restoration delta from used to be a manual
``scripts/run_baseline.py`` after the grid, and the archived copy of it was measured on a test
split the current code no longer uses: 2,563 frames, six of them duplicates of training images,
where today's config measures 2,557. A pipeline whose baseline comes from an earlier tree and
whose detection table comes from today's is comparing two different splits.

These tests hold the step's three behaviours: a stale converted tree is rebuilt before anything
is scored rather than refused, the data card is drawn before the baseline and the baseline rows
come from the run this step just wrote, and ``--skip-stage1`` leaves the step out.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

import run_grid
from src.config import load_config
from src.evaluate import converted_membership, membership_difference

ROOT = Path(__file__).resolve().parents[1]


def _smoke_args(tmp_path: Path) -> argparse.Namespace:
    return run_grid.parse_args(["--smoke", "--data-root", str(tmp_path / "data")])


def _real_args(tmp_path: Path) -> argparse.Namespace:
    """A run shaped like a real one: no --smoke, so the data card is part of the step.

    The exclusion list is emptied because the committed one names ten frames of the real ExDark
    download and this tree is synthetic; the conversion refuses a list it cannot apply.
    """
    return run_grid.parse_args(["--allow-cpu", "--data-root", str(tmp_path / "data")])


def _converted_tree(tmp_path: Path, *, smoke: bool = True) -> tuple[argparse.Namespace, Path]:
    """A synthetic tree, converted, with the config its overrides point at."""
    args = _smoke_args(tmp_path) if smoke else _real_args(tmp_path)
    run_grid.build_smoke_tree(run_grid.data_root(args))
    code = run_grid.child("convert_labels.py", run_grid.override_flags(args), args=args, step="convert")
    assert code == 0, "the smoke tree did not convert"
    cfg = load_config(ROOT / run_grid.CONFIG, run_grid.overrides(args))
    return args, cfg


def _membership(args: argparse.Namespace) -> dict | None:
    return run_grid.stage1_membership(args)


def test_a_converted_tree_that_is_the_split_is_left_alone(tmp_path: Path) -> None:
    """The common case: nothing is rebuilt, and the step says the tree is the split."""
    args, _cfg = _converted_tree(tmp_path)

    difference = _membership(args)

    assert difference is not None and difference["matches"], difference
    run_grid.reconvert_if_stale(args)


def test_a_stale_tree_is_reconverted_instead_of_refused(tmp_path: Path, capsys) -> None:
    """One frame the split does not name is enough to make the baseline's number wrong.

    ``_assert_membership`` refuses such a tree, and the refusal is right - but a person running
    one command should get a rebuilt tree, not a message telling them to run a script by hand.
    """
    args, cfg = _converted_tree(tmp_path)
    split = str(cfg.baseline.split)
    images = Path(cfg.paths.exdark_coco) / "images" / split
    victim = sorted(path for path in images.iterdir() if path.is_file())[0]
    victim.rename(images.parent / victim.name)

    stale = _membership(args)
    assert stale is not None and not stale["matches"], stale
    assert stale["missing"], stale

    run_grid.reconvert_if_stale(args)

    repaired = _membership(args)
    assert repaired is not None and repaired["matches"], repaired
    assert victim.is_file(), "the conversion did not put the frame back"
    said = capsys.readouterr().out
    assert "reconverting" in said, said


def test_a_frame_the_split_does_not_name_is_dropped_by_the_reconversion(tmp_path: Path) -> None:
    """The other direction: an exclusion added after the conversion leaves a frame behind."""
    args, cfg = _converted_tree(tmp_path)
    split = str(cfg.baseline.split)
    images = Path(cfg.paths.exdark_coco) / "images" / split
    labels = Path(cfg.paths.exdark_coco) / "labels" / split
    original = sorted(path for path in images.iterdir() if path.is_file())[0]
    intruder = images / "2015_99999.jpg"
    intruder.write_bytes(original.read_bytes())
    (labels / "2015_99999.txt").write_text(
        (labels / f"{original.stem}.txt").read_text(encoding="utf-8"), encoding="utf-8"
    )

    stale = _membership(args)
    assert stale is not None and stale["extra"], stale

    run_grid.reconvert_if_stale(args)

    assert not intruder.is_file(), "the frame the split does not name is still in the tree"
    assert converted_membership(load_config(ROOT / run_grid.CONFIG, run_grid.overrides(args)), split)


def test_the_data_card_and_the_baseline_are_written_by_this_step(tmp_path: Path, monkeypatch) -> None:
    """Order and provenance: card, then baseline, and the table is the run just written.

    The children are recorded rather than run: the baseline needs the detector and a dataset,
    and what is under test here is the step's own sequence and the run directory it returns.
    """
    original = run_grid.overrides
    monkeypatch.setattr(
        run_grid,
        "overrides",
        lambda a: [
            *original(a),
            'data.exdark.exclusions_file=""',
            f"outputs.root={(tmp_path / 'outputs').as_posix()}",
        ],
    )
    args, _cfg = _converted_tree(tmp_path, smoke=False)
    runs = run_grid.runs_root(args)
    calls: list[str] = []

    def fake_child(script: str, argv: list[str], *, args: argparse.Namespace, step: str) -> int:
        calls.append(script)
        if script == "make_data_card.py":
            run_dir = runs / "20260101-000001_datacard"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "figures").mkdir(exist_ok=True)
            (run_dir / "figures" / "fig_class_counts.png").write_bytes(b"png")
        elif script == "run_baseline.py":
            run_dir = runs / "20260101-000002_baseline"
            run_dir.mkdir(parents=True, exist_ok=True)
            for name in ("results.json", "results.csv", "summary.md"):
                (run_dir / name).write_text("{}", encoding="utf-8")
            # A real run measures every configured detector and keeps the cross-check.
            assert "--models" not in argv and "--no-cross-check" not in argv, argv
        return 0

    monkeypatch.setattr(run_grid, "child", fake_child)

    run_dir = run_grid.stage1_step(args)

    assert calls == ["make_data_card.py", "run_baseline.py"], calls
    assert run_dir.name.endswith("_baseline")
    assert (run_dir / "summary.md").is_file()


def test_the_data_card_is_skipped_in_a_smoke_run_and_the_baseline_is_not(
    tmp_path: Path, monkeypatch
) -> None:
    """A smoke run has four synthetic frames and no dataset to describe, but the step still runs."""
    args, _cfg = _converted_tree(tmp_path)
    runs = run_grid.runs_root(args)
    calls: list[str] = []

    def fake_child(script: str, argv: list[str], *, args: argparse.Namespace, step: str) -> int:
        calls.append(script)
        run_dir = runs / "20260101-000002_baseline"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "results.json").write_text("{}", encoding="utf-8")
        return 0

    monkeypatch.setattr(run_grid, "child", fake_child)

    run_grid.stage1_step(args)

    assert calls == ["run_baseline.py"], calls


def test_skip_stage1_leaves_the_step_out(monkeypatch, tmp_path: Path) -> None:
    """The flag exists so a run can leave the baseline to an earlier one, and it says so."""
    called: list[bool] = []

    def record(args: argparse.Namespace) -> None:
        called.append(True)

    monkeypatch.setattr(run_grid, "stage1_step", record)
    for name in ("probe_step", "training_step", "test_step", "stats_step", "figures_step"):
        monkeypatch.setattr(run_grid, name, lambda *a, **k: None)
    monkeypatch.setattr(run_grid, "stage3_step", lambda args: None)
    monkeypatch.setattr(run_grid, "summarise", lambda *a, **k: None)

    assert run_grid.main(["--smoke", "--skip-stage1", "--data-root", str(tmp_path / "data")]) == 0
    assert called == []


def test_the_closing_summary_names_the_stage1_run_and_not_the_archive(tmp_path: Path, capsys) -> None:
    """A path is what makes the table checkable; the archive must not be where it points."""
    runs = tmp_path / "runs"
    run_dir = runs / "20260101-000002_baseline"
    run_dir.mkdir(parents=True)
    for name in ("summary.md", "results.csv"):
        (run_dir / name).write_text("x", encoding="utf-8")

    args = run_grid.parse_args(["--smoke", "--data-root", str(tmp_path / "data")])
    run_grid.summarise(args, None, run_dir, [], 0.0)

    said = capsys.readouterr().out
    assert str(run_dir / "summary.md") in said
    assert "archive" in said, "the summary does not say that archive/ is not the source"


def test_the_stage1_step_refuses_a_run_with_no_results(tmp_path: Path, monkeypatch) -> None:
    """A baseline that wrote nothing must not become a table in the paper."""
    args, _cfg = _converted_tree(tmp_path)

    monkeypatch.setattr(run_grid, "child", lambda *a, **k: 0)

    with pytest.raises(run_grid.StepFailed, match="no run directory holding a results.json"):
        run_grid.stage1_step(args)


def test_nothing_in_the_pipeline_reads_the_archived_stage1_runs() -> None:
    """``archive/stage1-2026-12-12/`` is a record and a test fixture, never an input.

    It holds the runs of 12 December, measured on a split this code no longer uses. A table that
    took one number from it and another from a fresh run would mix two splits in one column, which
    is the failure this test exists to make impossible: no module the pipeline runs may name the
    archive at all. Tests may, because a fixture is not a measurement.
    """
    offenders: list[str] = []
    for folder in ("scripts", "src"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if "archive/stage1" in text:
                offenders.append(str(path.relative_to(ROOT)))
    assert offenders == [], f"these modules name the archived Stage 1 runs: {offenders}"
    driver = (ROOT / "run_grid.py").read_text(encoding="utf-8")
    assert "archive/stage1" not in driver.replace("archive/stage1-2026-12-12/` is a record", "")


def test_the_step_numbers_run_in_order_without_a_gap() -> None:
    """The banner numbers are what a person reads in a long log, so they count the steps."""
    import re

    source = (ROOT / "run_grid.py").read_text(encoding="utf-8")
    numbers = [int(match) for match in re.findall(r'banner\("(\d+)"', source)]
    # A number may be repeated - the skip branch re-banners step 2 - so the first appearance of
    # each number is what has to count up from 1 with no gap.
    first_seen: list[int] = []
    for number in numbers:
        if number not in first_seen:
            first_seen.append(number)
    assert first_seen == list(range(0, len(first_seen))), numbers
