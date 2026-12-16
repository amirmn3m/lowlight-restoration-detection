"""The smoke run must not inherit the real exclusion list.

``run_grid.py --smoke`` builds four synthetic ExDark frames and then converts them. The
committed exclusion list names ten frames of the real download, and
``src/data/exclusions.py`` refuses a list whose frames are not in the split instead of
applying the half it recognises - so a smoke run that inherited the list stopped at the
conversion step with an ``ExclusionError``. These tests hold the override in place.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

import run_grid
from src.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _smoke_args() -> argparse.Namespace:
    return argparse.Namespace(smoke=True, data_root=None, device="cpu")


def test_the_smoke_overrides_name_no_exclusion_list() -> None:
    """A smoke run's overrides say "no list", and say it only once."""
    items = run_grid.overrides(_smoke_args())
    named = [item for item in items if item.startswith("data.exdark.exclusions_file=")]
    assert named == ['data.exdark.exclusions_file=""']


def test_the_override_leaves_the_stage1_config_with_no_exclusions() -> None:
    """The key path is real: the override reaches the field the converter reads."""
    cfg = load_config(ROOT / "configs" / "stage1.yaml", ['data.exdark.exclusions_file=""'])
    assert cfg.data.exdark.exclusions_file == ""


def test_the_stage1_config_otherwise_names_the_committed_list() -> None:
    """And without the override the same config still names the list the real run applies."""
    cfg = load_config(ROOT / "configs" / "stage1.yaml", [])
    assert cfg.data.exdark.exclusions_file == "configs/exdark_excluded_images.json"
    assert (ROOT / cfg.data.exdark.exclusions_file).is_file()


def test_a_probe_that_fits_but_is_tight_says_so() -> None:
    """6 GB is the card this project is run on, and a step that fits is not a run that fits.

    The probe refuses only on an out-of-memory error, which is right: a step that fits is a
    fact. But a peak at 90 percent leaves nothing for the validation pass, for the allocator's
    fragmentation over a hundred epochs, or for the desktop's own use of the card, and the run
    then dies hours in. The warning is a sentence, not a refusal.
    """
    from run_grid import HEADROOM_WARNING_SHARE, headroom_warning

    gb = 1024 ** 3
    total = 6 * gb

    assert headroom_warning("gan", 0.5 * total, total) is None
    assert headroom_warning("gan", HEADROOM_WARNING_SHARE * total * 0.99, total) is None

    tight = headroom_warning("gan", HEADROOM_WARNING_SHARE * total, total)
    assert tight is not None
    assert "85 % of the card" in tight or "86 % of the card" in tight, tight
    assert "Close other GPU users" in tight

    # Nothing to compare against on the CPU, and nothing measured: no warning either way.
    assert headroom_warning("gan", 5.4 * gb, 0) is None
    assert headroom_warning("gan", 0.0, total) is None


def _mismatched_tree(root: Path, side: int = 800) -> Path:
    """A raw ExDark tree whose frames are all ``side`` px on the long side."""
    import numpy as np
    from PIL import Image

    images = root / "raw" / "exdark" / "JPEGImages" / "IMGS"
    images.mkdir(parents=True, exist_ok=True)
    for index in range(3):
        frame = np.full((side * 3 // 4, side, 3), 40, dtype=np.uint8)
        Image.fromarray(frame).save(images / f"2015_1000{index}.jpg")
    return root


def test_the_grid_refuses_a_working_size_the_split_does_not_support(tmp_path, monkeypatch) -> None:
    """Step 0 applies the rule the Colab preflight always did, on the script route too.

    run_grid.py never called the data gate, so a run started there could measure at a size the
    split does not support while the notebook route refused.
    """
    root = _mismatched_tree(tmp_path)
    monkeypatch.setattr(run_grid, "runs_root", lambda args: tmp_path / "runs")
    args = run_grid.parse_args(["--allow-cpu", "--data-root", str(root)])
    with pytest.raises(run_grid.StepFailed, match="points at 800 px"):
        run_grid._check_working_size(args)


def test_the_working_size_gate_can_be_passed_and_records_why(tmp_path, monkeypatch) -> None:
    """A gate he cannot pass on his own data would be a wall; the flag makes it a record."""
    import json

    root = _mismatched_tree(tmp_path)
    monkeypatch.setattr(run_grid, "runs_root", lambda args: tmp_path / "runs")
    args = run_grid.parse_args(
        ["--allow-cpu", "--data-root", str(root), "--allow-working-size-mismatch"]
    )
    run_grid._check_working_size(args)
    record = json.loads((tmp_path / "runs" / "working_size_override.json").read_text())
    assert record["configured_px"] == 640
    assert record["recommended_px"] == 800
    assert record["flag"] == "--allow-working-size-mismatch"
    assert "points at 800 px" in record["reason"]


def test_the_working_size_is_checked_again_once_the_data_is_on_disk(monkeypatch, tmp_path) -> None:
    """On a first run the raw tree does not exist at step 0, so step 1 re-checks it.

    He has not run the pipeline: at step 0 there is no raw ExDark tree, the gate says so and
    skips, and without a second call the working-size gate could never fire on the run that
    matters. The recorder keeps whether the tree existed at each call, so the assertion is
    about the order rather than the number of calls.
    """
    seen: list[bool] = []

    def record(args: argparse.Namespace) -> None:
        seen.append((run_grid.data_root(args) / "raw" / "exdark").is_dir())

    monkeypatch.setattr(run_grid, "_check_working_size", record)
    # stage1_step included: this test is about the order of the two working-size calls, and the
    # Stage 1 step would otherwise run a real detector on the synthetic tree here.
    for name in (
        "stage1_step",
        "probe_step",
        "training_step",
        "test_step",
        "stats_step",
        "figures_step",
    ):
        monkeypatch.setattr(run_grid, name, lambda *a, **k: None)
    monkeypatch.setattr(run_grid, "stage3_step", lambda args: None)
    monkeypatch.setattr(run_grid, "summarise", lambda *a, **k: None)

    argv = ["--smoke", "--data-root", str(tmp_path / "data")]
    assert run_grid.main(argv) == 0
    assert seen == [False, True], seen


def test_the_recipe_refusal_says_what_differs_not_only_what_to_do(monkeypatch) -> None:
    """The gate returned three things and the grid used two.

    expected_recipe_check hands back (ok, detail, fix). The grid raised with `fix` alone, so a
    refusal named the action and never said which setting had moved or which fingerprint it
    read - the one thing the person running it needs to decide whether the change was theirs.
    """
    import src.preflight as preflight
    import run_grid

    monkeypatch.setattr(
        preflight,
        "expected_recipe_check",
        lambda *a, **k: (False, "configs/x.yaml is recipe aaaa, not the approved bbbb", "Fix the config."),
    )

    class Args:
        smoke = False
        config = None
        override: list = []
        device = "cuda"

    with pytest.raises(run_grid.StepFailed) as excinfo:
        run_grid.training_step(Args())

    message = str(excinfo.value)
    assert "recipe aaaa, not the approved bbbb" in message
    assert "Fix the config." in message
