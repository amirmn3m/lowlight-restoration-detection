"""The two defects from the first real Stage 3/4 report, as tests.

1. The yolo11s mAP@0.5:0.95 table repeated its mAP@0.5 rows exactly. The two
   per-image scores were computed by two calls, and the second never passed the
   ten COCO thresholds, so it returned the ap50 number under the ap95 name. The
   tests below fail on that duplication from data where the two metrics must
   differ, and the guard refuses a single-threshold "ap95" outright.

2. Completion was judged by one filename, so a finished Stage 3 or Stage 4 run
   was reported as interrupted. Completion is now a property of the run's own
   type, and these tests cover each type, complete and truncated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.metrics import COCO_IOU_THRESHOLDS, ImageRecord
from src.evaluate import ClassResult, VariantResult, _markdown_summary
from src.config import load_config
from src.runs import (
    FINISHED,
    PARTIAL,
    classify,
    partial_runs,
    run_kind,
    summarise_runs,
)
from src.stats import per_image_ap, per_image_scores

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


# --------------------------------------------------------------------------
# 1. the metric duplication
# --------------------------------------------------------------------------


def _record(name: str, *, iou: float) -> ImageRecord:
    """One ground-truth box and one prediction overlapping it at a chosen IoU.

    IoU 1.0 scores on every threshold; IoU 0.6 scores at 0.5 and fails at 0.75 and
    above, which is exactly the case where mAP@0.5 and mAP@0.5:0.95 must differ.
    """
    gt = np.asarray([[0.0, 0.0, 100.0, 100.0]])
    # A nested box, so the IoU is exactly the area ratio.
    side = 100.0 * float(np.sqrt(iou))
    pred = np.asarray([[0.0, 0.0, side, side]])
    return ImageRecord(
        image_id=name,
        gt_boxes=gt,
        gt_classes=np.asarray([3]),
        pred_boxes=pred,
        pred_classes=np.asarray([3]),
        pred_scores=np.asarray([0.9]),
        brightness=0.15,
        image_area=100.0 * 100.0,
    )


def test_ap95_is_not_ap50_when_the_thresholds_say_so() -> None:
    records = [_record("a", iou=1.0), _record("b", iou=0.6), _record("c", iou=0.55)]
    ap50 = per_image_ap(records, classes=[3], thresholds=(0.5,), metric="ap50")
    ap95 = per_image_ap(records, classes=[3], thresholds=COCO_IOU_THRESHOLDS, metric="ap95")
    assert np.all(np.isfinite(ap50)) and np.all(np.isfinite(ap95))
    # The two-frame IoU 0.6 prediction scores fully at 0.5 and mostly fails above it.
    assert ap95[1] < ap50[1] - 0.2
    assert not np.allclose(ap50, ap95), "the two metrics came back identical"


def test_per_image_scores_reports_the_two_metrics_differently() -> None:
    records = [_record("a", iou=1.0), _record("b", iou=0.6), _record("c", iou=0.55)]
    scores = per_image_scores(records, classes=[3])
    assert set(scores) == {"map50", "map50_95"}
    assert not np.allclose(scores["map50"], scores["map50_95"]), (
        "per_image_scores returned the same numbers for mAP@0.5 and mAP@0.5:0.95, "
        "which is the yolo11s duplication"
    )
    assert scores["map50_95"].mean() < scores["map50"].mean()


def test_a_single_threshold_cannot_be_called_ap95() -> None:
    """The exact call that produced the duplicated table now raises."""
    records = [_record("a", iou=0.9)]
    with pytest.raises(ValueError, match="ten COCO thresholds"):
        per_image_ap(records, classes=[3], thresholds=(0.5,), metric="ap95")


def test_an_unknown_metric_name_is_refused() -> None:
    with pytest.raises(ValueError, match="ap50"):
        per_image_ap([_record("a", iou=0.9)], classes=[3], metric="map")


# --------------------------------------------------------------------------
# 2. completion is a property of the run's type
# --------------------------------------------------------------------------


def _dir(root: Path, name: str, files: tuple[str, ...] = ()) -> Path:
    path = root / name
    path.mkdir(parents=True)
    for relative in files:
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative.endswith(".json"):
            target.write_text(json.dumps({"stage": name}), encoding="utf-8")
        else:
            target.write_bytes(b"x")
    return path


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    root = tmp_path / "outputs" / "runs"
    root.mkdir(parents=True)
    _dir(root, "20261213-090000_stage2-ae", ("last.pt", "history.csv", "results.json"))
    _dir(root, "20261213-140029_stage2-ae", ("last.pt", "history.csv"))
    _dir(root, "20261213-160000_stage3", ("stage3.json", "stage3_table.md"))
    _dir(root, "20261213-161000_stage3", ("row.json",))
    _dir(root, "20261213-162000_stage3-grid", ("figures/fig_stage3_grid.png",))
    _dir(root, "20261213-163000_stage4", ("stats.json", "stats.md"))
    _dir(root, "20261213-164000_stage2-test", ("test_results.json",))
    return root


def test_a_completed_stage3_run_is_never_called_interrupted(runs: Path) -> None:
    assert classify(runs / "20261213-160000_stage3") == FINISHED
    assert classify(runs / "20261213-162000_stage3-grid") == FINISHED
    assert classify(runs / "20261213-163000_stage4") == FINISHED
    assert classify(runs / "20261213-164000_stage2-test") == FINISHED
    summary = summarise_runs(runs)
    names = [path.name for path in summary["interrupted"] + summary["analysis_interrupted"]]
    assert "20261213-160000_stage3" not in names
    assert "20261213-162000_stage3-grid" not in names
    assert "20261213-163000_stage4" not in names
    assert len(summary["analysis_complete"]) == 4


def test_a_truncated_stage3_run_is_still_interrupted(runs: Path) -> None:
    """A Stage 3 directory with a row but no stage3.json did not finish."""
    assert classify(runs / "20261213-161000_stage3") == PARTIAL
    summary = summarise_runs(runs)
    assert "20261213-161000_stage3" in [path.name for path in summary["analysis_interrupted"]]
    reasons = [item for item in partial_runs(runs)]
    assert runs / "20261213-161000_stage3" in reasons


def test_the_summary_names_the_types_it_found(runs: Path) -> None:
    summary = summarise_runs(runs)
    line = summary["line"]
    assert "finished" in line and "interrupted" in line and "analysis runs complete" in line
    assert summary["by_kind"]["Stage 2 training run"] == 2
    assert summary["by_kind"]["Stage 3 run"] == 2
    assert summary["by_kind"]["Stage 4 statistics run"] == 1
    assert len(summary["finished"]) == 1
    assert len(summary["interrupted"]) == 1
    assert len(summary["analysis_complete"]) == 4
    assert len(summary["analysis_interrupted"]) == 1


def test_the_kind_and_its_marker_come_from_the_directory_name(runs: Path) -> None:
    assert run_kind(runs / "20261213-090000_stage2-ae")[1] == ("results.json",)
    assert run_kind(runs / "20261213-164000_stage2-test")[1] == ("test_results.json",)
    assert run_kind(runs / "20261213-160000_stage3")[1] == ("stage3.json",)
    assert run_kind(runs / "20261213-162000_stage3-grid")[1] == ("figures/fig_stage3_grid.png",)
    assert run_kind(runs / "20261213-163000_stage4")[1] == ("stats.json",)


def test_the_notebook_helper_agrees_with_the_scripts(runs: Path) -> None:
    if str(NOTEBOOKS) not in sys.path:
        sys.path.insert(0, str(NOTEBOOKS))
    import importlib

    helpers = importlib.import_module("colab_helpers")
    summary = helpers.classify_runs(project=runs.parent.parent)
    assert len(summary["analysis_complete"]) == 4
    assert len(summary["interrupted"]) == 1
    assert any("stage3" in reason for reason in summary["reasons"])


# --------------------------------------------------------------------------
# 3. the fingerprint reaches stdout
# --------------------------------------------------------------------------


def test_make_lol_split_prints_the_fingerprint(tmp_path: Path) -> None:
    """The split counts and fingerprint must be visible without the log."""
    import subprocess

    from src.data.synthetic import build_synthetic_lol

    data_root = tmp_path / "data"
    build_synthetic_lol(data_root / "raw" / "lol" / "lol_dataset", train_pairs=9, val_pairs=3, size=(64, 48))
    out = tmp_path / "split.json"
    command = [
        sys.executable, "scripts/make_lol_split.py",
        "--out", str(out), "--val-count", "3",
        "--override", f"paths.data_root={data_root}",
    ]
    written = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert written.returncode == 0, written.stdout + written.stderr
    assert "fingerprint" in written.stdout
    assert "6 train, 3 validation" in written.stdout

    checked = subprocess.run(
        command + ["--check"], cwd=str(ROOT), capture_output=True, text=True, timeout=120
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert "matches the data" in checked.stdout
    assert "fingerprint" in checked.stdout


def test_verify_data_prints_its_summary_and_every_failure(tmp_path: Path) -> None:
    """A failing verification must say which check failed on stdout, not only exit 1."""
    import subprocess

    empty = tmp_path / "empty-data"
    (empty / "raw").mkdir(parents=True)
    result = subprocess.run(
        [sys.executable, "scripts/verify_data.py", "--override", f"paths.data_root={empty}"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 1, "verification of an empty data root should fail"
    assert "check(s)" in result.stdout and "error(s)" in result.stdout
    assert "[ERROR]" in result.stdout, "the failing check was only in the log"


# --------------------------------------------------------------------------
# 4. skipped optimizer steps are counted, not hidden
# --------------------------------------------------------------------------


def test_a_non_finite_gradient_is_counted_as_a_skipped_step() -> None:
    """GradScaler drops such a step; the counter must show it."""
    import torch

    from src.train import _grad_step

    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    total = (model.weight * float("inf")).sum()
    norm, applied = _grad_step(total, optimizer, scaler, model, None)
    assert applied is False
    assert not np.isfinite(norm)
    # With the scaler disabled there is no protection at all: the step is applied and
    # the weights go NaN. The counter is then the only warning, which is why it is
    # recorded rather than left to a silent skip that may never happen.
    assert not torch.isfinite(model.weight).all()


def test_a_finite_gradient_is_counted_as_applied() -> None:
    import torch

    from src.train import _grad_step

    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    norm, applied = _grad_step(model.weight.pow(2).sum(), optimizer, scaler, model, 1.0)
    assert applied is True
    assert np.isfinite(norm) and norm > 0


def test_the_history_records_skips_and_the_amp_scale(tmp_path: Path) -> None:
    """A run's own record must say how many steps it actually took."""
    from src.config import load_config as _load
    from src.data.synthetic import build_synthetic_lol
    from src.logging_utils import get_logger
    from src.train import train_family

    data_root = tmp_path / "data"
    build_synthetic_lol(
        data_root / "raw" / "lol" / "lol_dataset", train_pairs=4, val_pairs=2, size=(64, 48)
    )
    cfg = _load(
        ROOT / "configs" / "stage2.yaml",
        [
            f"paths.data_root={data_root}", "device=cpu", "num_workers=0",
            "stage2.restoration.batch=2", "stage2.restoration.eval_batch=2",
            "stage2.restoration.data.patch_size=32", "stage2.restoration.data.split_file=\"\"",
            "stage2.restoration.data.val_count=2", "stage2.restoration.preview_images=0",
            "stage2.restoration.epochs=1", "stage2.restoration.loss.perceptual_pretrained=false",
            "stage2.restoration.eval_lpips=false",
        ],
    )
    result = train_family("ae", 0, cfg, get_logger("test"), tmp_path / "run")
    history = json.loads(Path(result["history"]).read_text())
    row = history[-1]
    assert "train_skipped" in row and row["train_skipped"] == 0.0
    assert "train_amp_scale" in row and row["train_amp_scale"] == 1.0
    assert result["skipped_steps"] == 0
    assert result["steps_attempted"] >= 1


def test_the_brightness_table_renders_the_bins_it_computed(tmp_path: Path) -> None:
    """The stratum tables indexed their bin rows by label, and the rows are a list.

    ``found.strata[kind][row["bin"]]`` raised ``TypeError: list indices must be integers``
    on any run whose strata held a row, which is every run over a real split: the smoke tree's
    bins are empty, so the slow test that renders this report never reached the line. The
    report now finds the bin's row and prints its number, which is what this holds it to.
    """
    entry = ClassResult(
        exdark_class="dog",
        coco_class="dog",
        coco_id=18,
        instances=4,
        ap50=0.2345,
        ap50_95=0.1234,
        ap50_low=0.2000,
        ap50_high=0.2700,
        ap50_95_low=0.1000,
        ap50_95_high=0.1400,
        precision=0.5,
        precision_low=0.4,
        precision_high=0.6,
        recall=0.5,
        recall_low=0.4,
        recall_high=0.6,
    )
    variant = VariantResult(
        model="yolo26s",
        role="primary",
        weights="yolo26s.pt",
        preprocessing="none",
        parameters=11100000,
        gflops=28.4,
        images=2,
        instances=4,
        map50=0.2345,
        map50_95=0.1234,
        map50_low=0.2000,
        map50_high=0.2700,
        map50_95_low=0.1000,
        map50_95_high=0.1400,
        classes=[entry],
        strata={
            "brightness": [
                {
                    "bin": "dark",
                    "lower": 0.0,
                    "upper": 0.1,
                    "objects": 2,
                    "map50": 0.1987,
                    "map50_low": 0.1500,
                    "map50_high": 0.2400,
                    "resamples": 10,
                    "empty_resamples": 0,
                }
            ],
            "size": [],
        },
        speed={"inference": 11.5},
    )
    config = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "stage1.yaml",
        [f"paths.data_root={tmp_path}", f"outputs.root={tmp_path / 'outputs'}", "device=cpu"],
    )

    text = _markdown_summary(
        [variant], config, {"dog": 4}, {"iterations": 10, "confidence": 0.95, "seed": 1, "unit": "image"}
    )

    assert "## By image brightness - yolo26s" in text
    assert "| 0.00-0.10 | 2 | 0.1987 |" in text


def test_the_printed_decimals_round_half_up_like_a_reader_rounds() -> None:
    """0.6715 prints as 0.672, not 0.671.

    Python's ``f"{0.6715:.3f}"`` gives 0.671 because the float nearest 0.6715 sits a hair below
    the decimal half-way point. A reader of the stored value rounds it to 0.672, and so did the
    archived 12 December summary - so a report formatted the Python way cannot be reproduced
    from its own records at that cell.
    """
    from src.evaluate import _fixed

    assert _fixed(0.6715) == "0.672"
    assert _fixed(0.6714) == "0.671"
    assert _fixed(0.650888, 4) == "0.6509"
    assert _fixed(0.5) == "0.500"


def test_the_archived_summary_cell_is_reproducible_from_its_own_record() -> None:
    """The one cell the archive re-derivation could not reproduce, pinned end to end.

    yolo11s on none, class ``people``, recall low: the record stores 0.6715 and the archived
    summary prints 0.672. The report's own formatter has to produce that string from that
    number, or the archive is not checkable against the code that made it.
    """
    import pandas as pd

    from src.evaluate import _interval_cell

    root = Path(__file__).resolve().parents[1]
    archive = root / "archive" / "stage1-2026-12-12" / "20261212-113742_baseline"
    frame = pd.read_csv(archive / "results.csv")
    row = frame[
        (frame["level"] == "class")
        & (frame["class"] == "people")
        & (frame["model"] == "yolo11s")
        & (frame["preprocessing"] == "none")
    ].iloc[0]
    assert float(row["recall_low"]) == pytest.approx(0.6715)
    cell = _interval_cell(row["recall"], row["recall_low"], row["recall_high"])
    summary = (archive / "summary.md").read_text(encoding="utf-8")
    assert cell in summary, f"the report renders {cell!r}, which the archived summary does not print"
