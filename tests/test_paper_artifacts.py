"""The four paper artifacts are checked here, on tiny synthetic inputs.

The scripts these tests cover produce tables a paper quotes: the capacity claim, the
minimum detectable effect, the failure cases and the compute table. A wrong number in one
of them is worse than a missing table, so each one is exercised on an input whose answer
is known by hand, and the two refusals that matter are pinned: the capacity script must
say the claim does not hold when it does not, and the MDE must not report the effect the
study already measured as its own resolution.

Nothing here needs the datasets, a GPU or a Stage 3 run: the record-level tests build
:class:`src.metrics.ImageRecord` objects directly, and the runtime test writes the two
files it reads.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from src.metrics import ImageRecord

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def load(name: str):
    """Import a script by path, the way the grid invokes it."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------------------------
# a) the capacity table
# ---------------------------------------------------------------------------------------------
class OneConv(nn.Module):
    """A single 3x3 convolution, so the MAC count has a hand-checkable answer."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)

    def forward(self, frame: torch.Tensor) -> torch.Tensor:  # noqa: D102 - a test double
        return self.conv(frame)


def test_macs_of_one_convolution_are_counted_exactly() -> None:
    """8 output channels x 3 input channels x 9 taps x 32 x 32 positions."""
    module = load("make_capacity_table")
    measured = module.count_macs(OneConv(), (32, 32))
    assert measured["macs"] == 8 * 3 * 9 * 32 * 32
    assert measured["by_kind"] == {"conv": 8 * 3 * 9 * 32 * 32, "linear": 0}
    assert measured["layers"] == {"conv": 1, "linear": 0}


def test_a_two_frame_module_is_counted_as_two_frames() -> None:
    """The conditional discriminator takes two frames, and the count must not assume one."""

    class Pair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(6, 4, kernel_size=1)

        def forward(self, low: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
            return self.conv(torch.cat([low, candidate], dim=1))

    module = load("make_capacity_table")
    measured = module.count_macs(Pair(), (8, 8), frames=2)
    assert measured["macs"] == 4 * 6 * 8 * 8


def test_the_capacity_script_says_when_the_claim_does_not_hold() -> None:
    """A spread outside the tolerance must be reported as a failure, not smoothed over."""
    module = load("make_capacity_table")
    budget = {
        "counts": {"ae": 100, "vae": 130, "gan": 100},
        "min": 100,
        "max": 130,
        "spread": 0.30,
        "tolerance": 0.05,
        "within_tolerance": False,
    }
    rows = [
        {"family": "ae", "parameters": 100, "macs": 10, "in_budget": True},
        {"family": "vae", "parameters": 130, "macs": 10, "in_budget": True},
        {"family": "gan", "parameters": 100, "macs": 10, "in_budget": True},
    ]
    text = module.capacity_markdown(rows, budget, 0.0, 0.05, (640, 480), False)
    assert "does not hold" in text
    assert "30.00%" in text


def test_the_capacity_script_says_when_it_does_hold() -> None:
    """The other side of the same sentence, so the verdict is not hard-coded."""
    module = load("make_capacity_table")
    budget = {
        "counts": {"ae": 100, "vae": 101, "gan": 100},
        "min": 100,
        "max": 101,
        "spread": 0.01,
        "tolerance": 0.05,
        "within_tolerance": True,
    }
    rows = [
        {"family": "ae", "parameters": 100, "macs": 10, "in_budget": True},
        {"family": "vae", "parameters": 101, "macs": 10, "in_budget": True},
        {"family": "gan", "parameters": 100, "macs": 10, "in_budget": True},
    ]
    text = module.capacity_markdown(rows, budget, 0.005, 0.05, (640, 480), True)
    assert "Capacity is matched" in text
    assert "does not hold" not in text


def test_a_frame_that_the_backbone_cannot_encode_is_refused() -> None:
    """Three down stages need a size divisible by eight; 641 is not a frame size here."""
    module = load("make_capacity_table")

    class Args:
        size = "641x481"

    with pytest.raises(SystemExit):
        module.frame_size(Args(), cfg=None)


# ---------------------------------------------------------------------------------------------
# b) the minimum detectable effect
# ---------------------------------------------------------------------------------------------
def test_the_normal_quantile_matches_the_published_values() -> None:
    """z(0.975) and z(0.80) are the two numbers the formula multiplies the sd by."""
    module = load("make_mde")
    assert module.normal_quantile(0.975) == pytest.approx(1.959964, abs=1e-5)
    assert module.normal_quantile(0.80) == pytest.approx(0.841621, abs=1e-5)


def test_the_analytic_mde_is_the_formula() -> None:
    """(z(1-a/2) + z(power)) * sd / sqrt(n), with nothing else folded in."""
    module = load("make_mde")
    expected = (1.959964 + 0.841621) * 0.30 / math.sqrt(2563)
    assert module.analytic_mde(0.30, 2563, alpha=0.05, power=0.80) == pytest.approx(
        expected, rel=1e-4
    )


def test_a_bigger_design_detects_a_smaller_effect() -> None:
    """Four times the pairs halves the MDE, which is the property a reader relies on."""
    module = load("make_mde")
    small = module.analytic_mde(0.3, 500)
    large = module.analytic_mde(0.3, 2000)
    assert large == pytest.approx(small / 2.0, rel=1e-9)


def test_the_simulated_mde_agrees_with_the_analytic_one_on_normal_data() -> None:
    """On a clean normal sample the signed-rank MDE should be close to the t approximation."""
    module = load("make_mde")
    differences = np.random.default_rng(0).normal(0.0, 0.3, 600)
    analytic = module.analytic_mde(0.3, 600, alpha=0.05, power=0.80)
    simulated = module.simulated_mde(
        differences, alpha=0.05, power=0.80, replicates=120, steps=14, seed=1
    )
    assert simulated["mde"] == pytest.approx(analytic, rel=0.35)
    # The construction's own check: on centred differences the power at a zero shift is
    # about alpha, not about one.
    assert simulated["power_at_zero"] <= 0.25


def test_the_simulated_mde_does_not_report_the_observed_effect_as_the_resolution() -> None:
    """An arm that lost 0.2 mAP must not report an MDE of nearly zero."""
    module = load("make_mde")
    differences = np.random.default_rng(2).normal(-0.2, 0.3, 600)
    simulated = module.simulated_mde(
        differences, alpha=0.05, power=0.80, replicates=120, steps=14, seed=1
    )
    analytic = module.analytic_mde(0.3, 600, alpha=0.05, power=0.80)
    assert simulated["mde"] > 0.4 * analytic


def test_a_row_with_a_non_finite_pair_is_refused() -> None:
    """A frame with no ground truth has no AP, and the row says so instead of averaging."""
    module = load("make_mde")
    arm = {
        "detector": "yolo26s",
        "arm": "ae(seed=0)",
        "baseline": "none",
        "pairs": 3,
        "differences": {"map50": np.array([0.1, np.nan, -0.2])},
        "zeros": {"map50": 0},
        "non_finite": {"map50": 1},
    }
    row = module.mde_row(arm, "map50", alpha=0.05, power=0.8, replicates=10, steps=4, seed=0)
    assert row["status"].startswith("not evaluable")
    assert "sd" not in row


def test_an_arm_with_no_variance_is_refused() -> None:
    """A restorer that changed nothing gives no variance to size a design on."""
    module = load("make_mde")
    arm = {
        "detector": "yolo26s",
        "arm": "zero_dce",
        "baseline": "none",
        "pairs": 3,
        "differences": {"map50": np.array([0.0, 0.0, 0.0])},
        "zeros": {"map50": 3},
        "non_finite": {"map50": 0},
    }
    row = module.mde_row(arm, "map50", alpha=0.05, power=0.8, replicates=10, steps=4, seed=0)
    assert row["status"].startswith("not evaluable")


# ---------------------------------------------------------------------------------------------
# c) the failure cases
# ---------------------------------------------------------------------------------------------
def record(image_id: str, *, matched: bool, gt: int = 1) -> ImageRecord:
    """One frame whose single ground-truth box is either found or not."""
    boxes = np.array([[10.0, 10.0, 50.0, 50.0]] * gt)
    classes = np.zeros(gt, dtype=np.int64)
    if matched:
        pred_boxes = boxes + 0.5
        pred_classes = classes.copy()
        scores = np.full(gt, 0.9)
    else:
        pred_boxes = np.zeros((0, 4))
        pred_classes = np.zeros(0, dtype=np.int64)
        scores = np.zeros(0)
    return ImageRecord(
        image_id=image_id,
        gt_boxes=boxes,
        gt_classes=classes,
        pred_boxes=pred_boxes,
        pred_classes=pred_classes,
        pred_scores=scores,
        brightness=0.1,
        image_area=640.0 * 480.0,
    )


def test_the_failure_table_ranks_the_frame_that_lost_most_first() -> None:
    """Two objects lost beats one, and the ranking is what the figure is drawn from."""
    module = load("find_failure_cases")
    baseline = [record("a", matched=True), record("b", matched=True, gt=2), record("c", matched=True)]
    restored = [record("a", matched=False), record("b", matched=False, gt=2), record("c", matched=True)]
    result = module.arm_failures(
        "ae(seed=0)",
        "yolo26s",
        "none",
        baseline,
        restored,
        classes=[0],
        frames={},
    )
    rows = result["rows"]
    assert [row["image_id"] for row in rows][0] == "b"
    assert rows[0]["lost"] == 2
    assert result["summary"]["instances_lost"] == 3
    assert result["summary"]["images_losing"] == 2


def test_lost_and_gained_are_counts_and_never_negative() -> None:
    """A sign error here would print "gained -333" in a table a reader checks at a glance."""
    module = load("find_failure_cases")
    baseline = [record("a", matched=True), record("b", matched=False)]
    restored = [record("a", matched=False), record("b", matched=True)]
    result = module.arm_failures("ae", "yolo26s", "none", baseline, restored, classes=[0], frames={})
    for row in result["rows"]:
        assert row["lost"] >= 0
        assert row["gained"] >= 0
    assert result["summary"]["instances_lost"] == 1
    assert result["summary"]["instances_gained"] == 1
    assert result["summary"]["instances_net"] == 0


def test_a_frame_that_is_not_on_disk_is_marked_rather_than_dropped() -> None:
    """The results and the dataset do not always travel together, and the row says which."""
    module = load("find_failure_cases")
    baseline = [record("a", matched=True)]
    restored = [record("a", matched=False)]
    result = module.arm_failures("ae", "yolo26s", "none", baseline, restored, classes=[0], frames={})
    row = result["rows"][0]
    assert row["frame_on_disk"] is False
    assert row["frame_path"] == ""
    assert result["summary"]["frames_missing"] == 1


def test_a_row_measured_on_other_frames_is_refused() -> None:
    """A paired table on different frames is not a paired table."""
    module = load("find_failure_cases")
    with pytest.raises(ValueError):
        module.arm_failures(
            "ae",
            "yolo26s",
            "none",
            [record("a", matched=True)],
            [record("z", matched=True)],
            classes=[0],
            frames={},
        )


# ---------------------------------------------------------------------------------------------
# d) the runtime and cost table
# ---------------------------------------------------------------------------------------------
def write_run(root: Path, name: str, metadata: dict, **files) -> Path:
    """A run directory with the files the table reads."""
    run = root / name
    run.mkdir(parents=True)
    (run / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    for filename, payload in files.items():
        (run / filename).write_text(json.dumps(payload), encoding="utf-8")
    return run


def test_a_gpu_run_is_counted_in_gpu_hours_and_a_cpu_run_is_not(tmp_path: Path) -> None:
    """GPU hours are the wall clock of a run whose device was a GPU, and nothing else."""
    module = load("make_runtime_table")
    gpu = write_run(
        tmp_path,
        "20261215-010101_stage2-ae",
        {
            "stage": "stage2-ae",
            "started_at": "2026-12-15T01:01:01+02:00",
            "finished_at": "2026-12-15T02:01:01+02:00",
            "duration_seconds": 3600.0,
            "device": "cuda",
            "ok": True,
            "environment": {"gpu": {"devices": [{"name": "Tesla T4", "total_memory_gb": 15.6}]}},
        },
        **{"results.json": {"device": "cuda:0"}},
    )
    cpu = write_run(
        tmp_path,
        "20261215-030000_stage4",
        {
            "stage": "stage4",
            "started_at": "2026-12-15T03:00:00+02:00",
            "finished_at": "2026-12-15T03:00:30+02:00",
            "duration_seconds": 30.0,
            "device": "cpu",
            "ok": True,
        },
    )
    gpu_record = module.run_record(gpu)
    cpu_record = module.run_record(cpu)
    assert gpu_record["gpu_hours"] == pytest.approx(1.0)
    assert gpu_record["device"] == "cuda:0"
    assert gpu_record["device_source"] == "results.json"
    assert gpu_record["gpu_name"] == "Tesla T4"
    assert cpu_record["gpu_hours"] == 0.0
    # Rounded to four decimals in the record, so the comparison is to that precision.
    assert cpu_record["duration_hours"] == pytest.approx(30.0 / 3600.0, abs=1e-4)


def test_a_run_that_never_finished_is_listed_with_no_duration(tmp_path: Path) -> None:
    """A missing duration is not zero, and the totals must not absorb it."""
    module = load("make_runtime_table")
    write_run(
        tmp_path,
        "20261215-010101_stage3",
        {"stage": "stage3", "started_at": "2026-12-15T01:01:01+02:00", "device": "cuda"},
    )
    records, notes = module.collect(tmp_path, None)
    assert len(records) == 1
    assert records[0]["complete"] is False
    assert records[0]["duration_seconds"] is None
    assert any("never finished" in note for note in notes)


def test_the_device_a_run_only_asked_for_is_labelled(tmp_path: Path) -> None:
    """A requested device is not a measurement, and the cell says so."""
    module = load("make_runtime_table")
    write_run(
        tmp_path,
        "20261215-010101_stage3",
        {
            "stage": "stage3",
            "started_at": "2026-12-15T01:01:01+02:00",
            "finished_at": "2026-12-15T01:02:01+02:00",
            "duration_seconds": 60.0,
            "device": "cuda",
            "ok": True,
        },
    )
    records, _ = module.collect(tmp_path, None)
    text = module.runtime_markdown(records, runs_root=tmp_path, notes=[])
    assert "asked for, not confirmed" in text


def test_a_directory_without_metadata_is_named_not_silently_skipped(tmp_path: Path) -> None:
    """A run directory the table cannot read is a gap a reader has to be told about."""
    module = load("make_runtime_table")
    (tmp_path / "20261215-010101_stage3").mkdir()
    records, notes = module.collect(tmp_path, None)
    assert records == []
    assert any("no metadata.json" in note for note in notes)


# ---------------------------------------------------------------------------------------------
# the scripts themselves
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name",
    [
        "make_capacity_table",
        "make_mde",
        "find_failure_cases",
        "make_runtime_table",
        "make_recipe_table",
    ],
)
def test_each_artifact_script_exists_and_has_a_main(name: str) -> None:
    """Every script the paper's artifacts come from is on disk and callable."""
    path = SCRIPTS / f"{name}.py"
    assert path.is_file(), f"scripts/{name}.py is missing"
    assert callable(load(name).main)


def test_a_results_csv_written_by_pandas_is_read_not_crashed_on(tmp_path: Path) -> None:
    """The image count arrives as ``32.0``, and the compute table must still be written.

    ``results.csv`` comes out of pandas, and a column of whole numbers with an empty cell in it
    - the per-class rows carry no image count - is written as a float. ``int("32.0")`` raises,
    so the first real grid would have stopped the compute artifact at the first run directory
    it read.
    """
    module = load("make_runtime_table")
    run = write_run(
        tmp_path,
        "20261215-010101_stage3",
        {
            "stage": "stage3",
            "started_at": "2026-12-15T01:01:01+02:00",
            "finished_at": "2026-12-15T01:02:01+02:00",
            "duration_seconds": 60.0,
            "device": "cuda",
            "ok": True,
        },
    )
    (run / "results.csv").write_text(
        "model,preprocessing,level,class,images,working_size\n"
        "yolo26s,ae(seed=0),class,people,,640\n"
        "yolo26s,ae(seed=0),overall,,32.0,640\n",
        encoding="utf-8",
    )
    record = module.run_record(run)
    assert record["detail"]["rows"] == 1
    assert record["detail"]["images_per_row"] == 32


def test_the_scripts_own_run_directory_is_not_a_row_in_its_own_table(tmp_path: Path) -> None:
    """The table's own run directory is created before the scan and has no ``finished_at``.

    Counting it listed an unfinished run of the table itself, said it never finished, and left
    the "no run directory held a metadata.json" refusal unreachable, because the list was never
    empty.
    """
    module = load("make_runtime_table")
    own = write_run(
        tmp_path,
        "20261215-040000_runtime",
        {"stage": "runtime", "started_at": "2026-12-15T04:00:00+02:00", "device": "cpu"},
    )
    records, notes = module.collect(tmp_path, None, exclude=own)
    assert records == []
    assert notes == []
    # Without the exclusion it is in the table, which is what the exclusion is for.
    included, _ = module.collect(tmp_path, None)
    assert [record["run"] for record in included] == ["20261215-040000_runtime"]


def mde_rows(pairs: int) -> list[dict]:
    """One evaluable MDE row and one that could not be computed, on a known pair count."""
    return [
        {
            "detector": "yolo26s",
            "arm": "ae(seed=0)",
            "baseline": "none",
            "metric": "map50",
            "pairs": pairs,
            "zeros": 0,
            "status": "ok",
            "sd": 0.3,
            "observed_difference": -0.2,
            "analytic": 0.02,
            "simulated": 0.03,
            "observed_over_mde": 6.67,
        },
        {
            "detector": "yolo26s",
            "arm": "ae(seed=0)",
            "baseline": "none",
            "metric": "map50_95",
            "pairs": pairs,
            "zeros": pairs,
            "status": "not evaluable: no variance in the differences",
        },
    ]


def test_the_mde_table_has_one_cell_per_column() -> None:
    """The last header cell holds ``|observed| / MDE``, and its pipes end the cell.

    Unescaped, the header row carried two more cells than the separator under it, so the table
    rendered with the last two columns shifted and the header split across them.
    """
    module = load("make_mde")
    text = module.mde_markdown(
        mde_rows(32), alpha=0.05, power=0.8, run_dir=None, basis="measured", notes=[]
    )
    lines = text.splitlines()
    header = next(line for line in lines if line.startswith("| detector"))
    separator = next(line for line in lines if line.startswith("| ---"))

    def cells(line: str) -> int:
        """Cells in a table row, counting a pipe only when it is not escaped."""
        return len(re.split(r"(?<!\\)\|", line)) - 2

    assert cells(header) == cells(separator), header
    assert r"\|observed\| / MDE" in header


def test_the_mde_report_states_the_frame_count_it_measured() -> None:
    """The sentence used to say 2,563 whatever the rows held, which is not this table's number."""
    module = load("make_mde")
    text = module.mde_markdown(
        mde_rows(32), alpha=0.05, power=0.8, run_dir=None, basis="measured", notes=[]
    )
    assert "2,563" not in text
    assert "about these 32 frames" in text


def test_the_failure_cases_read_the_cache_from_the_project_root(tmp_path: Path) -> None:
    """From any directory, a row's cache is the one the project root resolves it to.

    The MDE script and this one opened the index's recorded cache as a plain path while
    ``run_stats.py`` resolved it against the project root, so a run analysed from anywhere but
    the project root produced no rows and a note that read like a missing measurement.
    """
    module = load("find_failure_cases")
    root = tmp_path / "project"
    cache = root / "outputs" / "cache" / "stage3" / "yolo26s-ae"
    cache.mkdir(parents=True)
    np.savez(
        cache / "chunk_00000_00002.npz",
        image_id=np.array(["image-0", "image-1"]),
        brightness=np.full(2, 0.1),
        image_area=np.full(2, 640.0 * 480.0),
        n_gt=np.ones(2, dtype=np.int64),
        n_pred=np.ones(2, dtype=np.int64),
        gt_boxes=np.tile(np.array([[10.0, 10.0, 50.0, 50.0]]), (2, 1)),
        gt_classes=np.zeros(2, dtype=np.int64),
        pred_boxes=np.tile(np.array([[10.5, 10.5, 50.5, 50.5]]), (2, 1)),
        pred_classes=np.zeros(2, dtype=np.int64),
        pred_scores=np.full(2, 0.9),
    )
    entry = {"detector": "yolo26s", "preprocessing": "ae(seed=0)", "cache": "outputs/cache/stage3/yolo26s-ae"}
    notes: list[str] = []
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    cwd = Path.cwd()
    os.chdir(elsewhere)
    try:
        records = module.arm_records(entry, root, "yolo26s/ae(seed=0)", notes)
    finally:
        os.chdir(cwd)

    assert notes == []
    assert records is not None and len(records) == 2


def test_a_row_with_no_cache_is_a_note_not_an_exception(tmp_path: Path) -> None:
    """The other side: a row whose chunks are gone is reported, and the table goes on."""
    module = load("find_failure_cases")
    notes: list[str] = []
    records = module.arm_records(
        {"detector": "yolo26s", "preprocessing": "ae", "cache": "outputs/cache/gone"},
        tmp_path,
        "yolo26s/ae",
        notes,
    )

    assert records is None
    assert len(notes) == 1 and "no cached chunks" in notes[0]


def test_a_not_evaluable_mde_row_carries_no_number_in_the_csv(tmp_path: Path) -> None:
    """The markdown prints a dash; the CSV used to print 0.0, which a plot drew as an MDE of 0.

    The row below is the zero-variance case: the standard deviation is a real 0.0 and the
    analytic formula returns 0.0 for it, but neither is a measurement of the design's
    resolution, and a row whose status says "not evaluable" must not carry one.
    """
    module = load("make_mde")
    arm = {
        "detector": "yolo26s",
        "arm": "zero_dce",
        "baseline": "none",
        "pairs": 3,
        "differences": {"map50": np.array([0.0, 0.0, 0.0])},
        "zeros": {"map50": 3},
        "non_finite": {"map50": 0},
    }
    refused = module.mde_row(arm, "map50", alpha=0.05, power=0.8, replicates=10, steps=4, seed=0)
    assert refused["status"] != "ok"
    assert refused["sd"] == 0.0

    path = tmp_path / "mde.csv"
    module._write_csv(path, mde_rows(32) + [refused])
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    rows = [dict(zip(header, line.split(","))) for line in lines[1:]]

    assert rows[0]["sd"] != ""
    assert rows[0]["analytic"] != ""
    for row in rows[1:]:
        assert row["status"] != "ok"
        assert row["sd"] == ""
        assert row["analytic"] == ""
        assert row["simulated"] == ""
        assert row["observed_difference"] == ""


def test_the_failure_cases_csv_carries_four_decimals_like_the_rest_of_the_set(tmp_path: Path) -> None:
    """A brightness of 0.072341817 was written at full float precision beside tables at four."""
    module = load("find_failure_cases")
    rows = [
        {
            "arm": "ae(seed=0)",
            "detector": "yolo26s",
            "rank": 1,
            "image_id": "image-0",
            "frame_path": "",
            "frame_on_disk": False,
            "gt_instances": 1,
            "baseline_matched": 1,
            "restored_matched": 0,
            "lost": 1,
            "gained": 0,
            "net": -1,
            "delta_ap50": -0.123456789,
            "brightness": 0.072341817,
        }
    ]
    path = tmp_path / "failure_cases.csv"
    module._write_csv(path, rows)
    header, values = path.read_text(encoding="utf-8").splitlines()[:2]
    record = dict(zip(header.split(","), values.split(",")))

    assert record["brightness"] == "0.0723"
    assert record["delta_ap50"] == "-0.1235"
    assert record["lost"] == "1"


def test_the_artifact_csvs_share_one_precision(tmp_path: Path) -> None:
    """Four scripts each wrote their own CSV, and each spelled its own precision.

    The MDE table wrote ``0.3012345678901`` beside a markdown column of ``0.3012``, and the
    failure-case table wrote a brightness at full float precision. One writer now rounds every
    float cell, so a plot built from a CSV is built from the numbers the table prints.
    """
    from src.logging_utils import write_csv_table

    path = tmp_path / "table.csv"
    write_csv_table(
        path,
        [{"arm": "ae", "sd": 0.3012345678901, "pairs": 32, "note": None}],
        ["arm", "sd", "pairs", "note", "absent"],
    )
    header, values = path.read_text(encoding="utf-8").splitlines()
    record = dict(zip(header.split(","), values.split(",")))

    assert record["sd"] == "0.3012"
    assert record["pairs"] == "32"
    assert record["absent"] == ""


def test_the_mde_csv_rounds_like_its_own_markdown(tmp_path: Path) -> None:
    """The same defect the failure-case CSV had: a number the table prints at four decimals."""
    module = load("make_mde")
    rows = mde_rows(32)
    rows[0].update(
        {"sd": 0.3012345678901, "analytic": 0.0223456789, "simulated": 0.0323456789}
    )
    path = tmp_path / "mde.csv"
    module._write_csv(path, rows)
    header, values = path.read_text(encoding="utf-8").splitlines()[:2]
    record = dict(zip(header.split(","), values.split(",")))

    assert record["sd"] == "0.3012"
    assert record["analytic"] == "0.0223"
    assert record["simulated"] == "0.0323"


def test_an_image_count_that_is_not_whole_is_refused_not_truncated() -> None:
    """``int(float("32.7"))`` is 32, and a count short by a fraction is still a wrong number."""
    module = load("make_runtime_table")

    assert module._whole_number("32.0") == 32
    assert module._whole_number("32") == 32
    assert module._whole_number("32.7") is None
    assert module._whole_number("") is None
    assert module._whole_number(None) is None


def test_the_newest_run_with_an_index_is_the_one_the_tables_read(tmp_path: Path) -> None:
    """Three scripts each carried their own copy of this picker; one copy now answers for all.

    The newest directory without a ``per_image.json`` was measured with per-image caching off,
    and reading it would be reading a run with no per-image data at all.
    """
    from src.stage3 import newest_stage3_run

    older = tmp_path / "20261215-010101_stage3"
    older.mkdir()
    (older / "per_image.json").write_text("{}", encoding="utf-8")
    newer_without = tmp_path / "20261215-020202_stage3"
    newer_without.mkdir()
    newest = tmp_path / "20261215-030303_stage3"
    newest.mkdir()
    (newest / "per_image.json").write_text("{}", encoding="utf-8")
    (tmp_path / "20261215-040404_stage2-ae").mkdir()

    assert newest_stage3_run(tmp_path) == newest
    assert newest_stage3_run(tmp_path / "nothing-here") is None
