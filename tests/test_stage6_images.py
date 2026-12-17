"""Tests for protocol B's per-image pass: the records Stage 6 measures but does not keep.

What these tests protect, one test each:

* **the index is Stage 3's index.** ``per_image.json`` carries the keys ``run_stage3.py``
  writes, with the control arm marked as the baseline, so ``run_stats.py`` reads it without a
  branch. A key renamed here would make every paired test disappear with no error.
* **the pass writes an index its consumer can read.** A real one-epoch detector, a real pass
  over four synthetic frames, and the records read back through the same functions Stage 4
  uses - not a shape written to match the consumer.
* **a checkpoint that is not the row's is refused.** The Stage 6 row records the sha256 of the
  file it scored; a pass that scored different bytes would publish another detector's numbers
  under this arm's name.
* **a finished row is reused, and a changed recipe is not.** The chunk cache is the whole point
  of the pass being 10-15 minutes rather than an hour, and a resume that reused a row measured
  with other weights would be worse than no resume at all.
* **a subset pass keeps its own cache.** Its frames are a prefix of the split, so its
  fingerprint differs; sharing one directory would have each pass clearing the other's chunks.
* **the table puts the control arm first** and computes the delta against it, which is the
  comparison the protocol asks for.

The training these read is real - ultralytics, on CPU, one epoch, eight synthetic frames - and
takes a few seconds. Nothing here downloads weights, reads ExDark or needs a GPU.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import load_config
from src.evaluate import build_ground_truth
from src.logging_utils import get_logger
from src.stage3 import load_per_image_index, read_cached_records, recorded_cache
from src.stage6 import (
    build_smoke_dataset,
    evaluate_trial,
    materialise_arm,
    plan_arms,
    plan_trials,
    protocol_frame,
    train_trial,
)
from src.stage6_images import (
    arm_cache_dir,
    arm_entries,
    arm_fingerprint,
    cached_row,
    measure_arm,
    newest_stage6_run,
    table_markdown,
    table_rows,
    trained_arms,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "stage6.yaml"

#: The keys ``run_stage3.py`` writes into one ``per_image.json`` row. Every one of them is read
#: by ``scripts/run_stats.py`` or by a function in ``src/stage3.py``, so this set is the
#: contract between the two stages, not a snapshot of one file.
STAGE3_ENTRY_KEYS = {
    "detector",
    "preprocessing",
    "family",
    "seed",
    "images",
    "cache",
    "kind",
}


def _config(root: Path):
    """The stage's own config, pointed at a temporary data root, on the CPU, one epoch."""
    return load_config(
        CONFIG_PATH,
        [
            f"paths.data_root={root}",
            f"outputs.root={(root / 'outputs')}",
            "device=cpu",
            "num_workers=0",
            "stage2.epochs=1",
            "stage2.batch=4",
            "stage2.imgsz=96",
            "baseline.imgsz=96",
            "baseline.batch=4",
            "stage6.amp=false",
            "stage6.families=[]",
            "evaluation.bootstrap_iterations=25",
            "evaluation.strata_bootstrap_iterations=10",
            'data.exdark.exclusions_file=""',
        ],
    )


def _stage6_run(root: Path) -> SimpleNamespace:
    """One real Stage 6 run: a trained detector, evaluated once, its row on disk.

    This is what ``scripts/run_stage6.py`` leaves behind for one arm, built through the same
    functions, so the pass under test reads a run that a real run wrote.
    """
    build_smoke_dataset(root)
    cfg = _config(root)
    logger = get_logger("stage6-images-test")
    trial = plan_trials(cfg, plan_arms(cfg, root / "outputs" / "runs"))[0]
    run_dir = root / "outputs" / "runs" / "20261216-000000_stage6"
    frames = run_dir / "frames" / trial.slug
    materialise_arm(trial.arm, cfg, frames, "cpu", logger)
    training = train_trial(
        trial,
        cfg,
        frames / "data.yaml",
        run_dir / "train" / trial.slug,
        "cpu",
        logger,
        init=f"{trial.model.name}.yaml",
        epochs=1,
    )
    weights = Path(training["weights"]["best"])
    if not weights.is_file():
        from src.paths import resolve_recorded_path

        weights = Path(resolve_recorded_path(training["weights"]["best"], cfg.project_root))
    gt = build_ground_truth(cfg, logger)
    eval_dir = run_dir / "eval" / trial.slug
    result, row = evaluate_trial(
        trial, cfg, gt, weights, "cpu", eval_dir, logger, training=training, subset=False
    )
    row["results_csv"] = "eval.csv"
    (eval_dir / "results.csv").write_text(
        protocol_frame(result, row).to_csv(index=False), encoding="utf-8"
    )
    (eval_dir / "row.json").write_text(json.dumps(row), encoding="utf-8")
    # The run's own completion marker, which is what makes it a run a later pass can pick up.
    (run_dir / "stage6.json").write_text(
        json.dumps({"stage": "stage6", "protocol": "B", "rows": 1}), encoding="utf-8"
    )
    shutil.rmtree(frames, ignore_errors=True)
    return SimpleNamespace(cfg=cfg, run=run_dir, row=row, logger=logger, trial=trial)


@pytest.fixture(scope="module")
def stage6(tmp_path_factory) -> SimpleNamespace:
    """One real Stage 6 run: eight synthetic frames, one epoch, the CPU."""
    return _stage6_run(tmp_path_factory.mktemp("stage6-images") / "data")


# ---------------------------------------------------------------------------
# reading the run it re-measures
# ---------------------------------------------------------------------------


def test_the_arms_are_the_rows_the_stage_six_run_wrote(stage6: SimpleNamespace) -> None:
    arms = trained_arms(stage6.run, stage6.cfg, stage6.logger)
    assert len(arms) == 1
    arm = arms[0]
    assert arm.label == "none"
    assert arm.kind == "baseline", "the arm trained on the raw frames is the comparison baseline"
    assert arm.detector == "yolo26s"
    assert arm.weights.is_file()
    assert arm.weights_sha256 == stage6.row["train_weights_sha256"]


def test_a_checkpoint_that_is_not_the_row_s_is_refused(
    stage6: SimpleNamespace, tmp_path: Path
) -> None:
    """The row records the digest of the file it scored, so a different file stops the pass."""
    copy = tmp_path / "run"
    shutil.copytree(stage6.run / "eval", copy / "eval")
    row_path = next((copy / "eval").glob("*/row.json"))
    row = json.loads(row_path.read_text(encoding="utf-8"))
    other = tmp_path / "other.pt"
    other.write_bytes(b"not the checkpoint this row scored")
    row["train_weights"] = str(other)
    row_path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not the file the Stage 6 row scored"):
        trained_arms(copy, stage6.cfg, stage6.logger)


def test_a_missing_checkpoint_names_the_arm(stage6: SimpleNamespace, tmp_path: Path) -> None:
    copy = tmp_path / "run"
    shutil.copytree(stage6.run / "eval", copy / "eval")
    row_path = next((copy / "eval").glob("*/row.json"))
    row = json.loads(row_path.read_text(encoding="utf-8"))
    row["train_weights"] = str(tmp_path / "gone" / "best.pt")
    row_path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(RuntimeError, match="is not on this machine"):
        trained_arms(copy, stage6.cfg, stage6.logger)


def test_the_newest_run_is_the_one_with_trained_detectors(stage6: SimpleNamespace) -> None:
    assert newest_stage6_run(stage6.run.parent) == stage6.run
    # A pass's own run directory is not a Stage 6 run: its arms were measured, not trained.
    (stage6.run.parent / "20261217-000000_stage6b").mkdir()
    assert newest_stage6_run(stage6.run.parent) == stage6.run


# ---------------------------------------------------------------------------
# the index, the cache and the resume
# ---------------------------------------------------------------------------


def test_a_cache_directory_is_stable_and_a_limit_pass_gets_its_own(
    stage6: SimpleNamespace,
) -> None:
    arm = trained_arms(stage6.run, stage6.cfg, stage6.logger)[0]
    full = arm_cache_dir(stage6.cfg, stage6.run, arm)
    assert arm_cache_dir(stage6.cfg, stage6.run, arm) == full, "the cache has to survive a rerun"
    assert arm_cache_dir(stage6.cfg, stage6.run, arm, limit=50) != full
    assert full.name == arm.slug
    assert stage6.run.name in full.parts


def test_a_finished_row_is_reused_only_for_the_recipe_that_measured_it(
    stage6: SimpleNamespace, tmp_path: Path
) -> None:
    arm = trained_arms(stage6.run, stage6.cfg, stage6.logger)[0]
    fingerprint = arm_fingerprint(
        stage6.cfg, stage6.cfg.baseline.models[0], arm, 512, gt_sha256="a" * 64, frames="b" * 64
    )
    row_path = tmp_path / "row.json"
    row_path.write_text(json.dumps({"cache_fingerprint": fingerprint, "images": 4}), encoding="utf-8")
    assert cached_row(row_path, fingerprint, 4) is not None
    # Another checkpoint, another frame set, or another frame count is another measurement.
    other = dict(fingerprint, weights_sha256="c" * 64)
    assert cached_row(row_path, other, 4) is None
    assert cached_row(row_path, fingerprint, 5) is None
    assert cached_row(tmp_path / "absent.json", fingerprint, 4) is None


# ---------------------------------------------------------------------------
# the pass, end to end, and the records it leaves
# ---------------------------------------------------------------------------


def test_the_pass_writes_an_index_the_statistics_can_read(stage6: SimpleNamespace) -> None:
    """One real pass over the test split, read back the way Stage 4 reads it."""
    from scripts.run_stage6_images import main as run_pass

    code = run_pass(
        [
            "--stage6-run",
            str(stage6.run),
            "--config",
            str(CONFIG_PATH),
            "--override",
            f"paths.data_root={stage6.cfg.paths.data_root}",
            "--override",
            f"outputs.root={stage6.cfg.outputs.root}",
            "--override",
            "device=cpu",
            "--override",
            "num_workers=0",
            "--override",
            "baseline.imgsz=96",
            "--override",
            "baseline.batch=4",
            "--override",
            "evaluation.bootstrap_iterations=25",
            "--override",
            "evaluation.strata_bootstrap_iterations=10",
            "--override",
            'data.exdark.exclusions_file=""',
        ]
    )
    assert code == 0
    runs = sorted(stage6.cfg.outputs.runs_root.glob("*_stage6b"))
    assert runs, "the pass wrote no run directory"
    run_dir = runs[-1]
    assert (run_dir / "stage6b.json").is_file()

    index = load_per_image_index(run_dir)
    entries = index["rows"]
    assert len(entries) == 1
    entry = entries[0]
    assert STAGE3_ENTRY_KEYS <= set(entry), "an entry lost a key its reader asks for"
    assert entry["kind"] == "baseline"
    assert entry["preprocessing"] == "none"
    assert entry["images"] == stage6.row["images"]

    # The chunks are where the index says, and they hold one record per frame.
    cache = recorded_cache(entry, stage6.cfg.project_root)
    records = read_cached_records(cache)
    assert len(records) == entry["images"]
    assert [record.image_id for record in records] == [
        Path(path).stem for path in build_ground_truth(stage6.cfg, stage6.logger).image_paths
    ]

    # The row records Stage 4 reads by name, and the table of the run itself.
    rows = json.loads((run_dir / "stage3.json").read_text(encoding="utf-8"))["rows"]
    assert rows[0]["map50"] == pytest.approx(stage6.row["map50"], abs=1e-9)
    assert rows[0]["images"] == stage6.row["images"]
    frame = __import__("pandas").read_csv(run_dir / "results.csv")
    overall = frame[frame["level"] == "overall"]
    assert len(overall) == 1 and int(overall["images"].iloc[0]) == stage6.row["images"]


def test_the_table_puts_the_control_arm_first_and_measures_against_it() -> None:
    rows = [
        {"preprocessing": "ae(seed=0)", "arm_kind": "restoration", "model": "yolo26s",
         "detector_seed": 0, "map50": 0.20, "map50_95": 0.10, "images": 10},
        {"preprocessing": "none", "arm_kind": "control", "model": "yolo26s",
         "detector_seed": 0, "map50": 0.30, "map50_95": 0.20, "images": 10},
    ]
    frame = table_rows(rows)
    assert list(frame["arm"]) == ["none", "ae(seed=0)"]
    assert frame["delta_map50_95"].iloc[0] is None or frame["delta_map50_95"].isna().iloc[0]
    assert frame["delta_map50_95"].iloc[1] == pytest.approx(-0.10)
    table = table_markdown(frame, notes=["a note"])
    assert "| none | control |" in table and "* a note" in table
    # A missing delta prints as an absence, never as a number.
    assert "+nan" not in table


def test_a_subset_row_says_so_in_the_index_and_the_table(stage6: SimpleNamespace) -> None:
    arm = trained_arms(stage6.run, stage6.cfg, stage6.logger)[0]
    gt = build_ground_truth(stage6.cfg, stage6.logger)
    from src.stage3 import slice_ground_truth

    prefix = slice_ground_truth(gt, 0, 2)
    fingerprint = arm_fingerprint(
        stage6.cfg,
        stage6.cfg.baseline.models[0],
        arm,
        512,
        gt_sha256="a" * 64,
        frames="b" * 64,
    )
    cache = arm_cache_dir(stage6.cfg, stage6.run, arm, limit=2)
    result, row = measure_arm(
        arm,
        stage6.cfg,
        prefix,
        "cpu",
        cache,
        stage6.logger,
        chunk_images=512,
        fingerprint=fingerprint,
        resume=False,
        subset=True,
        stage6_run=stage6.run,
    )
    assert row["subset"] is True
    assert row["images"] == 2
    entries = arm_entries([row], stage6.cfg)
    assert entries[0]["images"] == 2
    assert entries[0]["seed"] == 0 and entries[0]["family"] is None
