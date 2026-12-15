"""The two scripts a real run executes, driven through their own ``main()``.

Every other test in this suite calls a function. This file calls the programs: it runs
``scripts/run_stage3.py`` and ``scripts/run_stats.py`` the way the notebook runs them, on a
tiny fixture, and asserts the files a run is supposed to leave behind exist and agree.

That gap is why 537 tests once passed on a tree that could not complete a run. Three
defects sat in the last forty lines of two ``main()`` functions - a name used one line
before it was assigned, a CSV written from a field list that dropped the columns the next
stage reads, and a guard that fired on an empty dict built later in the same function. Each
was invisible to a test that called the function underneath it, and each stopped a real run
after the expensive work was already done.

The fixture is synthetic and small: 32 frames of 720x540 (larger than the working size, so the
rows record a downscale; 32 because the image-level slope needs at least 30 paired images before
it is reported at all), a stub detector that returns the ground truth, and a restorer whose
offset varies per frame so the quality axis is not constant. It is not a measurement. It is the
code path.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import Config, load_config
from src.constants import COCO80_NAMES, EXDARK_TO_COCO_ID
from src.evaluate import build_ground_truth
from src.logging_utils import get_logger
from src.models.unet import RestorerOutput
from src.preprocess import describe as describe_preprocess
from src.stage3 import RestorationCheckpoint

ROOT = Path(__file__).resolve().parents[1]
STAGE3_CONFIG = ROOT / "configs" / "stage3.yaml"
STAGE4_CONFIG = ROOT / "configs" / "stage4.yaml"


def _script(name: str):
    """Import a script as a module, the way the suite imports ``run_stats`` elsewhere."""
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_e2e_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# the fakes: a detector that returns the labels, a restorer that changes nothing
# ---------------------------------------------------------------------------


class _Boxes:
    def __init__(self, xyxy, classes, scores) -> None:
        self.xyxy = torch.as_tensor(xyxy, dtype=torch.float32).reshape(-1, 4)
        self.cls = torch.as_tensor(classes, dtype=torch.float32).reshape(-1)
        self.conf = torch.as_tensor(scores, dtype=torch.float32).reshape(-1)

    def __len__(self) -> int:
        return int(self.cls.numel())


class _Result:
    def __init__(self, boxes) -> None:
        self.boxes = boxes
        self.speed = {"preprocess": 0.5, "inference": 1.5, "postprocess": 0.25}


class _StubDetector:
    """Returns the first ground-truth box of the image it is handed, one pixel off."""

    names = {index: name for index, name in enumerate(COCO80_NAMES)}

    def __init__(self, gt) -> None:
        self.queue = [
            (boxes[:1] + 1.0, classes[:1]) for boxes, classes in zip(gt.boxes, gt.classes)
        ]
        self.position = 0
        self.calls = 0

    def predict(self, source, **kwargs):
        results = []
        for _ in source:
            xyxy, classes = self.queue[self.position % len(self.queue)]
            self.position += 1
            self.calls += 1
            results.append(_Result(_Boxes(xyxy, classes, np.full(len(classes), 0.9))))
        return results


class _VaryingRestorer(torch.nn.Module):
    """A restorer that changes every frame by a different amount.

    An identity restorer is not enough here: it leaves the same change on the quality axis for
    every image, the image-level slope is then undefined, and the report takes the
    slope-is-None branch - which is exactly how a dict-versus-Interval mismatch in the success
    branch survived a green suite. The offset is a function of the frame, so the 32 fixture
    frames give 32 different changes.
    """

    def forward(self, x: torch.Tensor) -> RestorerOutput:  # noqa: D102 - a stub
        offset = 0.05 * x.flatten(1).mean(dim=1).view(-1, 1, 1, 1)
        return RestorerOutput(restored=x + offset)


def _write_split(cfg: Config, images: int = 32) -> None:
    """Thirty-two tiny COCO-space frames with two boxes each.

    Thirty-two because the image-level slope needs at least thirty paired images to be
    reported at all, and the report's success branch is the one a real run takes.
    """
    images_dir = cfg.paths.exdark_coco / "images" / cfg.baseline.split
    labels_dir = cfg.paths.exdark_coco / "labels" / cfg.baseline.split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    classes = [EXDARK_TO_COCO_ID["people"], EXDARK_TO_COCO_ID["car"]]
    for index in range(images):
        stem = f"2015_{index:05d}"
        # Larger than the 640 px working size, so every frame is downscaled and the report
        # prints the paragraph that tells a reader what was done to the images. A fixture of
        # 64x48 frames never reached it.
        width, height = 720, 540
        Image.fromarray(np.full((height, width, 3), 30 + index, dtype=np.uint8)).save(
            images_dir / f"{stem}.jpg"
        )
        boxes = np.array([[8.0, 10.0, 40.0, 44.0], [20.0, 12.0, 50.0, 40.0]]) + index
        lines = []
        for (x1, y1, x2, y2), cls in zip(boxes, classes):
            lines.append(
                f"{cls} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
            )
        (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _overrides(tmp_path: Path) -> list[str]:
    return [
        f"paths.data_root={tmp_path / 'data'}",
        f"outputs.root={tmp_path / 'outputs'}",
        "device=cpu",
        "num_workers=0",
        "stage3.amp=false",
        "stage3.metric_cross_check=false",
        "stage3.chunk_images=2",
        # A synthetic tree cannot carry the committed exclusion list, which names frames of the
        # real download; the membership check refuses a tree the list does not describe.
        'data.exdark.exclusions_file=""',
        "evaluation.bootstrap_iterations=20",
        "evaluation.strata_bootstrap_iterations=5",
    ]


def _write_stage1_row(cfg: Config) -> None:
    """Plant a Stage 1 ``results.csv`` the way a finished baseline run leaves one.

    Only the columns the reproduction gates on, and deliberately wrong values: the point of
    the planted row is to make ``main`` enter the comparison, not to agree with it.
    """
    directory = Path(cfg.outputs.runs_root) / "20260101-000000_baseline"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in cfg.baseline.models[:1]:
        for preprocess in cfg.evaluation.preprocessing:
            for level, name in (("class", "people"), ("overall", "")):
                rows.append(
                    {
                        "model": spec.name,
                        "preprocessing": describe_preprocess(preprocess),
                        "level": level,
                        "class": name,
                        "ap50": 0.123456,
                        "ap50_low": 0.1,
                        "ap50_high": 0.14,
                        "ap50_95": 0.012345,
                        "ap50_95_low": 0.01,
                        "ap50_95_high": 0.02,
                        "class_ap50": 0.123456,
                        "class_ap50_95": 0.012345,
                    }
                )
    pd.DataFrame(rows).to_csv(directory / "results.csv", index=False)


@pytest.fixture
def stage3_run(tmp_path: Path, monkeypatch) -> Path:
    """Run ``scripts/run_stage3.py`` end to end and return the run directory it wrote."""
    return _run_stage3(tmp_path, monkeypatch)


@pytest.fixture
def stage3_run_against_stage1(tmp_path: Path, monkeypatch) -> Path:
    """The same run, with a Stage 1 row planted for every baseline arm to compare against."""
    return _run_stage3(tmp_path, monkeypatch, stage1_row=True)


def _run_stage3(tmp_path: Path, monkeypatch, *, stage1_row: bool = False) -> Path:
    """Drive ``main`` once, optionally with a Stage 1 row already on disk.

    ``stage1_row`` is what reaches the baseline-reproduction comparison. Without a planted
    row ``_stored_baseline_frame`` answers None, the branch that reads the recomputed frame
    is never entered, and a name used there before it was assigned passes the whole suite.
    """
    import src.quality

    run_stage3 = _script("run_stage3")
    cfg = load_config(STAGE3_CONFIG, _overrides(tmp_path))
    _write_split(cfg)
    gt = build_ground_truth(cfg, get_logger("e2e"))

    fake_run = tmp_path / "outputs" / "runs" / "20260101-000000_stage2-ae"
    fake_run.mkdir(parents=True)
    (fake_run / "last.pt").write_bytes(b"not a checkpoint: load_restoration is stubbed")
    info = RestorationCheckpoint(
        family="ae",
        seed=0,
        run_dir=fake_run,
        which="last",
        epoch=1,
        weights="ema",
        parameters=1000,
        weights_sha256="w" * 8,
    )

    monkeypatch.setattr(run_stage3, "_load_model", lambda weights: _StubDetector(gt))
    monkeypatch.setattr(
        run_stage3,
        "discover_restoration_runs",
        lambda runs_root, recipe=None, logger=None: [fake_run],
    )
    monkeypatch.setattr(
        run_stage3,
        "load_restoration",
        lambda run_dir, which, device, logger, trusted=False: (_VaryingRestorer(), info),
    )
    monkeypatch.setattr(
        src.quality, "brisque", lambda frame: float(np.asarray(frame, dtype=np.float64).mean())
    )

    argv = ["--config", str(STAGE3_CONFIG)]
    for override in _overrides(tmp_path):
        argv += ["--override", override]
    if stage1_row:
        _write_stage1_row(cfg)
        # The planted row cannot agree with this run, and disagreement is the point: the run
        # has to report it and carry on rather than stop at the first mismatched arm.
        argv.append("--allow-baseline-mismatch")
    assert run_stage3.main(argv) == 0

    written = sorted((tmp_path / "outputs" / "runs").glob("*_stage3"))
    assert len(written) == 1, written
    return written[0]


def test_every_baseline_arm_compares_against_the_stage1_row_it_finds(
    stage3_run_against_stage1: Path,
) -> None:
    """With a Stage 1 row on disk, every baseline arm runs the comparison and reports it.

    The comparison reads the frame this run recomputed. That read used to happen before the
    name was assigned, so the first arm raised NameError once the per-image pass had already
    been paid for, and each later arm silently compared the previous arm's frame.
    """
    table = json.loads((stage3_run_against_stage1 / "baseline_reproduction.json").read_text(encoding="utf-8"))
    assert table, "no baseline arm was recorded"
    for key, entry in table.items():
        comparison = entry.get("comparison")
        assert isinstance(comparison, dict), f"{key} recorded no comparison"
        assert "no Stage 1 run" not in (comparison.get("note") or ""), key
        assert "matched" in comparison and "within_tolerance" in comparison, key


def test_a_stage3_run_writes_the_files_the_next_stage_reads(stage3_run: Path) -> None:
    """``run_stage3.main()`` is the program; nothing else in the suite executes it.

    The two files asserted here are the two the audit found broken: the restored rows'
    ``results.csv`` and the baselines' ``baseline_reproduction.csv``, which Stage 4 reads to
    decide whether every row was measured on the same frames.
    """
    for name in ("stage3.json", "results.csv", "baseline_reproduction.csv", "per_image.json"):
        assert (stage3_run / name).is_file(), f"{name} was not written by the run"

    table = json.loads((stage3_run / "stage3.json").read_text(encoding="utf-8"))
    assert table["families"], "the table holds no family row"

    import pandas as pd

    restored = pd.read_csv(stage3_run / "results.csv")
    baseline = pd.read_csv(stage3_run / "baseline_reproduction.csv")
    assert not restored.empty and not baseline.empty
    # The geometry every row was measured at has to be in both files: Stage 4's guard reads
    # these columns, and a file without them reads as a row measured at 0 px.
    for frame, name in ((restored, "results.csv"), (baseline, "baseline_reproduction.csv")):
        assert "working_size" in frame.columns, f"{name} carries no working_size column"
        assert (frame["working_size"] == 640).all(), f"{name} disagrees about the working size"


def test_a_stage4_run_writes_the_report_and_the_tables(stage3_run: Path, tmp_path: Path) -> None:
    """``run_stats.main()`` on the run the previous test wrote, all the way to stats.md."""
    run_stats = _script("run_stats")
    argv = ["--config", str(STAGE4_CONFIG), "--stage3-run", str(stage3_run)]
    for override in _overrides(tmp_path):
        argv += ["--override", override]
    argv += ["--override", "stage4.iterations=100"]
    assert run_stats.main(argv) == 0

    written = sorted((tmp_path / "outputs" / "runs").glob("*_stage4"))
    assert len(written) == 1, written
    stats_dir = written[0]
    for name in ("stats.csv", "stats.json", "stats.md"):
        assert (stats_dir / name).is_file(), f"{name} was not written by the run"

    import pandas as pd

    comparisons = pd.read_csv(stats_dir / "stats.csv")
    assert not comparisons.empty, "stats.csv holds no comparison"
    assert "verdict" in comparisons.columns
    payload = json.loads((stats_dir / "stats.json").read_text(encoding="utf-8"))
    assert payload["comparisons"], "stats.json holds no comparison"
    assert len(payload["comparisons"]) == len(comparisons)
    report = (stats_dir / "stats.md").read_text(encoding="utf-8")
    assert "Holm" in report
    # The paragraph that says what was done to the images: it prints only when frames were
    # actually downscaled, and no fixture reached it until the frames were larger than the
    # working size.
    assert "downscal" in report, "the report does not say the frames were resized"
    # The image-level table's success branch, which needs at least 30 paired images: below that
    # the slope is refused and the report takes a branch that never touches the interval. That
    # is how a dict-versus-Interval mismatch survived a green suite until a real run hit it.
    section = report.split("The quality axis, image level")[-1].split("\n## ")[0]
    assert "| 32 |" in section, section
    assert "not reported" not in section, section


def test_the_metric_names_the_report_indexes_are_the_ones_per_image_scores_returns() -> None:
    """D32 claimed this test existed and it did not. The KeyError it describes was real.

    ``per_image_scores`` returns ``map50`` and ``map50_95``; the image-level branch of the report
    indexed ``ap50``, and Python evaluates the arguments eagerly, so Stage 4 raised on every run
    with a quality file. This pins the two names together, so a rename in either place fails here
    rather than at the end of the grid night.
    """
    from src.metrics import ImageRecord
    from src.stats import per_image_scores

    run_stats = _script("run_stats")
    record = ImageRecord(
        image_id="a",
        brightness=0.2,
        image_area=64.0 * 48.0,
        gt_boxes=np.array([[1.0, 1.0, 10.0, 10.0]]),
        gt_classes=np.array([1]),
        pred_boxes=np.array([[1.0, 1.0, 10.0, 10.0]]),
        pred_classes=np.array([1]),
        pred_scores=np.array([0.9]),
    )
    scores = per_image_scores([record], classes=[1])
    for key, _label in run_stats.METRICS:
        assert key in scores, (
            f"the report indexes {key!r}, which per_image_scores does not return "
            f"(it returns {sorted(scores)})"
        )


def test_the_cross_check_holds_the_reference_arm_to_the_configured_tolerance() -> None:
    """The baseline rows are the reference for every delta, and they had the loosest gate.

    ``_cross_check`` hard-coded 0.10 and only warned below it, while a restored row's own
    cross-check failed at ``evaluation.cross_check_tolerance`` (0.005). Same detections, same
    matcher, so a gap is the metric - and the metric is what the thesis quotes.
    """
    import logging
    from types import SimpleNamespace

    import src.evaluate as evaluate_module

    class NeverCalled:
        def val(self, *args, **kwargs):  # noqa: ANN002, ANN003 - must not be reached
            raise AssertionError("the metric check did not stop a wrong metric")

    cfg = SimpleNamespace(
        evaluation=SimpleNamespace(cross_check_tolerance=0.005),
        baseline=SimpleNamespace(max_det=100),
    )
    monkey = pytest.MonkeyPatch()
    monkey.setattr(
        evaluate_module,
        "score_with_ultralytics",
        lambda records, classes, thresholds: {"map50": 0.30, "map50_95": 0.20},
    )
    try:
        with pytest.raises(RuntimeError, match="above the 0.005 tolerance"):
            evaluate_module._cross_check(
                NeverCalled(),
                cfg,
                Path("/nowhere/data.yaml"),
                "cpu",
                logging.getLogger("test"),
                Path("/nowhere"),
                [],
                {},
                0.35,  # 0.05 away from the reference metric
                0.20,
            )
    finally:
        monkey.undo()


def test_two_published_arms_never_share_a_row_directory(tmp_path: Path, monkeypatch) -> None:
    """Every external family's run_dir is the same weights cache, so the path needs the arm.

    The row directory was built from ``run_dir.name``, which is the weights cache for every
    published arm. zero_dce and retinexformer therefore resolved to one directory: the second
    arm's cache fingerprint deleted the first arm's chunks, both wrote the same ``row.json`` and
    ``results.csv``, and the run's results.csv carried the second arm twice with the first arm's
    numbers missing - while Stage 3's in-memory table, and the log, looked correct.
    """
    from types import SimpleNamespace

    run_stage3 = _script("run_stage3")
    weights = tmp_path / "weights"
    weights.mkdir()
    monkeypatch.setattr(run_stage3, "weights_cache_dir", lambda: weights)
    args = SimpleNamespace(no_cache=False, cache_dir=None)
    fallback = tmp_path / "outputs" / "runs" / "20260101-000000_stage3"

    zero_dce = run_stage3._row_dir(
        args, weights, "yolo26s", "last", fallback, 1.0, arm="zero_dce"
    )
    retinexformer = run_stage3._row_dir(
        args, weights, "yolo26s", "last", fallback, 1.0, arm="retinexformer"
    )
    assert zero_dce != retinexformer, "two published arms share one row directory"
    assert "zero_dce" in str(zero_dce) and "retinexformer" in str(retinexformer)
    # And the cache is inside outputs/, where the Drive copy can reach it.
    assert str(zero_dce).startswith(str(tmp_path / "outputs")), zero_dce
