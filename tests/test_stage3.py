"""Tests for Stage 3: the detector on restored ExDark frames.

Three things are worth testing here, and each of them is a way the stage could
silently stop being a comparison:

* **the row layout**, so a Stage 3 row can be concatenated with a Stage 1 row. The
  test writes the same row twice - once through ``write_results``, the function a
  baseline run uses, once through Stage 3 - and requires the two files to be equal;
* **the frame path**, so a restored frame is the same size, dtype and orientation
  as the raw one, and an identity restorer gives back the frame the baseline would
  have detected on, to the last bit;
* **the resumable collection**, so a chunked, cached run produces exactly the
  records an unchunked one produces, and a second pass reuses them instead of
  recomputing.

Everything is synthetic and tiny: no pretrained weights, no dataset, no GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import Config, ConfigError, load_config
from src.constants import COCO80_NAMES, EXDARK_TO_COCO_ID
from src.evaluate import ClassResult, VariantResult, build_ground_truth, score_records, write_results
from src.logging_utils import get_logger
from src.metrics import ImageRecord
from src.models.unet import RestorerOutput
from src.stage3 import (
    RestorerTransform,
    aggregate_table,
    baseline_fingerprint,
    cache_fingerprint,
    UnmeasurableArmsError,
    collect_records,
    discover_restoration_runs,
    load_arms,
    read_baseline_rows,
    result_frame,
    row_label,
    slice_ground_truth,
    strata_frame,
    table_markdown,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "stage3.yaml"


# ---------------------------------------------------------------------------
# fixtures and fakes
# ---------------------------------------------------------------------------


class _IdentityRestorer(torch.nn.Module):
    """A stand-in for a trained restorer that returns its input unchanged."""

    def forward(self, x: torch.Tensor) -> RestorerOutput:  # noqa: D102 - a stub
        return RestorerOutput(restored=x)


class _HalvingRestorer(torch.nn.Module):
    """A stand-in for a trained restorer that changes every frame it is given."""

    def forward(self, x: torch.Tensor) -> RestorerOutput:  # noqa: D102 - a stub
        return RestorerOutput(restored=x * 0.5)


class _Boxes:
    """The slice of an Ultralytics ``Boxes`` object that the evaluation reads."""

    def __init__(self, xyxy: np.ndarray, classes: np.ndarray, scores: np.ndarray) -> None:
        self.xyxy = torch.as_tensor(xyxy, dtype=torch.float32).reshape(-1, 4)
        self.cls = torch.as_tensor(classes, dtype=torch.float32).reshape(-1)
        self.conf = torch.as_tensor(scores, dtype=torch.float32).reshape(-1)

    def __len__(self) -> int:
        return int(self.cls.numel())


class _Result:
    """One fake prediction, with the fields ``_predict_records`` touches."""

    def __init__(self, boxes: _Boxes | None) -> None:
        self.boxes = boxes
        self.speed = {"preprocess": 0.5, "inference": 1.5, "postprocess": 0.25}


def _write_split(cfg: Config, images: int = 3) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Write a tiny COCO-space test split and return its boxes per stem."""
    images_dir = cfg.paths.exdark_coco / "images" / cfg.baseline.split
    labels_dir = cfg.paths.exdark_coco / "labels" / cfg.baseline.split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    person = EXDARK_TO_COCO_ID["people"]
    car = EXDARK_TO_COCO_ID["car"]
    plan = {}
    for index in range(images):
        stem = f"2015_{index:05d}"
        width, height = 64, 48
        array = np.full((height, width, 3), 30 + index, dtype=np.uint8)
        Image.fromarray(array).save(images_dir / f"{stem}.jpg")
        boxes = np.array([[8.0, 10.0, 40.0, 44.0], [20.0, 12.0, 50.0, 40.0]]) + index
        classes = np.array([person, car])
        lines = []
        for (x1, y1, x2, y2), cls in zip(boxes, classes):
            cx = (x1 + x2) / 2.0 / width
            cy = (y1 + y2) / 2.0 / height
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
        (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        plan[stem] = (boxes, classes)
    # The class list is the membership the run checks the tree against, so the fixture declares
    # its own frames in it: a synthetic tree cannot be described by the download's list, and the
    # membership check refuses a tree the list does not name.
    classlist = cfg.paths.exdark_raw / cfg.data.exdark.classlist_filename
    split_value = {name: number for number, name in cfg.data.split_map.items()}
    classlist.parent.mkdir(parents=True, exist_ok=True)
    classlist.write_text(
        "\n".join(
            ["Name | Class | Light | In/Out | Train/Val/Test"]
            + [
                f"2015_{index:05d}.jpg {index + 1} 2 2 {split_value[cfg.baseline.split]}"
                for index in range(images)
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return plan


@pytest.fixture
def stage3_config(config: Config) -> Config:
    """The real Stage 3 config, on the fixture data root, with a small bootstrap.

    The exclusion list is emptied for the same reason :mod:`tests.conftest` empties it: the
    committed list names frames of the real download, and a synthetic tree cannot carry them.
    With it in place the membership check refuses the tree, which is the check working.
    """
    return load_config(
        CONFIG_PATH,
        [
            f"paths.data_root={config.paths.data_root}",
            "device=cpu",
            "num_workers=0",
            'data.exdark.exclusions_file=""',
            "evaluation.bootstrap_iterations=20",
            "evaluation.strata_bootstrap_iterations=5",
        ],
    )


@pytest.fixture
def ground_truth(stage3_config: Config):
    """A ground-truth index over the tiny split."""
    _write_split(stage3_config)
    return build_ground_truth(stage3_config, get_logger("test-stage3"))


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


def test_stage3_config_loads_with_the_detector_from_stage1(stage3_config: Config) -> None:
    assert stage3_config.stage == "stage3"
    assert stage3_config.stage3.checkpoint == "last"
    assert stage3_config.stage3.chunk_images == 512
    assert stage3_config.stage3.max_restore_pixels > 0
    # The detector settings are the Stage 1 ones, not a copy of them.
    assert stage3_config.baseline.imgsz == 640
    assert stage3_config.baseline.conf == 0.001
    assert stage3_config.baseline.max_det == 1000


@pytest.mark.parametrize(
    "override, message",
    [
        ("stage3.checkpoint=maybe", "stage3.checkpoint"),
        ("stage3.chunk_images=0", "stage3.chunk_images"),
        ("stage3.max_restore_pixels=-1", "stage3.max_restore_pixels"),
        ("stage3.typo=1", "unknown key"),
    ],
)
def test_stage3_config_rejects_bad_values(override: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(CONFIG_PATH, [override])


# ---------------------------------------------------------------------------
# the frame path
# ---------------------------------------------------------------------------


def test_identity_restorer_returns_the_frame_unchanged() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
    transform = RestorerTransform(_IdentityRestorer(), "cpu", amp=False)
    restored = transform(image)
    assert restored.shape == image.shape
    assert restored.dtype == np.uint8
    # Bit for bit: the conversion to float and back is exact for uint8, and the
    # padding the network needs is cropped away again.
    assert np.array_equal(restored, image)
    assert transform.images == 1
    assert transform.tiled == 0
    # Nothing changed, and the transform says so. This is the count a plain row reports as
    # its effective n, and the one that must not read as "zero frames" for a working
    # restorer.
    assert transform.changed == 0


def test_the_transform_counts_the_frames_it_actually_changed() -> None:
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
    transform = RestorerTransform(_HalvingRestorer(), "cpu", amp=False)
    restored = transform(image)
    assert not np.array_equal(restored, image)
    assert (transform.images, transform.changed) == (1, 1)
    # A frame the restorer leaves alone is counted as restored but not as changed.
    transform = RestorerTransform(_IdentityRestorer(), "cpu", amp=False)
    transform(image)
    assert (transform.images, transform.changed) == (1, 0)


def test_a_frame_above_the_pixel_limit_is_restored_in_tiles_without_resampling(monkeypatch) -> None:
    import src.stage3 as stage3

    monkeypatch.setattr(stage3, "TILE_CORE", 32)
    monkeypatch.setattr(stage3, "TILE_MARGIN", 16)
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(61, 97, 3), dtype=np.uint8)
    transform = RestorerTransform(_IdentityRestorer(), "cpu", amp=False, max_pixels=600)
    restored = transform(image)
    assert restored.shape == image.shape and restored.dtype == np.uint8
    assert transform.tiled == 1
    # The old path downscaled and upscaled, so an identity restorer could not return the
    # frame. Tiling resamples nothing: the identity must come back bit for bit.
    assert np.array_equal(restored, image)


def test_tiles_are_aligned_to_the_network_stride() -> None:
    import src.stage3 as stage3

    assert stage3.TILE_CORE % 8 == 0 and stage3.TILE_MARGIN % 8 == 0 and stage3.TILE_MARGIN >= 64


def _shared_backbone():
    """The shared U-Net, built and warmed the way a trained one is, for the tiling tests."""
    import torch

    from src.models import build_restorer

    torch.manual_seed(0)
    model = build_restorer("ae", channels=[32, 64, 128], attention=True)
    model.train()
    with torch.no_grad():
        model(torch.rand(4, 3, 64, 64) * 0.2)
    model.eval()
    return model


def _wide_context_restorer(radius: int = 16):
    """A stand-in restorer whose output depends on pixels ``radius`` away.

    The shared U-Net's own receptive field is wide, which is why the real 128 px
    margin covers it, but on a low-contrast frame an untrained one barely moves its
    output with context, so a test that needs a *visible* seam cannot use it. This
    one averages a ``2 * radius + 1`` window: a margin smaller than ``radius`` is
    provably too small, and the difference does not depend on a random draw.
    """
    import torch.nn.functional as F
    from types import SimpleNamespace

    class _WideContext:
        def eval(self):
            return self

        def __call__(self, x):
            size = 2 * radius + 1
            window = F.pad(x, (radius, radius, radius, radius), mode="replicate")
            return SimpleNamespace(restored=F.avg_pool2d(window, size, stride=1))

    return _WideContext()


def test_tiled_restoration_equals_a_single_pass_for_a_real_network(monkeypatch) -> None:
    """The real margin, on a frame several times its width: tiling must not change a pixel.

    The frame is 500x700 with a 64 px core and the real 128 px margin, so a tile's expanded region
    is a 320 px square well inside the frame: this is genuine tiling, not one tile clipped to the
    whole picture. The previous version of this test shrank the core and left the margin at 128 on
    a 150x210 frame, where every tile's region was clipped to nearly the whole frame - a single
    pass compared with a single pass, which could not fail for the reason it named.
    """
    import src.stage3 as stage3

    monkeypatch.setattr(stage3, "TILE_CORE", 64)
    model = _shared_backbone()
    image = np.random.default_rng(2).integers(0, 90, size=(500, 700, 3), dtype=np.uint8)
    single = RestorerTransform(model, "cpu", amp=False, max_pixels=0)(image)
    tiled = RestorerTransform(model, "cpu", amp=False, max_pixels=1)(image)
    assert np.array_equal(single, tiled), "tiling changed a pixel: the margin does not cover the receptive field"


def test_a_margin_too_small_for_the_receptive_field_changes_the_frame(monkeypatch) -> None:
    """The equality above can fail, and this is the proof: shrink the margin and it does.

    Without this the equality test could be passing for a reason that has nothing to do with the
    margin. The restorer here has a 33 px receptive field by construction, so 8 px of context is
    provably not enough and the two frames must differ.

    It used to use the untrained U-Net, which made the test a lottery: on a low-contrast frame an
    untrained network's output moved by a single grey level across a seam, so the assertion held or
    failed on which random draw the network started from - it went red when the shared backbone's
    initialisation was made identical across the three families, for a reason that had nothing to
    do with tiling. A stand-in with a known receptive field proves the same thing and cannot drift.
    """
    import src.stage3 as stage3

    monkeypatch.setattr(stage3, "TILE_CORE", 64)
    monkeypatch.setattr(stage3, "TILE_MARGIN", 8)
    model = _wide_context_restorer(radius=16)
    image = np.random.default_rng(3).integers(0, 90, size=(200, 260, 3), dtype=np.uint8)
    single = RestorerTransform(model, "cpu", amp=False, max_pixels=0)(image)
    tiled = RestorerTransform(model, "cpu", amp=False, max_pixels=1)(image)
    assert not np.array_equal(single, tiled), (
        "an 8 px margin left no visible seam, so the equality test cannot be detecting a margin "
        "that is too small for the receptive field"
    )
    # And the difference has to be a seam, not one rounded pixel.
    assert np.abs(single.astype(int) - tiled.astype(int)).max() >= 2


def test_every_row_must_be_scored_on_the_same_frames() -> None:
    from types import SimpleNamespace

    from src.stage3 import require_same_frames

    def rows(*ids):
        return [SimpleNamespace(image_id=i) for i in ids]

    assert require_same_frames({"none": rows("a", "b"), "ae": rows("a", "b")}) == ["a", "b"]
    with pytest.raises(ValueError, match="not scored on the same frames"):
        require_same_frames({"none": rows("a", "b"), "ae": rows("a")})
    with pytest.raises(ValueError, match="different order"):
        require_same_frames({"none": rows("a", "b"), "ae": rows("b", "a")})
    with pytest.raises(ValueError, match="more than once"):
        require_same_frames({"none": rows("a", "a")})


def test_transform_rejects_a_frame_that_is_not_uint8_bgr() -> None:
    transform = RestorerTransform(_IdentityRestorer(), "cpu", amp=False)
    with pytest.raises(ValueError, match="uint8 BGR"):
        transform(np.zeros((16, 16, 3), dtype=np.float32))


def test_slice_ground_truth_keeps_order_and_counts(ground_truth) -> None:
    part = slice_ground_truth(ground_truth, 1, 3)
    assert part.image_paths == ground_truth.image_paths[1:3]
    assert len(part.boxes) == 2
    assert part.instances == int(sum(len(boxes) for boxes in ground_truth.boxes[1:3]))


# ---------------------------------------------------------------------------
# the row layout
# ---------------------------------------------------------------------------


def _example_result(label: str = "ae(seed=0)") -> VariantResult:
    """A hand-built row, with the fields a real measurement fills in."""
    classes = [
        ClassResult(
            exdark_class="people",
            coco_class="person",
            coco_id=EXDARK_TO_COCO_ID["people"],
            instances=10,
            ap50=0.5,
            ap50_95=0.3,
            precision=0.6,
            recall=0.7,
            ap50_low=0.4,
            ap50_high=0.6,
            ap50_95_low=0.2,
            ap50_95_high=0.4,
            precision_low=0.5,
            precision_high=0.7,
            recall_low=0.6,
            recall_high=0.8,
        )
    ]
    strata = {
        "brightness": [
            {
                "bin": 0,
                "lower": 0.0,
                "upper": 0.1,
                "objects": 4,
                "classes_present": 1,
                "map50": 0.4,
                "map50_95": 0.2,
                "map50_low": 0.3,
                "map50_high": 0.5,
            }
        ]
    }
    return VariantResult(
        model="yolo26s",
        role="primary",
        weights="yolo26s.pt",
        preprocessing=label,
        parameters=11100000,
        gflops=28.0,
        images=3,
        instances=10,
        map50=0.5,
        map50_95=0.3,
        map50_low=0.4,
        map50_high=0.6,
        map50_95_low=0.2,
        map50_95_high=0.4,
        classes=classes,
        strata=strata,
        speed={"inference": 3.0, "preprocess": 1.0, "postprocess": 0.5, "wall_seconds": 9.0},
        head={"end2end": False},
        figures={},
    )


def test_stage3_row_has_exactly_the_baseline_table_columns(
    stage3_config: Config, tmp_path: Path
) -> None:
    result = _example_result()
    payload = {
        "bootstrap": {
            "iterations": int(stage3_config.evaluation.bootstrap_iterations),
            "confidence": float(stage3_config.evaluation.bootstrap_confidence),
            "seed": int(stage3_config.evaluation.bootstrap_seed),
        }
    }
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    write_results([result], stage3_config, baseline_dir, payload, {"people": 10})
    stage3_dir = tmp_path / "stage3"
    stage3_dir.mkdir()
    result_frame(result).to_csv(stage3_dir / "results.csv", index=False)
    strata_frame(result).to_csv(stage3_dir / "results_strata.csv", index=False)

    pd.testing.assert_frame_equal(
        pd.read_csv(baseline_dir / "results.csv"),
        pd.read_csv(stage3_dir / "results.csv"),
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(baseline_dir / "results_strata.csv"),
        pd.read_csv(stage3_dir / "results_strata.csv"),
    )


def test_row_label_names_the_family_and_the_seed() -> None:
    assert row_label("ae", 0) == "ae(seed=0)"
    assert row_label("gan", 12) == "gan(seed=12)"


# ---------------------------------------------------------------------------
# the resumable collection
# ---------------------------------------------------------------------------


class _PerImageDetector:
    """Returns the ground truth of the image it is handed, one pixel off."""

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


def test_chunked_cached_collection_matches_an_uncached_one(
    stage3_config: Config, ground_truth, tmp_path: Path
) -> None:
    transform = RestorerTransform(_IdentityRestorer(), "cpu", amp=False)
    spec = stage3_config.baseline.models[0]
    plain, plain_speed, plain_counts = collect_records(
        _PerImageDetector(ground_truth),
        stage3_config,
        ground_truth,
        transform,
        "cpu",
        get_logger("test-stage3"),
        cache_dir=None,
        chunk_images=2,
        label="ae(seed=0)",
    )
    cache = tmp_path / "cache"
    cached, _, cached_counts = collect_records(
        _PerImageDetector(ground_truth),
        stage3_config,
        ground_truth,
        RestorerTransform(_IdentityRestorer(), "cpu", amp=False),
        "cpu",
        get_logger("test-stage3"),
        cache_dir=cache,
        chunk_images=2,
        fingerprint=cache_fingerprint(stage3_config, spec, _info(), 2, gt_sha256="g"),
    )
    assert {k: v for k, v in plain_counts.items() if k in {"chunks", "computed", "reused"}} == {
        "chunks": 2,
        "computed": 2,
        "reused": 0,
    }
    assert {k: v for k, v in cached_counts.items() if k in {"chunks", "computed", "reused"}} == {
        "chunks": 2,
        "computed": 2,
        "reused": 0,
    }
    assert len(plain) == len(cached) == len(ground_truth.image_paths)
    for left, right in zip(plain, cached):
        assert left.image_id == right.image_id
        assert np.array_equal(left.pred_boxes, right.pred_boxes)
        assert np.array_equal(left.pred_classes, right.pred_classes)
        assert np.array_equal(left.pred_scores, right.pred_scores)
    assert plain_speed["inference"] == pytest.approx(1.5)
    assert sorted(path.name for path in cache.glob("chunk_*.npz")) == [
        "chunk_00000_00002.npz",
        "chunk_00002_00003.npz",
    ]

    # Second pass: every chunk comes off the disk, nothing is detected again.
    detector = _PerImageDetector(ground_truth)
    resumed, resumed_speed, resumed_counts = collect_records(
        detector,
        stage3_config,
        ground_truth,
        RestorerTransform(_IdentityRestorer(), "cpu", amp=False),
        "cpu",
        get_logger("test-stage3"),
        cache_dir=cache,
        chunk_images=2,
        fingerprint=cache_fingerprint(stage3_config, spec, _info(), 2, gt_sha256="g"),
    )
    assert {k: v for k, v in resumed_counts.items() if k in {"chunks", "computed", "reused"}} == {
        "chunks": 2,
        "computed": 0,
        "reused": 2,
    }
    assert detector.calls == 0
    assert len(resumed) == len(plain)
    for left, right in zip(plain, resumed):
        assert np.array_equal(left.pred_boxes, right.pred_boxes)
        assert np.array_equal(left.pred_scores, right.pred_scores)
    # The timings travelled with the chunks instead of being lost.
    assert resumed_speed["inference"] == pytest.approx(1.5)


def test_a_changed_fingerprint_discards_the_cache(
    stage3_config: Config, ground_truth, tmp_path: Path
) -> None:
    spec = stage3_config.baseline.models[0]
    cache = tmp_path / "cache"
    collect_records(
        _PerImageDetector(ground_truth),
        stage3_config,
        ground_truth,
        RestorerTransform(_IdentityRestorer(), "cpu", amp=False),
        "cpu",
        get_logger("test-stage3"),
        cache_dir=cache,
        chunk_images=2,
        fingerprint=cache_fingerprint(stage3_config, spec, _info(), 2, gt_sha256="g"),
    )
    assert list(cache.glob("chunk_*.npz"))
    changed = cache_fingerprint(stage3_config, spec, _info(), 2, max_pixels=1, gt_sha256="g")
    _, _, counts = collect_records(
        _PerImageDetector(ground_truth),
        stage3_config,
        ground_truth,
        RestorerTransform(_IdentityRestorer(), "cpu", amp=False),
        "cpu",
        get_logger("test-stage3"),
        cache_dir=cache,
        chunk_images=2,
        fingerprint=changed,
    )
    assert counts["reused"] == 0
    assert counts["computed"] == 2


def _info():
    """A checkpoint record for the cache fingerprint, with no checkpoint on disk."""
    from src.stage3 import RestorationCheckpoint

    return RestorationCheckpoint(
        family="ae",
        seed=0,
        run_dir=Path("/nowhere"),
        which="last",
        epoch=3,
        weights="ema",
        parameters=1000,
        weights_sha256="w",
    )


# ---------------------------------------------------------------------------
# scoring one row
# ---------------------------------------------------------------------------


def test_a_scored_row_reports_the_same_map_as_the_baseline_path(
    stage3_config: Config, ground_truth, tmp_path: Path
) -> None:
    records = [
        ImageRecord(
            image_id=path.stem,
            gt_boxes=boxes,
            gt_classes=classes,
            pred_boxes=boxes[:1] + 1.0,
            pred_classes=classes[:1],
            pred_scores=np.array([0.9]),
            brightness=brightness,
            image_area=float(area),
        )
        for path, boxes, classes, brightness, area in zip(
            ground_truth.image_paths,
            ground_truth.boxes,
            ground_truth.classes,
            ground_truth.brightness,
            ground_truth.image_area,
        )
    ]
    detector = _PerImageDetector(ground_truth)
    result = score_records(
        records,
        spec=stage3_config.baseline.models[0],
        label="ae(seed=0)",
        stem="test",
        model=detector,
        cfg=stage3_config,
        gt=ground_truth,
        logger=get_logger("test-stage3"),
        run_dir=tmp_path,
        speed={"inference": 1.5},
    )
    assert result.preprocessing == "ae(seed=0)"
    assert result.images == len(records)
    assert 0.0 < result.map50 <= 1.0
    assert result.map50_low <= result.map50 <= result.map50_high
    assert (tmp_path / "figures").is_dir()


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------


def _row(model: str, family: str, seed: int, map50: float, epoch: int = 100) -> dict:
    return {
        "model": model,
        "family": family,
        "seed": seed,
        "checkpoint_epoch": epoch,
        "reported_weights": "ema",
        "map50": map50,
        "map50_95": map50 / 2.0,
        "restore_ms": 10.0,
        "images": 2563,
        "subset": False,
        "restore_tiled_frames": 0,
    }


def test_a_baseline_entry_names_its_own_csv() -> None:
    """The CSV and the JSON entry must share one label, or a reader's join loses rows.

    The per-variant CSV was named with the variant's short name while the entry carried the
    long one, so joining baseline_reproduction.json to baseline_reproduction_<detector>_<x>.csv
    by variant label found neither gamma(0.6) nor clahe(clip=2.0, tile=8).
    """
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_stage3.py"
    spec = importlib.util.spec_from_file_location("run_stage3_helpers", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)

    entries = {
        "yolo26s|gamma(0.6)": {
            "detector": "yolo26s",
            "preprocessing": "gamma(0.6)",
            "variant": "gamma",
            "images": 2563,
            "map50": 0.12,
            "map50_ci": [0.10, 0.14],
            "map50_95": 0.06,
            "map50_95_ci": [0.05, 0.07],
            "working_size": 640,
        }
    }

    assert module.baseline_reproduction_csv(entries["yolo26s|gamma(0.6)"]) == (
        "baseline_reproduction_yolo26s_gamma.csv"
    )
    rows = module.reproduction_baseline_rows(entries)
    assert rows[0]["preprocessing"] == "gamma(0.6)"
    assert rows[0]["working_size"] == 640


def test_the_table_refuses_a_baseline_measured_at_another_frame_size() -> None:
    """A restored row at 640 beside a baseline at native size is not one experiment.

    The headline table used to take its baseline lines from the Stage 1 run, which measures
    at native frame size, and print them above restored rows measured at
    ``stage3.working_size`` under a note claiming the two had the same width and height.
    Stage 4 already refused to compute that pairing (``require_same_geometry``); the table
    now refuses to be built from it, naming both rows.
    """
    rows = [{**_row("yolo26s", "ae", 0, 0.30), "working_size": 640}]
    baseline = [
        {
            "model": "yolo26s",
            "preprocessing": "none",
            "level": "overall",
            "class": "ALL",
            "map50": 0.12,
            "map50_low": 0.10,
            "map50_high": 0.14,
            "map50_95": 0.06,
            "map50_95_low": 0.05,
            "map50_95_high": 0.07,
            "images": 2563,
        }
    ]

    with pytest.raises(ValueError, match="different working sizes"):
        aggregate_table(rows, baseline)

    # And the same two at one size are a table.
    baseline[0]["working_size"] = 640
    table = aggregate_table(rows, baseline)
    assert table["baseline"] and table["families"]


def test_the_table_says_when_it_has_no_comparison_baseline() -> None:
    """Falling back to the Stage 1 rows silently is the same defect the guard prevents."""
    table = aggregate_table([{**_row("yolo26s", "ae", 0, 0.30), "working_size": 640}], [])
    text = table_markdown(table)

    assert "no comparison baseline" in text
    assert "native frame size" in text


def test_the_table_describes_the_geometry_it_actually_has() -> None:
    """With a working size the note must say downscaled, not native: it said native."""
    rows = [{**_row("yolo26s", "ae", 0, 0.30), "working_size": 640}]
    baseline = [
        {
            "model": "yolo26s",
            "preprocessing": "none",
            "level": "overall",
            "class": "ALL",
            "map50": 0.12,
            "map50_low": 0.10,
            "map50_high": 0.14,
            "map50_95": 0.06,
            "map50_95_low": 0.05,
            "map50_95_high": 0.07,
            "images": 2563,
            "working_size": 640,
        }
    ]

    text = table_markdown(aggregate_table(rows, baseline))

    assert "downscaled so its long side is at most **640 px**" in text
    assert "has the native width and height of the raw frame in the baseline row" not in text
    assert "this run's own re-measurement at that size" in text


def test_the_table_averages_over_seeds_and_counts_each_seed_once() -> None:
    rows = [
        _row("yolo26s", "ae", 0, 0.30),
        _row("yolo26s", "ae", 1, 0.32),
        _row("yolo26s", "ae", 1, 0.50, epoch=40),  # the same seed, less trained
        _row("yolo26s", "vae", 0, 0.31),
    ]
    table = aggregate_table(rows)
    entry = next(item for item in table["families"] if item["family"] == "ae")
    assert entry["seeds"] == [0, 1]
    assert entry["map50"]["mean"] == pytest.approx((0.30 + 0.32) / 2)
    assert entry["map50"]["std"] == pytest.approx(np.std([0.30, 0.32], ddof=1))
    assert table["warnings"], "two rows on one seed must be reported, not silently averaged"
    assert "ae" in table["warnings"][0]


def test_the_family_mean_refuses_seeds_trained_on_different_splits() -> None:
    """A mean over seeds is a mean over one experiment.

    Two seeds trained on different 440/45 splits saw different frames and chose their
    best epoch on different validation pairs, so averaging them reports a number no
    seed produced. The split decides the experiment as much as the recipe does, and
    until the fingerprint was recorded the table could not tell the two apart.
    """
    rows = [
        dict(_row("yolo26s", "ae", 0, 0.30), split_fingerprint="a" * 64),
        dict(_row("yolo26s", "ae", 1, 0.32), split_fingerprint="b" * 64),
    ]
    with pytest.raises(ValueError, match="different train/validation splits"):
        aggregate_table(rows)


def test_the_family_mean_records_the_split_its_seeds_share() -> None:
    rows = [
        dict(_row("yolo26s", "ae", 0, 0.30), split_fingerprint="c" * 64),
        dict(_row("yolo26s", "ae", 1, 0.32), split_fingerprint="c" * 64),
    ]
    entry = aggregate_table(rows)["families"][0]
    assert entry["split_fingerprint"] == "c" * 64
    assert entry["map50"]["mean"] == pytest.approx(0.31)


def test_a_single_seed_has_no_spread() -> None:
    table = aggregate_table([_row("yolo26s", "gan", 0, 0.25)])
    entry = table["families"][0]
    assert entry["map50"]["mean"] == pytest.approx(0.25)
    assert entry["map50"]["std"] is None


def test_the_table_puts_the_baseline_rows_first() -> None:
    baseline = [
        {
            "model": "yolo26s",
            "preprocessing": "none",
            "ap50": 0.25,
            "ap50_low": 0.24,
            "ap50_high": 0.26,
            "ap50_95": 0.12,
            "ap50_95_low": 0.11,
            "ap50_95_high": 0.13,
            "images": 2563,
            "source": "outputs/runs/20261212-120000_baseline/results.csv",
        }
    ]
    table = aggregate_table([_row("yolo26s", "ae", 0, 0.30)], baseline)
    markdown = table_markdown(table)
    assert "| yolo26s | none | - | 0.2500 [0.2400, 0.2600] |" in markdown
    assert "| yolo26s | ae | 0 | 0.3000 |" in markdown


def test_a_subset_row_is_marked_in_the_table() -> None:
    row = _row("yolo26s", "ae", 0, 0.30)
    row["subset"] = True
    row["images"] = 12
    markdown = table_markdown(aggregate_table([row]))
    assert "subset run" in markdown


def test_read_baseline_rows_takes_the_overall_rows_only(tmp_path: Path) -> None:
    run = tmp_path / "20261212-120000_baseline"
    run.mkdir()
    frame = result_frame(_example_result(label="none"))
    frame.to_csv(run / "results.csv", index=False)
    rows = read_baseline_rows(tmp_path, ["yolo26s"])
    assert len(rows) == 1
    assert rows[0]["preprocessing"] == "none"
    assert rows[0]["ap50"] == pytest.approx(0.5)
    assert read_baseline_rows(tmp_path, ["yolo11s"]) == []


def test_discover_restoration_runs_needs_a_checkpoint(tmp_path: Path) -> None:
    finished = tmp_path / "20261212-214356_stage2-ae"
    finished.mkdir()
    (finished / "results.json").write_text("{}", encoding="utf-8")
    (finished / "config.yaml").write_text("stage: stage2\n", encoding="utf-8")
    (finished / "last.pt").write_bytes(b"not really a checkpoint")
    scoring = tmp_path / "20261213-090000_stage2-test"
    scoring.mkdir()
    (scoring / "results.json").write_text("{}", encoding="utf-8")
    (scoring / "config.yaml").write_text("stage: stage2\n", encoding="utf-8")
    found = discover_restoration_runs(tmp_path)
    assert found == [finished]
    assert json.loads((finished / "results.json").read_text()) == {}


# -- the cache is keyed on the weights and on the labels (audit finding 1) -----------


def _collect_with(stage3_config, ground_truth, cache, info, gt_sha) -> dict:
    spec = stage3_config.baseline.models[0]
    _, _, counts = collect_records(
        _PerImageDetector(ground_truth),
        stage3_config,
        ground_truth,
        RestorerTransform(_IdentityRestorer(), "cpu", amp=False),
        "cpu",
        get_logger("test-stage3"),
        cache_dir=cache,
        chunk_images=2,
        fingerprint=cache_fingerprint(stage3_config, spec, info, 2, gt_sha256=gt_sha),
    )
    return counts


def test_two_different_models_never_share_a_cache(stage3_config: Config, ground_truth, tmp_path: Path) -> None:
    """The audit's reproduction: an identity restorer, then a brightening one, same epoch."""
    import dataclasses

    from src.stage3 import ground_truth_sha256, state_dict_sha256

    identity = torch.nn.Conv2d(3, 3, 1, bias=False)
    brighten = torch.nn.Conv2d(3, 3, 1, bias=False)
    with torch.no_grad():
        identity.weight.copy_(torch.eye(3).reshape(3, 3, 1, 1))
        brighten.weight.copy_(2 * torch.eye(3).reshape(3, 3, 1, 1))
    first = dataclasses.replace(_info(), weights_sha256=state_dict_sha256(identity.state_dict()))
    second = dataclasses.replace(_info(), weights_sha256=state_dict_sha256(brighten.state_dict()))
    assert first.weights_sha256 != second.weights_sha256
    cache, gt_hash = tmp_path / "cache", ground_truth_sha256(ground_truth)
    assert _collect_with(stage3_config, ground_truth, cache, first, gt_hash)["computed"] == 2
    assert _collect_with(stage3_config, ground_truth, cache, first, gt_hash)["reused"] == 2
    counts = _collect_with(stage3_config, ground_truth, cache, second, gt_hash)
    assert counts["reused"] == 0 and counts["computed"] == 2, "another model's chunks were served"


def test_a_moved_label_box_discards_the_cache(stage3_config: Config, ground_truth, tmp_path: Path) -> None:
    import copy

    from src.stage3 import ground_truth_sha256

    cache = tmp_path / "cache"
    before = ground_truth_sha256(ground_truth)
    assert _collect_with(stage3_config, ground_truth, cache, _info(), before)["computed"] == 2
    moved = copy.deepcopy(ground_truth)
    victim = next(i for i, b in enumerate(moved.boxes) if len(b))
    moved.boxes[victim] = moved.boxes[victim] + 5.0
    after = ground_truth_sha256(moved)
    assert after != before
    counts = _collect_with(stage3_config, moved, cache, _info(), after)
    assert counts["reused"] == 0 and counts["computed"] == 2


def test_a_checkpoint_without_a_weights_hash_cannot_be_cached(stage3_config: Config) -> None:
    import dataclasses

    spec = stage3_config.baseline.models[0]
    with pytest.raises(ValueError, match="weights hash"):
        cache_fingerprint(stage3_config, spec, dataclasses.replace(_info(), weights_sha256=""), 2, gt_sha256="g")


def test_the_restore_path_hands_the_model_rgb_and_returns_bgr() -> None:
    """Pins the channel convention at the boundary instead of describing it.

    The generator is trained on RGB ``[0, 1]`` (``src/data/datamodule.py``'s
    ``_to_tensor``), and Stage 3 feeds the same restorer from a BGR OpenCV frame.
    A swap anywhere in that chain changes every detection number without raising, so
    it is asserted: a restorer that reverses the channel order must come back out as
    a channel-reversed BGR frame, which only holds if the path went BGR -> RGB in and
    RGB -> BGR out.
    """
    class _ReverseChannels(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> RestorerOutput:  # noqa: D102 - a stub
            return RestorerOutput(restored=x.flip(1))

    bgr = np.zeros((6, 10, 3), dtype=np.uint8)
    bgr[..., 0], bgr[..., 1], bgr[..., 2] = 10, 120, 250  # B, G, R all different
    transform = RestorerTransform(_ReverseChannels(), "cpu", amp=False)
    out = transform(bgr)
    assert out.shape == bgr.shape and out.dtype == np.uint8
    assert np.array_equal(out, bgr[:, :, ::-1]), "the restore path is not BGR in, RGB to the model, BGR out"
    # And the model itself receives RGB in [0, 1]: the value it reverses is R.
    seen: list[torch.Tensor] = []

    class _Recorder(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> RestorerOutput:  # noqa: D102 - a stub
            seen.append(x.detach().clone())
            return RestorerOutput(restored=x)

    RestorerTransform(_Recorder(), "cpu", amp=False)(bgr)
    tensor = seen[0]
    assert tensor.shape[:2] == (1, 3) and tensor.dtype == torch.float32
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0
    assert float(tensor[0, 0].mean()) == pytest.approx(250 / 255.0, abs=1e-6), "channel 0 is not R"
    assert float(tensor[0, 2].mean()) == pytest.approx(10 / 255.0, abs=1e-6), "channel 2 is not B"


def test_the_cache_fingerprint_names_the_pixel_path_it_was_measured_on(
    stage3_config: Config,
) -> None:
    """A change to the frame a restorer is handed must not be served from an older cache.

    The published arms stopped being padded to a multiple of eight, which changes their
    restored pixels without changing the model, the weights or a single detection setting.
    Without a version in the fingerprint, a resumed row would keep the chunks computed the
    old way and report them as this row's.
    """
    from src.stage3 import FRAME_PATH_VERSION

    spec = stage3_config.baseline.models[0]
    fingerprint = cache_fingerprint(stage3_config, spec, _info(), 2, gt_sha256="g")

    assert fingerprint["frame_path"] == FRAME_PATH_VERSION
    # And it is part of what a cache marker is compared against, so an old marker differs.
    older = {key: value for key, value in fingerprint.items() if key != "frame_path"}
    assert older != fingerprint


# ---------------------------------------------------------------------------
# the quality axis: the observer, its file, and the cache
# ---------------------------------------------------------------------------


def _stub_brisque(monkeypatch):
    """A deterministic stand-in for BRISQUE, so these tests need no model files.

    The plumbing is what is under test here: which frames are scored, under which key, and
    what happens when a score cannot be computed. The metric itself has its own known-value
    test in tests/test_quality.py.
    """
    import src.quality

    seen: list[tuple[str, float]] = []

    def fake(frame):
        value = float(np.asarray(frame, dtype=np.float64).mean())
        seen.append(("frame", value))
        return value

    monkeypatch.setattr(src.quality, "brisque", fake)
    return seen


def _measure(stage3_config: Config, ground_truth, row_dir: Path, **kwargs):
    from src.stage3 import measure_row

    # The fixture restorer is an identity, which is exactly the case the row refuses by
    # default. These tests are about the plumbing around the row, so they opt in.
    kwargs.setdefault("allow_unchanged", True)
    return measure_row(
        cfg=stage3_config,
        gt=ground_truth,
        detector=_PerImageDetector(ground_truth),
        detector_spec=stage3_config.baseline.models[0],
        restoration=_info(),
        model=_IdentityRestorer(),
        device="cpu",
        logger=get_logger("test-stage3"),
        row_dir=row_dir,
        amp=False,
        cross_check=False,
        **kwargs,
    )


def test_a_restorer_that_changes_no_frame_is_refused(
    stage3_config: Config, ground_truth, tmp_path: Path
) -> None:
    """An identity restorer would write the baseline row under the restorer's name."""
    from src.stage3 import measure_row

    with pytest.raises(RuntimeError, match="changed none of"):
        measure_row(
            cfg=stage3_config,
            gt=ground_truth,
            detector=_PerImageDetector(ground_truth),
            detector_spec=stage3_config.baseline.models[0],
            restoration=_info(),
            model=_IdentityRestorer(),
            device="cpu",
            logger=get_logger("test-stage3"),
            row_dir=tmp_path,
            amp=False,
            cross_check=False,
        )
    assert not (tmp_path / "row.json").exists()


def test_a_plain_row_records_the_frames_it_changed(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    """The effective n is recorded for a plain alpha=1.0 row, not only for a blended one."""
    from src.stage3 import measure_row

    _stub_brisque(monkeypatch)
    _, row = measure_row(
        cfg=stage3_config,
        gt=ground_truth,
        detector=_PerImageDetector(ground_truth),
        detector_spec=stage3_config.baseline.models[0],
        restoration=_info(),
        model=_HalvingRestorer(),
        device="cpu",
        logger=get_logger("test-stage3"),
        row_dir=tmp_path,
        amp=False,
        cross_check=False,
    )
    assert row["status"] == "ok"
    assert row["blend_alpha"] == 1.0
    assert row["blend_changed_frames"] == len(ground_truth.image_paths)
    assert row["frames_changed"] == len(ground_truth.image_paths)


def test_the_quality_file_is_keyed_by_the_same_id_the_record_has(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    """Two id spaces that look alike would raise as "another run" instead of pairing.

    The observer is handed a key in ``_predict_records``; the record is built from
    ``image_paths[index].stem``. This asserts they are the same string, which is the
    identity the transfer coefficient depends on.
    """
    _stub_brisque(monkeypatch)
    result, row = _measure(stage3_config, ground_truth, tmp_path)
    quality_path = tmp_path / "quality.json"
    assert quality_path.is_file()
    stored = json.loads(quality_path.read_text(encoding="utf-8"))
    # The record's own key, which is the stem of the image path (src/evaluate.py builds
    # every ImageRecord that way); the assertion is that the observer was handed the same.
    record_ids = {path.stem for path in ground_truth.image_paths}
    assert set(stored["rows"]) == record_ids
    assert stored["axis"] == "brisque"
    assert stored["unit"] == "image"
    assert row["quality_axis"] == "brisque"
    assert row["quality_images"] == len(record_ids)
    assert row["quality_failures"] == 0
    for scores in stored["rows"].values():
        assert set(scores) == {"raw", "restored"}
    # An identity restorer restores nothing, so the two scores are the same frame.
    assert all(
        scores["raw"] == pytest.approx(scores["restored"]) for scores in stored["rows"].values()
    )


def test_no_quality_file_is_written_when_the_axis_is_off(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    _stub_brisque(monkeypatch)
    _, row = _measure(stage3_config, ground_truth, tmp_path, measure_quality=False)
    assert not (tmp_path / "quality.json").exists()
    assert row["quality_axis"] is None
    assert row["quality_images"] == 0


def test_a_frame_that_cannot_be_scored_is_counted_not_skipped(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    """A row that quietly scores fewer frames than it has is the failure this refuses."""
    import src.quality

    def exploding(frame):
        raise RuntimeError("no model files")

    monkeypatch.setattr(src.quality, "brisque", exploding)
    _, row = _measure(stage3_config, ground_truth, tmp_path)
    assert row["quality_images"] == 0
    assert row["quality_failures"] == len(ground_truth.image_paths)
    stored = json.loads((tmp_path / "quality.json").read_text(encoding="utf-8"))
    assert len(stored["failures"]) == len(ground_truth.image_paths)
    assert "no model files" in stored["failures"][0]


def test_the_fingerprint_changes_when_the_quality_axis_is_measured(
    stage3_config: Config,
) -> None:
    """A chunk cached before the axis existed skips the frames the axis needs."""
    spec = stage3_config.baseline.models[0]
    without = cache_fingerprint(stage3_config, spec, _info(), 2, gt_sha256="g")
    with_axis = cache_fingerprint(
        stage3_config, spec, _info(), 2, gt_sha256="g", quality="brisque"
    )
    assert without["quality_axis"] == "none"
    assert with_axis["quality_axis"] == "brisque"
    assert without != with_axis


def test_the_amount_of_change_is_recorded_beside_the_quality_scores(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    """LPIPS is the secondary axis and is a distance, not a score: it is stored apart."""
    import src.stage3 as stage3_module

    _stub_brisque(monkeypatch)

    class _Net:
        def __call__(self, first, second):
            class _Value:
                def item(self):
                    return 0.375

            return _Value()

    monkeypatch.setattr(
        stage3_module.QualityObserver, "_distance", lambda self: (_Net(), __import__("torch"))
    )
    _, row = _measure(stage3_config, ground_truth, tmp_path)
    stored = json.loads((tmp_path / "quality.json").read_text(encoding="utf-8"))
    assert stored["change_axis"] == "lpips-delta"
    assert set(stored["change"]) == {path.stem for path in ground_truth.image_paths}
    assert all(value == pytest.approx(0.375) for value in stored["change"].values())
    assert row["quality_change_images"] == len(stored["change"])
    assert row["quality_change_failures"] == 0


def test_a_missing_lpips_is_recorded_not_turned_into_zero(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    import src.stage3 as stage3_module

    _stub_brisque(monkeypatch)
    monkeypatch.setattr(
        stage3_module.QualityObserver, "_distance", lambda self: None
    )
    _, row = _measure(stage3_config, ground_truth, tmp_path)
    stored = json.loads((tmp_path / "quality.json").read_text(encoding="utf-8"))
    assert stored["change"] == {}
    assert row["quality_change_images"] == 0
    assert row["quality_change_failures"] == len(ground_truth.image_paths)
    assert row["quality_images"] > 0


# ---------------------------------------------------------------------------
# one working size for every frame, in every arm
# ---------------------------------------------------------------------------


def test_a_frame_is_downscaled_never_cropped_and_never_upscaled() -> None:
    from src.evaluate import unify_frame

    tall = np.zeros((3240, 4320, 3), dtype=np.uint8)
    resized, factor = unify_frame(tall, 640)
    assert resized.shape[:2] == (480, 640)
    assert factor == pytest.approx(640 / 4320)
    # The aspect ratio is preserved, which a crop would not do.
    assert resized.shape[0] / resized.shape[1] == pytest.approx(3240 / 4320, rel=1e-3)

    small = np.zeros((240, 320, 3), dtype=np.uint8)
    same, factor = unify_frame(small, 640)
    assert same is small
    assert factor == 1.0

    native, factor = unify_frame(tall, 0)
    assert native is tall
    assert factor == 1.0


def test_the_boxes_are_scaled_with_the_frame(stage3_config: Config, ground_truth, monkeypatch) -> None:
    """A record whose boxes stayed at native size would score every prediction against the
    wrong region, and the numbers would still look plausible."""
    from src.evaluate import _predict_records

    cfg = stage3_config
    # The fixture frames are tiny, so a 16 px working size forces a downscale.
    records, _ = _predict_records(
        _PerImageDetector(ground_truth),
        cfg,
        ground_truth,
        cfg.evaluation.preprocessing[0],
        "cpu",
        get_logger("test-stage3"),
        working_size=16,
    )
    for index, record in enumerate(records):
        native = ground_truth.boxes[index]
        assert record.gt_boxes.shape == native.shape
        if native.size:
            assert np.all(record.gt_boxes <= native.max())
            assert record.image_area < float(ground_truth.image_area[index])
    # The factor is the same for the frame and for its boxes: the largest coordinate is at
    # most the working size.
    assert max(record.gt_boxes.max(initial=0.0) for record in records) <= 16.0


def test_rows_measured_at_different_sizes_are_refused() -> None:
    from src.stage3 import require_same_geometry

    assert require_same_geometry([{"preprocessing": "ae", "working_size": 640}]) == 640
    assert require_same_geometry([{"preprocessing": "none"}]) == 0
    with pytest.raises(ValueError, match="different working sizes"):
        require_same_geometry(
            [
                {"preprocessing": "ae(seed=0)", "working_size": 640},
                {"preprocessing": "none", "working_size": 0},
            ]
        )


def test_a_row_records_the_geometry_it_was_measured_at(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    _stub_brisque(monkeypatch)
    _, row = _measure(stage3_config, ground_truth, tmp_path)
    assert row["working_size"] == int(stage3_config.stage3.working_size)
    assert row["frames_downscaled"] == 0  # the fixture frames are already smaller
    assert row["largest_source_area_px"] > 0


def test_a_published_arm_is_marked_published_and_carries_its_licence() -> None:
    """A published checkpoint has no training draw behind it, and its licence is a condition."""
    from src.stage3 import published_checkpoint

    record = published_checkpoint("zero_dce")
    assert record.published is True
    assert record.which == "published"
    assert record.weights == "published"
    assert len(record.weights_sha256) == 64
    assert "NC" in record.licence or "non-commercial" in record.licence.lower()
    with pytest.raises(KeyError):
        published_checkpoint("not_a_family")


def test_a_published_arm_cannot_share_a_cache_with_a_trained_one(stage3_config: Config) -> None:
    from src.stage3 import cache_fingerprint, published_checkpoint

    spec = stage3_config.baseline.models[0]
    published = cache_fingerprint(stage3_config, spec, published_checkpoint("zero_dce"), 2, gt_sha256="g")
    trained = cache_fingerprint(stage3_config, spec, _info(), 2, gt_sha256="g")
    assert published["family"] != trained["family"]
    assert published["weights_sha256"] != trained["weights_sha256"]
    assert published != trained


def test_the_row_records_the_working_size_and_the_network_input_separately(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    """They answer different questions and a reader needs both to compare with a paper."""
    _stub_brisque(monkeypatch)
    _, row = _measure(stage3_config, ground_truth, tmp_path)
    assert row["working_size"] == int(stage3_config.stage3.working_size)
    assert row["network_input_imgsz"] == int(stage3_config.baseline.imgsz)
    assert "not the network's input size" in row["network_input_note"]


def test_a_resumed_row_reuses_chunks_whose_quality_sidecar_exists(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    """A crash after a chunk must not cost that chunk again, and must not lose its scores."""
    import src.quality
    from src.stage3 import QualityObserver, collect_records

    calls = {"n": 0}
    real = src.quality.brisque

    def counting(frame):
        calls["n"] += 1
        return real(frame)

    monkeypatch.setattr(src.quality, "brisque", counting)
    cache = tmp_path / "cache"
    fingerprint = cache_fingerprint(
        stage3_config, stage3_config.baseline.models[0], _info(), 2, gt_sha256="g", quality="brisque"
    )

    def run(observer):
        return collect_records(
            _PerImageDetector(ground_truth),
            stage3_config,
            ground_truth,
            RestorerTransform(_IdentityRestorer(), "cpu", amp=False),
            "cpu",
            get_logger("test-stage3"),
            cache_dir=cache,
            chunk_images=2,
            fingerprint=fingerprint,
            observer=observer,
        )

    first = QualityObserver()
    _, _, counts = run(first)
    assert counts["computed"] == 2 and counts["reused"] == 0
    assert len(first.rows) == len(ground_truth.image_paths)
    assert list(cache.glob("chunk_*.quality.json")), "no sidecar was written beside the chunks"

    calls["n"] = 0
    second = QualityObserver()
    _, _, counts = run(second)
    assert counts["reused"] == 2 and counts["computed"] == 0
    assert calls["n"] == 0, "a reused chunk still scored its frames"
    assert second.rows == first.rows, "the reused run lost the scores it had already measured"


def test_a_chunk_without_a_sidecar_is_recomputed_rather_than_reused_blank(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    from src.stage3 import QualityObserver, collect_records

    _stub_brisque(monkeypatch)
    cache = tmp_path / "cache"
    fingerprint = cache_fingerprint(
        stage3_config, stage3_config.baseline.models[0], _info(), 2, gt_sha256="g", quality="brisque"
    )
    collect_records(
        _PerImageDetector(ground_truth), stage3_config, ground_truth,
        RestorerTransform(_IdentityRestorer(), "cpu", amp=False), "cpu",
        get_logger("test-stage3"), cache_dir=cache, chunk_images=2, fingerprint=fingerprint,
        observer=QualityObserver(),
    )
    for sidecar in cache.glob("chunk_*.quality.json"):
        sidecar.unlink()
    observer = QualityObserver()
    _, _, counts = collect_records(
        _PerImageDetector(ground_truth), stage3_config, ground_truth,
        RestorerTransform(_IdentityRestorer(), "cpu", amp=False), "cpu",
        get_logger("test-stage3"), cache_dir=cache, chunk_images=2, fingerprint=fingerprint,
        observer=observer,
    )
    assert counts["computed"] == 2, "a chunk with no scores beside it was reused anyway"
    assert len(observer.rows) == len(ground_truth.image_paths)


def test_a_stage2_run_is_restored_from_the_drive_tree_only_when_it_has_a_checkpoint(tmp_path) -> None:
    """A session that dies after training must not retrain from epoch 0."""
    from src.baseline_restore import restore_stage2_runs

    drive = tmp_path / "drive" / "results"
    trained = drive / "20261214-010000_stage2-ae"
    trained.mkdir(parents=True)
    (trained / "config.yaml").write_text("stage: stage2\n")
    (trained / "last.pt").write_bytes(b"weights")
    died = drive / "20261214-020000_stage2-vae"
    died.mkdir(parents=True)
    (died / "config.yaml").write_text("stage: stage2\n")
    runs_root = tmp_path / "outputs" / "runs"
    lines: list = []
    # No recipe filter here: this test is about the checkpoint rule. The recipe guard has its
    # own test below.
    assert restore_stage2_runs(drive, runs_root, log=lines.append, recipe=None) == "restored"
    assert (runs_root / trained.name / "last.pt").is_file()
    assert not (runs_root / died.name).exists()
    assert any("no checkpoint" in line for line in lines)
    assert (
        restore_stage2_runs(tmp_path / "nowhere", runs_root, log=lines.append, recipe=None)
        == "absent"
    )


def test_a_stage2_run_of_another_recipe_is_not_restored_from_the_drive(tmp_path) -> None:
    """The withdrawn amp-on runs are on the Drive, and a restored one looks like a result.

    ``restore_stage2_runs`` copied every run with a checkpoint, so a session could bring back a
    checkpoint trained under the recipe this project withdrew, and Stage 3 would then measure it
    and put it in the same table as the re-measured rows with nothing saying which was which.
    The run's own record decides, not its folder name.
    """
    import json

    from src.baseline_restore import restore_stage2_runs

    drive = tmp_path / "drive" / "results"
    approved = drive / "20261214-010000_stage2-ae"
    approved.mkdir(parents=True)
    (approved / "config.yaml").write_text("stage: stage2\n")
    (approved / "last.pt").write_bytes(b"weights")
    (approved / "results.json").write_text(
        json.dumps({"recipe_fingerprint": "approved" * 8}), encoding="utf-8"
    )
    withdrawn = drive / "20261213-133452_stage2-ae"
    withdrawn.mkdir(parents=True)
    (withdrawn / "config.yaml").write_text("stage: stage2\n")
    (withdrawn / "last.pt").write_bytes(b"weights")
    (withdrawn / "results.json").write_text(
        json.dumps({"recipe_fingerprint": "amp-on" * 8}), encoding="utf-8"
    )
    runs_root = tmp_path / "outputs" / "runs"
    lines: list = []
    assert (
        restore_stage2_runs(drive, runs_root, log=lines.append, recipe="approved" * 8)
        == "restored"
    )
    assert (runs_root / approved.name / "last.pt").is_file()
    assert not (runs_root / withdrawn.name).exists(), "a withdrawn run was restored anyway"
    assert any("NOT restored" in line for line in lines)

    # And it can still be brought back deliberately, which is what a reader comparing the two
    # would need.
    other = tmp_path / "other" / "runs"
    assert (
        restore_stage2_runs(
            drive, other, log=lines.append, recipe="approved" * 8, allow_other_recipes=True
        )
        == "restored"
    )
    assert (other / withdrawn.name / "last.pt").is_file()


def test_a_truncated_quality_sidecar_is_recomputed_not_fatal(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    """A half-written sidecar is an interrupted session, not a measurement to trip over.

    The sidecar is what tells a resumed run that a chunk's scores are on disk. It was written
    with a plain ``write_text``, so a session that died mid-write left a truncated file that the
    next run read with ``json.loads`` and died on - where before the sidecar existed the chunk
    was simply recomputed. It is written through a ``.part`` file and a rename now, and a
    sidecar that cannot be parsed is treated as absent.
    """
    from src.stage3 import QualityObserver, collect_records

    _stub_brisque(monkeypatch)
    cache = tmp_path / "cache"
    fingerprint = cache_fingerprint(
        stage3_config, stage3_config.baseline.models[0], _info(), 2, gt_sha256="g", quality="brisque"
    )

    def run(observer):
        return collect_records(
            _PerImageDetector(ground_truth),
            stage3_config,
            ground_truth,
            RestorerTransform(_IdentityRestorer(), "cpu", amp=False),
            "cpu",
            get_logger("test-stage3"),
            cache_dir=cache,
            chunk_images=2,
            fingerprint=fingerprint,
            observer=observer,
        )

    run(QualityObserver())
    sidecars = sorted(cache.glob("chunk_*.quality.json"))
    assert sidecars, "the run wrote no sidecar, so this test would prove nothing"
    sidecars[0].write_text('{"rows": {"2015_00000": ', encoding="utf-8")

    second = QualityObserver()
    _, _, counts = run(second)
    assert counts["computed"] == 1, "the truncated sidecar did not force a recompute"
    assert len(second.rows) == len(ground_truth.image_paths)
    for sidecar in sorted(cache.glob("chunk_*.quality.json")):
        json.loads(sidecar.read_text(encoding="utf-8"))
    assert not list(cache.glob("*.part")), "a .part file was left behind"


def test_a_fully_reused_row_still_reports_the_geometry_it_was_measured_at(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    """A resumed row reported zero frames downscaled, which reads as "nothing was resampled".

    The geometry was accumulated only by the chunks computed in the call, so a row that came
    back entirely from cache claimed it had resampled nothing - the one thing the column exists
    to prevent. It is now read from the source frames for a reused chunk too, so the two passes
    report the same numbers.
    """
    from src.stage3 import QualityObserver, collect_records

    _stub_brisque(monkeypatch)
    cache = tmp_path / "cache"
    fingerprint = cache_fingerprint(
        stage3_config, stage3_config.baseline.models[0], _info(), 2, gt_sha256="g", quality="brisque"
    )

    def run(observer):
        return collect_records(
            _PerImageDetector(ground_truth),
            stage3_config,
            ground_truth,
            RestorerTransform(_IdentityRestorer(), "cpu", amp=False),
            "cpu",
            get_logger("test-stage3"),
            cache_dir=cache,
            chunk_images=2,
            fingerprint=fingerprint,
            observer=observer,
            working_size=32,
        )

    _, _, fresh = run(QualityObserver())
    _, _, resumed = run(QualityObserver())
    assert resumed["reused"] == fresh["computed"], "the second pass did not come from cache"
    for key in ("frames_downscaled", "largest_source_area_px"):
        assert resumed[key] == fresh[key], (
            f"{key} changed between the measuring pass and the resumed one: "
            f"{fresh[key]} then {resumed[key]}"
        )
    assert fresh["frames_downscaled"] == len(ground_truth.image_paths)


def test_the_cache_fingerprint_carries_the_working_size(stage3_config: Config) -> None:
    """A chunk measured at native size cannot serve a row measured at 640.

    The baseline fingerprint carried the working size and the restored row's did not, so a
    change of working size left the old chunks reusable and handed one geometry's detections to
    a row claiming the other - the same defect the geometry guard exists to catch, one layer
    down.
    """
    from dataclasses import replace

    info = _info()
    spec = stage3_config.baseline.models[0]
    at_640 = cache_fingerprint(stage3_config, spec, info, 2, gt_sha256="g", quality="brisque")
    native_cfg = replace(stage3_config, stage3=replace(stage3_config.stage3, working_size=0))
    native = cache_fingerprint(native_cfg, spec, info, 2, gt_sha256="g", quality="brisque")
    assert at_640["working_size"] == 640
    assert native["working_size"] == 0
    assert at_640 != native, "a change of working size left the fingerprint unchanged"


def test_the_expected_baseline_rows_follow_the_detectors_being_measured(tmp_path) -> None:
    """The check and the producer disagreed about cardinality, on the recovery path.

    The baseline pass writes one row per detector per preprocessing variant, and the notebook's
    check demanded the literal six. Narrowing Stage 3 to the primary detector therefore made a
    session that recomputed the baseline correctly produce three rows, fail its own check for
    the three it was never going to produce, and stop before training - and it only fired once
    the six-row Drive copy was gone, which is exactly what the recovery path exists for.
    """

    from src.baseline_restore import baseline_rows_for, restore_baseline_rows

    assert baseline_rows_for(["yolo26s"]) == ("yolo26s-none", "yolo26s-gamma", "yolo26s-clahe")
    assert len(baseline_rows_for(["yolo26s", "yolo11s"])) == 6
    with pytest.raises(ValueError, match="no baseline rows are defined"):
        baseline_rows_for(["not-a-detector"])

    drive = tmp_path / "drive" / "results" / "cache" / "stage3-baseline"
    for name in baseline_rows_for(["yolo26s"]):
        row = drive / name
        row.mkdir(parents=True)
        (row / "chunk_00000_00003.npz").write_bytes(b"chunk")

    three = tmp_path / "outputs" / "cache" / "stage3-baseline"
    lines: list = []
    assert restore_baseline_rows(drive, three, log=lines.append, detectors=["yolo26s"]) == "restored"
    assert len(list(three.iterdir())) == 3

    # And the six-row contract is unchanged: the same three rows are not a two-detector baseline.
    six = tmp_path / "outputs" / "cache" / "stage3-baseline-six"
    assert restore_baseline_rows(drive, six, log=lines.append) == "absent"


def test_reading_a_chunk_decompresses_each_array_once(monkeypatch, tmp_path: Path) -> None:
    """A record's arrays are views of one decompression per chunk, not one copy each.

    Indexing an ``NpzFile`` re-opens and re-decompresses the whole array on every access,
    and the slice a record keeps is a view of it, so it pins that whole copy alive: reading
    a chunk that way cost ``chunk_images ** 2`` times the bytes per image for every row.
    Measured on a 2,563-frame row with fifteen detections per image, that is 7.5 s and
    1.3 GB of resident memory against 0.0 s and nothing beyond the interpreter's own
    footprint - and the statistics step holds eight such rows at once, which is the
    difference between fitting on a twelve-gigabyte runtime and being killed on it after
    the training is already spent. The decompressions are counted here, and every record in
    the chunk has to share one base array, so the per-image read cannot come back without
    failing this test.
    """
    import src.stage3 as stage3

    chunk = tmp_path / "chunk_00000_00004.npz"
    written = [
        ImageRecord(
            image_id=f"2015_{index:05d}.jpg",
            gt_boxes=np.array([[10.0 + index, 10.0, 50.0 + index, 50.0]]),
            gt_classes=np.array([2]),
            pred_boxes=np.array([[10.0 + index, 10.0, 50.0 + index, 50.0]] * 3),
            pred_classes=np.array([2, 2, 2]),
            pred_scores=np.array([0.9, 0.5, 0.1]),
            brightness=30.0,
            image_area=640.0 * 480.0,
        )
        for index in range(4)
    ]
    stage3._save_records(chunk, written)
    with np.load(chunk) as stored:
        arrays = sorted(stored.files)

    reads: list[str] = []
    original = np.lib.npyio.NpzFile.__getitem__

    def counted(self, key):
        reads.append(key)
        return original(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", counted)
    loaded = stage3._load_records(chunk)

    # One decompression per array in the file, not one per array per image.
    assert sorted(reads) == arrays

    # The records hold views of those arrays, so the chunk is resident once, not once
    # per record: four images here, four hundred in a real chunk.
    assert len({id(record.pred_boxes.base) for record in loaded}) == 1
    assert len({id(record.gt_boxes.base) for record in loaded}) == 1

    assert [record.image_id for record in loaded] == [record.image_id for record in written]
    for loaded_record, source in zip(loaded, written):
        assert np.array_equal(loaded_record.pred_boxes, source.pred_boxes)
        assert np.array_equal(loaded_record.pred_scores, source.pred_scores)
        assert np.array_equal(loaded_record.gt_classes, source.gt_classes)
        assert loaded_record.brightness == source.brightness


# ---------------------------------------------------------------------------
# every arm that was asked for, or none
# ---------------------------------------------------------------------------


def test_a_run_that_cannot_be_loaded_stops_the_pass_instead_of_dropping_its_arm(
    monkeypatch, tmp_path: Path
) -> None:
    """A Stage 3 pass measures the arms it was asked for, or it does not report a table.

    The defect this pins: a Stage 2 run whose checkpoint was missing or unreadable was
    skipped with one warning line, the other arms were measured, and the run finished with
    ``stage3.json`` written - so the table carried two families where the grid asks for
    three, and nothing in the table said which one was absent.
    """
    import src.stage3 as stage3

    good = tmp_path / "20261215-101500_stage2-ae"
    broken = tmp_path / "20261215-101500_stage2-vae"
    good.mkdir()
    broken.mkdir()

    def fake_load(run_dir, which="last", device=None, logger=None, trusted=False):
        if Path(run_dir) == broken:
            raise FileNotFoundError(f"{run_dir}/last.pt does not exist")
        return ("model", "checkpoint")

    monkeypatch.setattr(stage3, "load_restoration", fake_load)

    with pytest.raises(UnmeasurableArmsError) as raised:
        load_arms([good, broken], "last", "cpu", None)

    message = str(raised.value)
    assert broken.name in message, "the error has to name the run that could not be loaded"
    assert "last.pt" in message, "and the reason, not only that something failed"
    assert "--checkpoints" in message, "and the way to measure a subset deliberately"


def test_every_requested_run_is_loaded_in_order_when_they_all_load(monkeypatch, tmp_path: Path) -> None:
    import src.stage3 as stage3

    first = tmp_path / "20261215-101500_stage2-ae"
    second = tmp_path / "20261215-101500_stage2-gan"
    first.mkdir()
    second.mkdir()
    monkeypatch.setattr(
        stage3, "load_restoration", lambda run_dir, *a, **k: (str(run_dir.name), "checkpoint")
    )

    arms = load_arms([first, second], "last", "cpu", None)

    assert [model for model, _ in arms] == [first.name, second.name]


def test_an_interrupted_chunk_write_leaves_nothing_a_cache_reader_picks_up(
    tmp_path: Path, monkeypatch
) -> None:
    """A chunk killed mid-write must not be counted, read, or copied as a chunk.

    Every reader of this cache finds chunks with ``glob("chunk_*.npz")``, and a half-written
    ``chunk_00000_00002.part.npz`` matches that pattern. Then ``count_cached_frames`` counts
    frames the row does not hold, ``read_cached_records`` tries to decode the fragment, and
    ``restore_baseline_rows`` copies it into the restored cache, where the count no longer
    matches the split and ``discard_rows_not_covering`` deletes a whole baseline row over it.
    """
    import src.stage3 as stage3

    cache = tmp_path / "row"
    cache.mkdir()
    first = cache / "chunk_00000_00002.npz"
    second = cache / "chunk_00002_00004.npz"

    def record(index: int) -> ImageRecord:
        return ImageRecord(
            image_id=f"2015_{index:05d}.jpg",
            gt_boxes=np.array([[10.0, 10.0, 50.0, 50.0]]),
            gt_classes=np.array([2]),
            pred_boxes=np.zeros((0, 4)),
            pred_classes=np.zeros(0, dtype=np.int64),
            pred_scores=np.zeros(0),
            brightness=30.0,
            image_area=640.0 * 480.0,
        )

    stage3._save_records(first, [record(0), record(1)])

    # The write of the second chunk is interrupted after the bytes have started.
    def interrupted(path, **arrays):
        Path(path).write_bytes(b"half a chunk")
        raise KeyboardInterrupt

    monkeypatch.setattr(stage3.np, "savez_compressed", interrupted)
    with pytest.raises(KeyboardInterrupt):
        stage3._save_records(second, [record(2), record(3)])
    monkeypatch.undo()

    assert not second.exists()
    assert [path.name for path in cache.glob("chunk_*.npz")] == [first.name]
    assert stage3.count_cached_frames(cache) == 2
    assert [item.image_id for item in stage3.read_cached_records(cache)] == [
        "2015_00000.jpg",
        "2015_00001.jpg",
    ]


def test_a_chunk_that_cannot_be_decoded_names_the_file_and_the_fix(tmp_path: Path) -> None:
    """A cache copied to a Drive, or a file left half-written, must not be a bare BadZipFile.

    Both readers raised zipfile's own error, which names neither the row nor the file nor what
    to do, in the middle of a five-hour run. The rest of the cache is good, so the answer is one
    file to delete and one row to re-measure.
    """
    import numpy as np

    from src.stage3 import count_cached_frames, read_cached_records

    cache = tmp_path / "cache"
    cache.mkdir()
    np.savez(
        cache / "chunk_00000_00001.npz",
        image_id=np.array(["a"]),
        brightness=np.array([0.1]),
        image_area=np.array([100.0]),
        n_gt=np.array([1]),
        n_pred=np.array([1]),
        gt_boxes=np.array([[1.0, 1.0, 5.0, 5.0]]),
        gt_classes=np.zeros(1, dtype=np.int64),
        pred_boxes=np.array([[1.5, 1.5, 5.5, 5.5]]),
        pred_classes=np.zeros(1, dtype=np.int64),
        pred_scores=np.array([0.9]),
    )
    damaged = cache / "chunk_00001_00002.npz"
    damaged.write_bytes(b"PK\x03\x04truncated")

    for reader in (read_cached_records, count_cached_frames):
        with pytest.raises(ValueError) as excinfo:
            reader(cache)
        message = str(excinfo.value)
        assert "chunk_00001_00002.npz" in message, message
        assert "Delete that file" in message, message
def test_the_frame_hash_changes_when_a_frame_is_rewritten(tmp_path: Path) -> None:
    """The cache fingerprint must cover the pixels, not only the labels.

    A tree re-converted from a re-encoded source keeps its label files byte for byte, so
    the ground-truth hash is unchanged and, without this, the old chunks would be served
    for frames that were never scored. The manifest is cached, so the second call has to
    cost a stat pass and still notice a rewritten frame.
    """
    import src.stage3 as stage3
    from src.evaluate import GroundTruthIndex

    images = tmp_path / "images" / "test"
    images.mkdir(parents=True)
    first, second = images / "a.jpg", images / "b.jpg"
    first.write_bytes(b"frame a")
    second.write_bytes(b"frame b")
    gt = GroundTruthIndex(
        image_paths=[first, second],
        boxes=[np.zeros((0, 4)), np.zeros((0, 4))],
        classes=[np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)],
        brightness=np.asarray([1.0, 2.0]),
        image_area=np.asarray([640.0 * 480.0, 640.0 * 480.0]),
    )
    cfg = load_config(CONFIG_PATH, overrides=[f"outputs.root={tmp_path / 'outputs'}"])

    original = stage3.frames_sha256(gt, cfg, None)
    assert original and original == stage3.frames_sha256(gt, cfg, None)

    first.write_bytes(b"frame a, re-encoded")
    assert stage3.frames_sha256(gt, cfg, None) != original


def test_the_frame_hash_reaches_the_cache_and_a_changed_frame_discards_it(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    """The frame hash closed the worst attack of the day; this pins that it is wired in.

    Inverting every test frame while leaving the labels byte-identical was served from the
    cache until ``frames_sha256`` entered the fingerprint. The test above pins the hash
    itself, and a hash nobody hands to the fingerprint is worth nothing: this pins that the
    fingerprint a row builds carries it, and that a frame that changed really does discard
    the cached chunks instead of merely changing a value in a dictionary.
    """
    from PIL import Image

    import src.stage3 as stage3

    _stub_brisque(monkeypatch)
    recorded: dict[str, dict] = {}
    real = stage3.cache_fingerprint

    def recording(*args, **kwargs):
        recorded["row"] = dict(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(stage3, "cache_fingerprint", recording)

    cache = tmp_path / "cache"

    def run(detector) -> None:
        stage3.measure_row(
            cfg=stage3_config,
            gt=ground_truth,
            detector=detector,
            detector_spec=stage3_config.baseline.models[0],
            restoration=_info(),
            model=_HalvingRestorer(),
            device="cpu",
            logger=get_logger("test-stage3"),
            row_dir=tmp_path / "row",
            amp=False,
            cross_check=False,
            cache_dir=cache,
            chunk_images=2,
        )

    first = _PerImageDetector(ground_truth)
    run(first)
    expected = stage3.frames_sha256(ground_truth, stage3_config, None)
    assert expected
    assert recorded["row"].get("frames") == expected, (
        "the row's fingerprint is not handed the frame hash, so a re-conversion that keeps the "
        "labels identical would be served detections made on the old pictures"
    )
    assert first.calls > 0

    unchanged = _PerImageDetector(ground_truth)
    run(unchanged)
    assert unchanged.calls == 0, "an unchanged tree should come off the cache"

    frame = Path(ground_truth.image_paths[0])
    Image.fromarray(np.full((48, 64, 3), 200, dtype=np.uint8)).save(frame)

    changed = _PerImageDetector(ground_truth)
    run(changed)
    assert changed.calls > 0, (
        "the cached chunks were served on frames that changed: the frame hash is not reaching "
        "the cache decision"
    )


def test_the_baseline_fingerprint_is_handed_the_frame_hash(
    stage3_config: Config, ground_truth, monkeypatch
) -> None:
    """The baseline rows have their own fingerprint, and it is the other half of the same fix."""
    import src.stage3 as stage3

    recorded: dict[str, dict] = {}
    real = stage3.baseline_fingerprint

    def recording(*args, **kwargs):
        recorded["baseline"] = dict(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(stage3, "baseline_fingerprint", recording)

    stage3.collect_baseline_records(
        _PerImageDetector(ground_truth),
        stage3_config,
        ground_truth,
        stage3_config.baseline.models[0],
        stage3_config.evaluation.preprocessing[0],
        "cpu",
        get_logger("test-stage3"),
        chunk_images=2,
    )
    expected = stage3.frames_sha256(ground_truth, stage3_config, None)
    assert expected
    assert recorded["baseline"].get("frames") == expected, (
        "the baseline fingerprint is not handed the frame hash, so a baseline row could be "
        "reused on frames it never scored"
    )


def test_a_per_image_index_that_will_not_parse_names_the_file_and_the_fix(
    tmp_path: Path,
) -> None:
    """Four scripts read per_image.json and each let JSONDecodeError out unnamed.

    run_stats, make_mde (twice) and find_failure_cases all called json.loads on the file
    directly, so a truncated or half-written copy failed with "Expecting value: line 1
    column 1 (char 0)" and nothing saying which file, which run, or what to do - from the
    scripts whose job is to explain a run that has already finished.
    """
    from src.stage3 import load_per_image_index

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "per_image.json").write_text('{"rows": [', encoding="utf-8")
    with pytest.raises(ValueError) as raised:
        load_per_image_index(run_dir)
    message = str(raised.value)
    assert str(run_dir / "per_image.json") in message
    assert "run_stage3.py" in message
    assert "partial write" in message


def test_a_label_that_is_not_a_box_is_counted_and_left_out_of_the_ground_truth(
    stage3_config: Config,
) -> None:
    """A nan coordinate, and a box with no extent, entered the ground truth as objects.

    ``float()`` accepts nan and inf, and every comparison with a nan is false, so such a box
    passed the clip, the range check and the duplicate check untouched: it became a
    ground-truth object that no detection can ever match, which caps recall with no count
    anywhere saying why. A width or height of zero or less is the same defect, and the
    converter already drops those from the authors' annotations. Both are now counted and
    left out, and the count names the file and line.
    """
    _write_split(stage3_config, images=2)
    labels = stage3_config.paths.exdark_coco / "labels" / stage3_config.baseline.split
    victim = sorted(labels.glob("*.txt"))[0]
    victim.write_text("2 nan nan 0.1 0.1\n2 0.5 0.5 0 0\n", encoding="utf-8")

    ground_truth = build_ground_truth(stage3_config, get_logger("test-stage3"))

    # The other frame keeps the two boxes the fixture wrote; this one loses both of its own.
    assert sum(len(boxes) for boxes in ground_truth.boxes) == 2
    assert len(ground_truth.boxes[0]) == 0
    assert ground_truth.anomalies["non_finite"] == 1
    assert ground_truth.anomalies["degenerate"] == 1
    assert ground_truth.anomalies["non_finite_files"] == [f"{victim.name}:1"]
    assert ground_truth.anomalies["degenerate_files"] == [f"{victim.name}:2"]
    for boxes in ground_truth.boxes:
        assert np.isfinite(np.asarray(boxes, dtype=float)).all()


def test_a_nan_label_is_reported_by_the_data_card_anomaly_count(tmp_path: Path) -> None:
    """The count that names the file is the one the card, verify_data and Stage 3 all print."""
    from src.data.exdark_to_yolo import label_anomalies

    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "a.txt").write_text(
        "2 nan 0.5 0.2 0.2\n2 inf 0.5 0.2 0.2\n2 0.5 0.5 0.0 0.2\n2 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    found = label_anomalies(labels, [2])

    assert found["non_finite"] == 2
    assert found["degenerate"] == 1
    assert found["duplicate"] == 0
    assert found["non_finite_files"] == ["a.txt:1", "a.txt:2"]
    assert found["degenerate_files"] == ["a.txt:3"]


def test_an_image_with_no_label_file_is_named_rather_than_silently_dropped(
    stage3_config: Config,
) -> None:
    """A frame whose label file is gone leaves the ground truth and nothing said so.

    The frames are walked from the label files, so an image without one is not measured at
    all: the run covers fewer frames than the split holds while ``subset`` stays false, and
    the membership check cannot see it because the image itself is a member. The conversion
    writes a label file for every frame, so the count and the names are the only sign that a
    file was deleted or never copied.
    """
    _write_split(stage3_config, images=3)
    labels = stage3_config.paths.exdark_coco / "labels" / stage3_config.baseline.split
    victim = sorted(labels.glob("*.txt"))[1]
    victim.unlink()

    ground_truth = build_ground_truth(stage3_config, get_logger("test-stage3"))

    assert len(ground_truth.image_paths) == 2
    assert ground_truth.anomalies["missing_label_files"] == 1
    assert ground_truth.anomalies["missing_label_examples"] == [victim.stem]


# --------------------------------------------------------------------------------------
# load_restoration: which weights produced the number. Every other test stubs the arm, so
# the one decision the whole paper rests on had no test of its own.
# --------------------------------------------------------------------------------------


@pytest.fixture
def trained_ae_run(tmp_path: Path) -> Path:
    """A real Stage 2 run on synthetic pairs: last.pt, best.pt, results.json, config.yaml."""
    from src.data.synthetic import build_synthetic_lol
    from src.train import train_family

    data_root = tmp_path / "data"
    build_synthetic_lol(
        data_root / "raw" / "lol" / "lol_dataset", train_pairs=6, val_pairs=3, size=(96, 64)
    )
    config = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "stage2.yaml",
        [
            f"paths.data_root={data_root}",
            "device=cpu",
            "num_workers=0",
            "stage2.restoration.batch=2",
            "stage2.restoration.eval_batch=2",
            "stage2.restoration.data.patch_size=64",
            'stage2.restoration.data.split_file=""',
            "stage2.restoration.data.val_count=2",
            "stage2.restoration.preview_images=1",
            "stage2.restoration.epochs=1",
            "stage2.restoration.loss.perceptual_pretrained=false",
            "stage2.restoration.eval_lpips=false",
        ],
    )
    run_dir = tmp_path / "run"
    train_family("ae", 0, config, get_logger("test-stage3"), run_dir)
    return run_dir


def test_load_restoration_reads_the_checkpoint_the_row_names(trained_ae_run: Path, monkeypatch) -> None:
    """``which`` has to decide the file, and the weights have to be the ones in that file.

    ``last`` and ``best`` are two different files and a Stage 2 run can keep them apart (its
    primary row is the last epoch, its secondary the best one). A loader that ignored
    ``which``, or that fell back to the other file when one was missing, would measure a
    model the row does not name - and nothing downstream compares the file with the record.
    """
    import src.stage3 as stage3

    opened: list[str] = []
    real_load_payload = stage3.load_payload

    def recording(path, *args, **kwargs):
        opened.append(Path(path).name)
        return real_load_payload(path, *args, **kwargs)

    monkeypatch.setattr(stage3, "load_payload", recording)

    model, info = stage3.load_restoration(trained_ae_run, "last", device="cpu")
    assert opened == ["last.pt"], opened
    assert info.which == "last"
    assert info.run_dir == trained_ae_run
    assert info.family == "ae"
    assert info.epoch >= 1
    assert info.parameters > 0
    assert model.training is False
    assert all(not parameter.requires_grad for parameter in model.parameters())
    # The record describes the file: the hash is of the weights that were just loaded.
    assert info.weights_sha256 == stage3.state_dict_sha256(model.state_dict())

    opened.clear()
    _, best = stage3.load_restoration(trained_ae_run, "best", device="cpu")
    assert opened == ["best.pt"], opened
    assert best.which == "best"
    assert best.weights_sha256 == stage3.state_dict_sha256(
        stage3.load_restoration(trained_ae_run, "best", device="cpu")[0].state_dict()
    )


def test_load_restoration_takes_the_weights_the_run_reported(trained_ae_run: Path) -> None:
    """EMA when the run kept one, the raw weights otherwise: the Stage 2 table's own choice.

    The Stage 2 table reports the EMA average when the config keeps one, so a Stage 3 row
    measured from the raw weights would be a different model from the one the table
    describes, and both would look right.
    """
    import src.stage3 as stage3
    from src.checkpoint import load_payload

    payload = load_payload(trained_ae_run / "last.pt", device="cpu")
    run_config = stage3.read_run_config(trained_ae_run)
    expected = "ema" if run_config.stage2.restoration.optimizer.ema else "raw"

    model, info = stage3.load_restoration(trained_ae_run, "last", device="cpu")

    assert info.weights == expected
    reference = stage3._load_state(payload, expected)[0]
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, reference[name]), name


def test_load_restoration_refuses_a_family_the_run_does_not_list(
    trained_ae_run: Path, monkeypatch
) -> None:
    """A checkpoint's family has to be one the run's own config names, or it is not that run.

    The architecture is built from the run's config, so a family the config does not list is
    a checkpoint from somewhere else: loading it would either fail obscurely or build the
    wrong network and quietly measure something that is not the row.
    """
    import src.stage3 as stage3

    real = stage3.read_run_config

    def only_vae(run_dir):
        import dataclasses

        config = real(run_dir)
        restoration = dataclasses.replace(config.stage2.restoration, families=("vae",))
        stage2 = dataclasses.replace(config.stage2, restoration=restoration)
        return dataclasses.replace(config, stage2=stage2)

    monkeypatch.setattr(stage3, "read_run_config", only_vae)

    with pytest.raises(ValueError, match=r"holds a 'ae' run, which that run's config does not list"):
        stage3.load_restoration(trained_ae_run, "last", device="cpu")


def test_load_restoration_refuses_a_checkpoint_the_run_did_not_write(trained_ae_run: Path) -> None:
    """The record and the file have to agree: a swapped checkpoint is refused, not measured.

    ``verify_digest`` is the only thing tying a row's number to the bytes it came from, and
    nothing exercised it through this loader.
    """
    import shutil

    from src.checkpoint import CheckpointError

    copy = trained_ae_run.parent / "swapped"
    shutil.copytree(trained_ae_run, copy)
    # A valid checkpoint from the same run, in the other file's place: the payload loads, so
    # only the digest can tell that this is not the file the run recorded under that name.
    shutil.copy2(trained_ae_run / "best.pt", copy / "last.pt")

    with pytest.raises(CheckpointError):
        import src.stage3 as stage3

        stage3.load_restoration(copy, "last", device="cpu")


def test_load_restoration_refuses_a_checkpoint_name_it_does_not_have(trained_ae_run: Path) -> None:
    """``which`` is not free text: an unknown name names the two that exist."""
    import src.stage3 as stage3

    with pytest.raises(ValueError, match=r"unknown checkpoint 'middle'"):
        stage3.load_restoration(trained_ae_run, "middle", device="cpu")

    empty = trained_ae_run.parent / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match=r"last\.pt does not exist"):
        stage3.load_restoration(empty, "last", device="cpu")


def test_every_row_records_the_digest_of_the_detector_it_measured_with(
    stage3_config: Config, ground_truth, tmp_path: Path, monkeypatch
) -> None:
    """A row is a measurement, and the instrument is half of it.

    The row carried the detector's file name and nothing about the bytes behind it, so a
    re-released asset under the same name would have changed the instrument with the row
    still looking identical. A published checkpoint is identified by the digest the loader
    already verifies before loading it; a checkpoint this project did not pin is identified
    by hashing the tensors that were loaded.
    """
    from src.external import DETECTOR_WEIGHTS

    import src.stage3 as stage3

    _stub_brisque(monkeypatch)
    _, row = stage3.measure_row(
        cfg=stage3_config,
        gt=ground_truth,
        detector=_PerImageDetector(ground_truth),
        detector_spec=stage3_config.baseline.models[0],
        restoration=_info(),
        model=_HalvingRestorer(),
        device="cpu",
        logger=get_logger("test-stage3"),
        row_dir=tmp_path / "row",
        amp=False,
        cross_check=False,
        cache_dir=tmp_path / "cache",
        chunk_images=2,
    )

    weights = stage3_config.baseline.models[0].weights
    pinned = DETECTOR_WEIGHTS.get(Path(weights).name)
    assert pinned is not None, f"{weights} is expected to be a pinned checkpoint"
    assert row["detector_weights"] == weights
    assert row["detector_weights_sha256"] == pinned.sha256
    assert row["detector_weights_digest_source"].startswith("published file")


def test_a_stage1_row_records_the_detectors_digest(
    monkeypatch: pytest.MonkeyPatch, stage3_config: Config, ground_truth, tmp_path: Path
) -> None:
    """Stage 1's rows are the baseline every restored delta is measured against.

    The digest reached Stage 3's rows first and Stage 1's were left naming the detector and
    nothing else, so the rows a restored number is subtracted from could not say which bytes
    produced them. Both stages now record it from the model they loaded, and results.json
    carries it for every variant.
    """
    import torch

    import src.evaluate as evaluate
    from src.config import ModelSpec, PreprocessSpec
    from src.stage3 import state_dict_sha256

    class Model:
        def state_dict(self):
            return {"weight": torch.arange(4, dtype=torch.float32)}

    model = Model()
    stub = VariantResult(
        model="my-own",
        role="primary",
        weights="my-own.pt",
        preprocessing="none",
        parameters=4,
        gflops=None,
        images=0,
        instances=0,
        map50=0.0,
        map50_95=0.0,
    )
    monkeypatch.setattr(evaluate, "_predict_records", lambda *a, **k: ([], {}))
    monkeypatch.setattr(evaluate, "score_records", lambda *a, **k: stub)

    result, _ = evaluate._score_variant(
        ModelSpec(name="my-own", weights="my-own.pt", role="primary"),
        PreprocessSpec(name="none"),
        model,
        stage3_config,
        ground_truth,
        "cpu",
        get_logger("test-stage1-digest"),
        tmp_path,
    )

    assert result.weights_sha256 == state_dict_sha256(model.state_dict())
    assert result.weights_digest_source == "loaded tensors"
    assert result.as_dict()["weights_sha256"] == result.weights_sha256
    assert result.as_dict()["weights_digest_source"] == "loaded tensors"


def test_an_unpinned_detector_is_identified_by_its_tensors(tmp_path: Path) -> None:
    """A detector this project did not pin has no published digest, so the tensors are hashed."""

    """A detector this project did not pin has no published digest, so the tensors are hashed."""
    import torch

    import src.stage3 as stage3

    class Model:
        def state_dict(self):
            return {"weight": torch.arange(4, dtype=torch.float32)}

    digest, source = stage3.detector_weights_digest("my-own-weights.pt", Model())

    assert source == "loaded tensors"
    assert digest == stage3.state_dict_sha256(Model().state_dict())
    assert len(digest) == 64


# --------------------------------------------------------------------------------------
# The per-image table: the units behind every paired comparison, written out.
# --------------------------------------------------------------------------------------


def _per_image_script():
    """The script under test, imported by path so its argparse does not run."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "make_per_image_table.py"
    spec = importlib.util.spec_from_file_location("make_per_image_table", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _refusal_run(tmp_path: Path, monkeypatch, rows: list[dict], cache_dir: Path | None):
    """A Stage 3 run whose per_image.json names ``rows``, with a config pointed at tmp_path."""
    import json

    module = _per_image_script()
    run_dir = tmp_path / "20260101-000000_stage3"
    run_dir.mkdir()
    (run_dir / "per_image.json").write_text(
        json.dumps({"note": "test", "rows": rows}), encoding="utf-8"
    )
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "stage1.yaml",
        [f"paths.data_root={tmp_path}", f"outputs.root={tmp_path / 'outputs'}", "device=cpu"],
    )
    monkeypatch.setattr(module, "read_config", lambda args: config)
    return module, run_dir


def test_the_table_refuses_every_shape_of_missing_or_unreadable_cache(
    tmp_path: Path, monkeypatch
) -> None:
    """Each way a cache can be absent or unreadable ends in the sentence, not a traceback.

    Two shapes were named when this script was written and the rest escaped as exceptions. A
    reader running it on a damaged run is the one person who needs to be told which row is
    wrong, so every shape takes the same path: one log line, no CSV, exit 2.
    """
    shapes: list[tuple[str, list[dict], str | None, str]] = [
        (
            "a row that records no cache at all",
            [{"detector": "yolo26s", "preprocessing": "none", "seed": 0, "images": 2}],
            None,
            "names no cache",
        ),
        (
            "a cache directory that holds no chunk",
            [
                {
                    "detector": "yolo26s",
                    "preprocessing": "ae(seed=0)",
                    "seed": 0,
                    "images": 2,
                    "cache": "empty_cache",
                }
            ],
            "empty_cache",
            "cannot be read",
        ),
        (
            "a chunk that is not a readable archive",
            [
                {
                    "detector": "yolo26s",
                    "preprocessing": "ae(seed=0)",
                    "seed": 0,
                    "images": 2,
                    "cache": "damaged_cache",
                }
            ],
            "damaged_cache",
            "cannot be read",
        ),
    ]
    for index, (description, rows, cache_name, expected) in enumerate(shapes):
        case = tmp_path / f"case{index}"
        case.mkdir()
        cache = case / cache_name if cache_name else None
        if cache_name:
            # The record is read relative to the project root, so name the cache absolutely.
            for row in rows:
                row["cache"] = str(cache)
        module, run_dir = _refusal_run(case, monkeypatch, rows, cache)
        if cache_name == "damaged_cache":
            (cache / "chunk_0000.npz").write_bytes(b"not an archive")
        code = module.main(["--stage3-run", str(run_dir)])
        assert code == 2, description
        assert list(case.rglob("per_image_scores.csv")) == [], description
        log = " ".join(
            path.read_text(encoding="utf-8", errors="replace") for path in case.rglob("*.log")
        )
        assert expected in log, f"{description}: the refusal never reached the log"


def test_the_table_refuses_a_per_image_index_it_cannot_read(tmp_path: Path, monkeypatch) -> None:
    """An unparsable per_image.json is a refusal, not a traceback."""
    module = _per_image_script()
    run_dir = tmp_path / "20260101-000000_stage3"
    run_dir.mkdir()
    (run_dir / "per_image.json").write_text("{not json", encoding="utf-8")
    config = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "stage1.yaml",
        [f"paths.data_root={tmp_path}", f"outputs.root={tmp_path / 'outputs'}", "device=cpu"],
    )
    monkeypatch.setattr(module, "read_config", lambda args: config)

    assert module.main(["--stage3-run", str(run_dir)]) == 2
    assert list(tmp_path.rglob("per_image_scores.csv")) == []


def test_the_table_refuses_a_frame_that_appears_twice() -> None:
    """A frame counted twice would double it in every interval recomputed from the CSV."""
    import pandas as pd

    module = _per_image_script()
    row = {
        "detector": "yolo26s",
        "arm": "ae(seed=0)",
        "seed": 0,
        "frame": "2015_00001",
        "coco_id": 18,
    }
    clean = pd.DataFrame([row, {**row, "frame": "2015_00002"}])
    repeated = pd.DataFrame([row, row, {**row, "frame": "2015_00002"}])

    assert module.duplicate_frames(clean) == []
    assert module.duplicate_frames(pd.DataFrame()) == []
    assert module.duplicate_frames(repeated) == [
        {
            "detector": "yolo26s",
            "arm": "ae(seed=0)",
            "seed": 0,
            "frame": "2015_00001",
            "coco_id": 18,
        }
    ]


# --------------------------------------------------------------------------------------
# The frame list: which frames a row actually measured, each with its own hash.
# --------------------------------------------------------------------------------------


def _frame_list_script():
    """The script under test, imported by path so its argparse does not run."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "make_frame_list.py"
    spec = importlib.util.spec_from_file_location("make_frame_list", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _frame_list_run(tmp_path: Path, monkeypatch, *, drop: str | None = None):
    """A run whose one row measured three frames of a three-frame split.

    The frames are written in an order that is not their name order, so a list that kept the
    measurement order instead of sorting would be visible in the test.
    """
    import hashlib
    import json

    import src.stage3 as stage3

    module = _frame_list_script()
    images_dir = tmp_path / "processed" / "exdark_yolo_coco80" / "images" / "test"
    images_dir.mkdir(parents=True)
    contents = {"2015_00002": b"second frame", "2015_00001": b"first frame", "2015_00003": b"third"}
    for stem, payload in contents.items():
        (images_dir / f"{stem}.jpg").write_bytes(payload)

    order = ["2015_00002", "2015_00001", "2015_00003"]
    if drop is not None:
        order = [*order, drop]
    records = [
        ImageRecord(
            image_id=stem,
            gt_boxes=np.zeros((0, 4)),
            gt_classes=np.zeros(0, dtype=int),
            pred_boxes=np.zeros((0, 4)),
            pred_classes=np.zeros(0, dtype=int),
            pred_scores=np.zeros(0),
            brightness=0.2,
            image_area=100.0,
        )
        for stem in order
    ]
    cache = tmp_path / "cache" / "row"
    cache.mkdir(parents=True)
    stage3._save_records(cache / "chunk_0000.npz", records)

    run_dir = tmp_path / "outputs" / "runs" / "20260101-000000_stage3"
    run_dir.mkdir(parents=True)
    (run_dir / "per_image.json").write_text(
        json.dumps(
            {
                "note": "test",
                "rows": [
                    {
                        "detector": "yolo26s",
                        "preprocessing": "ae(seed=0)",
                        "family": "ae",
                        "seed": 0,
                        "images": len(order),
                        "cache": str(cache),
                        "kind": "restoration",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    config = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "stage1.yaml",
        [f"paths.data_root={tmp_path}", f"outputs.root={tmp_path / 'outputs'}", "device=cpu"],
    )
    monkeypatch.setattr(module, "read_config", lambda args: config)
    digests = {stem: hashlib.sha256(payload).hexdigest() for stem, payload in contents.items()}
    return module, run_dir, digests


def test_the_frame_list_names_every_frame_a_row_measured_with_its_own_hash(
    tmp_path: Path, monkeypatch
) -> None:
    """The count and one combined digest are not enough to check membership of a set."""
    import json

    module, run_dir, digests = _frame_list_run(tmp_path, monkeypatch)

    assert module.main(["--stage3-run", str(run_dir)]) == 0

    written = list((tmp_path / "outputs").rglob("frames.csv"))
    assert len(written) == 1
    frame = pd.read_csv(written[0])
    per_row = frame[frame["row"] == "yolo26s/ae(seed=0)/seed0"]
    # Sorted by frame, so two runs' lists diff directly, with the measurement order kept.
    assert list(per_row["frame"]) == ["2015_00001", "2015_00002", "2015_00003"]
    assert list(per_row["index"]) == [1, 0, 2]
    for row in per_row.to_dict("records"):
        assert row["sha256"] == digests[row["frame"]]
        assert row["bytes"] == len({"2015_00001": b"first frame", "2015_00002": b"second frame", "2015_00003": b"third"}[row["frame"]])

    summary = json.loads(next((tmp_path / "outputs").rglob("frames.json")).read_text(encoding="utf-8"))
    entry = summary["rows"][0]
    assert entry["frames_measured"] == 3
    assert entry["frames_in_split"] == 3
    assert entry["count_matches_record"] is True
    assert entry["subset_of_split"] is False
    # The list's own digest is over what it lists, so it is comparable run to run.
    assert entry["list_sha256"] == module.list_digest(
        [
            {"frame": row["frame"], "sha256": row["sha256"]}
            for row in per_row.to_dict("records")
        ]
    )
    # And the run's combined digest is kept beside it rather than replaced by it.
    assert len(summary["frames_sha256"]) == 64


def test_the_frame_list_refuses_a_measured_frame_the_split_does_not_hold(
    tmp_path: Path, monkeypatch
) -> None:
    """Dropping it would say the row was measured on fewer frames than it was."""
    module, run_dir, _ = _frame_list_run(tmp_path, monkeypatch, drop="2015_99999")

    assert module.main(["--stage3-run", str(run_dir)]) == 2
    assert list((tmp_path / "outputs").rglob("frames.csv")) == []
    log = " ".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in (tmp_path / "outputs").rglob("*.log")
    )
    assert "2015_99999" in log


def test_the_frame_list_digest_changes_with_a_frame_and_not_with_the_order() -> None:
    """A digest that moved when the measurement order did would compare nothing."""
    module = _frame_list_script()
    first = [
        {"frame": "a", "sha256": "1" * 64},
        {"frame": "b", "sha256": "2" * 64},
    ]
    reordered = list(reversed(first))
    changed = [{"frame": "a", "sha256": "1" * 64}, {"frame": "b", "sha256": "3" * 64}]

    assert module.list_digest(first) == module.list_digest(reordered)
    assert module.list_digest(first) != module.list_digest(changed)


def test_a_row_scores_the_frame_with_the_functions_the_paired_tests_use() -> None:
    """The table and the test cannot disagree: same matcher, same AP, same class set.

    ``stats.md``'s intervals are computed from ``per_image_scores``; if the table reimplemented
    any of it, a reader recomputing an interval from the CSV would get a different answer from
    the report and have no way to tell which was right.
    """
    from src.metrics import COCO_IOU_THRESHOLDS, match_predictions, score_dataset
    from src.stats import per_image_scores

    module = _per_image_script()
    record = ImageRecord(
        image_id="2015_00000",
        gt_boxes=np.array([[10.0, 10.0, 40.0, 40.0], [50.0, 12.0, 80.0, 44.0]]),
        gt_classes=np.array([EXDARK_TO_COCO_ID["people"], EXDARK_TO_COCO_ID["car"]]),
        pred_boxes=np.array([[11.0, 11.0, 39.0, 39.0], [0.0, 0.0, 5.0, 5.0]]),
        pred_classes=np.array([EXDARK_TO_COCO_ID["people"], EXDARK_TO_COCO_ID["car"]]),
        pred_scores=np.array([0.9, 0.4]),
        brightness=0.31,
        image_area=64.0 * 48.0,
    )
    scores = per_image_scores([record], classes=list(module.CLASSES))

    rows = module.rows_for_frame(
        record, {"detector": "yolo26s", "preprocessing": "ae(seed=0)", "seed": 0},
        {"map50": scores["map50"][:1], "map50_95": scores["map50_95"][:1]},
    )

    match = match_predictions([record], list(module.CLASSES), list(COCO_IOU_THRESHOLDS))
    scored = score_dataset(match)
    by_class = {row["class"]: row for row in rows}
    assert set(by_class) == {"people", "car"}, "only the classes this frame holds"
    for name, row in by_class.items():
        coco_id = EXDARK_TO_COCO_ID[name]
        assert row["ap50"] == float(scored[coco_id][0])
        assert row["ap50_95"] == float(scored[coco_id][1])
        assert row["ground_truth"] == 1
        assert row["matched"] + row["missed"] == row["ground_truth"]
        # The frame number is the report's own per-image number, not a second computation.
        assert row["frame_map50"] == float(scores["map50"][0])
        assert row["frame_map50_95"] == float(scores["map50_95"][0])
    assert by_class["people"]["matched"] == 1 and by_class["people"]["missed"] == 0
    assert by_class["car"]["matched"] == 0 and by_class["car"]["missed"] == 1


def test_the_table_refuses_a_run_whose_cache_is_missing(tmp_path: Path, monkeypatch) -> None:
    """A shorter table is the failure that matters: a reader would recompute a wrong interval.

    The whole point of the artifact is that someone else can recompute the interval from it.
    A run whose cache is gone would produce a table over fewer frames with nothing in it
    saying so, so the script stops instead and names the row.
    """
    import json

    module = _per_image_script()
    run_dir = tmp_path / "20260101-000000_stage3"
    run_dir.mkdir()
    (run_dir / "per_image.json").write_text(
        json.dumps(
            {
                "note": "test",
                "rows": [
                    {
                        "detector": "yolo26s",
                        "preprocessing": "ae(seed=0)",
                        "seed": 0,
                        "images": 2,
                        "cache": "data/smoke/outputs/runs/gone/stage3/yolo26s__last",
                        "kind": "restoration",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    config = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "stage1.yaml",
        [f"paths.data_root={tmp_path}", f"outputs.root={tmp_path / 'outputs'}", "device=cpu"],
    )
    monkeypatch.setattr(module, "read_config", lambda args: config)

    code = module.main(["--stage3-run", str(run_dir)])

    assert code == 2
    written = list((tmp_path / "outputs").rglob("per_image_scores.csv"))
    assert written == [], "a table was written for a run whose records are missing"


def test_the_baseline_fingerprint_carries_every_parameter_of_the_variant(
    stage3_config: Config,
) -> None:
    """Changing a CLAHE setting has to invalidate the cached baseline detections.

    The key named its variant parameters by hand, as ``clip_limit`` and ``tile_grid``, which
    are not fields of ``PreprocessSpec`` (``clahe_clip_limit`` and ``clahe_tile_size`` are), so
    both read 0.0. A run that changed the clip limit then reused the detections measured with
    the old one and printed them under the new variant's label.
    """
    from src.config import ModelSpec, PreprocessSpec

    spec = ModelSpec(name="yolo26s", weights="yolo26s.pt", role="primary")
    default = baseline_fingerprint(
        stage3_config, spec, PreprocessSpec(name="clahe"), 512, gt_sha256="g"
    )
    clipped = baseline_fingerprint(
        stage3_config, spec, PreprocessSpec(name="clahe", clahe_clip_limit=3.0), 512, gt_sha256="g"
    )
    tiled = baseline_fingerprint(
        stage3_config, spec, PreprocessSpec(name="clahe", clahe_tile_size=4), 512, gt_sha256="g"
    )
    assert default["preprocessing_parameters"] == {
        "gamma": 0.6,
        "clahe_clip_limit": 2.0,
        "clahe_tile_size": 8,
    }
    assert default != clipped
    assert default != tiled
