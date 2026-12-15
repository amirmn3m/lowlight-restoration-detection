"""Paths recorded in a run's files, and read back on another machine.

A Stage 3 grid is measured on a laptop and analysed somewhere else - the project's own
notebooks resume on Colab - and the two halves have to agree about where the per-image
chunks are. They used to be written as absolute strings, so a run that crossed from one
machine to the other lost every row to "no cached chunks" and cost a re-measure of the
whole grid. These tests pin the contract that replaced it: record inside the project
relative to the project root, record outside it as it is, and never quietly join a
path that was absolute on the machine that wrote it.

The last two tests are the ones that would have caught the original defect: the first
moves a project and looks for the chunks from the new root, and the second pins the
producer, because a helper nothing calls is not a fix.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import shutil
from pathlib import Path

import pytest
import yaml

from src.data.exdark_to_yolo import convert_exdark_to_yolo
from src.data.verify import verify_converted
from src.paths import is_inside, is_recorded_absolute, record_path, resolve_recorded_path
from src.stage3 import per_image_index

LOGGER = logging.getLogger("test_portable_paths")

#: An absolute path as written by the *other* platform. Reading it here must not turn it
#: into a path under this project, whichever platform "here" is.
FOREIGN_ABSOLUTE = (
    r"C:\Users\Amir\Documents\thesis\lowlight-restoration-detection\outputs\cache\stage3-baseline"
    if os.name != "nt"
    else "/content/lowlight-restoration-detection/outputs/cache/stage3-baseline"
)


def test_a_path_inside_the_project_is_recorded_relative_to_it(tmp_path: Path) -> None:
    """The record has to survive the project being cloned somewhere else."""
    root = tmp_path / "laptop" / "lowlight-restoration-detection"
    cache = root / "outputs" / "cache" / "stage3-baseline" / "yolo11s-none"
    cache.mkdir(parents=True)

    assert record_path(cache, root) == "outputs/cache/stage3-baseline/yolo11s-none"


def test_a_path_outside_the_project_is_recorded_absolute(tmp_path: Path) -> None:
    """Published weights live in ~/.cache, which is not under the project at all."""
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "elsewhere" / "weights"

    assert record_path(outside, root) == str(outside)


def test_a_relative_record_resolves_under_whichever_root_reads_it(tmp_path: Path) -> None:
    recorded = "outputs/cache/stage3-baseline/yolo11s-none"
    laptop = tmp_path / "laptop"
    colab = tmp_path / "colab"

    resolved = resolve_recorded_path(recorded, colab)

    assert resolved == colab / "outputs" / "cache" / "stage3-baseline" / "yolo11s-none"
    assert resolved != laptop / recorded


def test_an_absolute_record_from_this_platform_is_still_honoured(tmp_path: Path) -> None:
    """A run written before this change holds absolute paths, and must still load."""
    legacy = str(tmp_path / "outputs" / "cache" / "stage3-baseline" / "yolo11s-none")

    assert resolve_recorded_path(legacy, tmp_path).is_absolute()
    assert resolve_recorded_path(legacy, tmp_path) == Path(legacy)


def test_an_absolute_record_from_another_platform_is_not_joined_under_the_project() -> None:
    """A drive-letter path on Linux, and /content on Windows, are not relative names.

    Joining them would name a directory that cannot exist and report the chunks as
    simply missing, which is the message that cost a re-measure. The result is returned
    as recorded, and not being absolute here is how the caller tells the two apart.
    """
    assert is_recorded_absolute(FOREIGN_ABSOLUTE)
    resolved = resolve_recorded_path(FOREIGN_ABSOLUTE, Path("/some/project"))
    assert not resolved.is_absolute()


def test_the_cross_machine_case_reads_back_from_the_new_root(tmp_path: Path) -> None:
    """The defect this change is for: measure on the laptop, analyse on Colab.

    The index is written by the same function a Stage 3 run calls, the tree is copied
    to the second root the way a Drive copy moves it, and the chunks have to be found
    there. Before the change the record was an absolute path from the first machine.
    """
    laptop = tmp_path / "laptop" / "lowlight-restoration-detection"
    cache = laptop / "outputs" / "cache" / "stage3-baseline" / "yolo11s-none"
    cache.mkdir(parents=True)
    (cache / "chunk_00000_00512.npz").write_bytes(b"")
    (cache / "quality.json").write_text(json.dumps({"rows": {}}), encoding="utf-8")

    index = per_image_index(
        [
            {
                "detector": "yolo11s",
                "preprocessing": "none",
                "family": None,
                "seed": None,
                "images": 512,
                "cache": record_path(cache, laptop),
                "kind": "baseline",
            }
        ]
    )
    written = laptop / "outputs" / "runs" / "20261215-051025_stage3" / "per_image.json"
    written.parent.mkdir(parents=True)
    written.write_text(json.dumps(index), encoding="utf-8")

    colab = tmp_path / "colab" / "lowlight-restoration-detection"
    shutil.copytree(laptop, colab)

    entry = json.loads((colab / "outputs" / "runs" / "20261215-051025_stage3" / "per_image.json").read_text())["rows"][0]
    resolved = resolve_recorded_path(entry["cache"], colab)

    assert resolved.is_absolute()
    assert sorted(path.name for path in resolved.glob("chunk_*.npz")) == ["chunk_00000_00512.npz"]
    assert (resolved / "quality.json").is_file()


def test_the_per_image_writer_records_a_portable_path() -> None:
    """A helper the producer does not call is not a fix.

    ``per_image.json`` is written by ``scripts/run_stage3.py``, which cannot be run in a
    test without a GPU and a trained model, so the call itself is pinned here. It is the
    line whose old form - ``str(cache)`` - is what made a moved project unreadable.
    """
    source = (Path(__file__).resolve().parents[1] / "scripts" / "run_stage3.py").read_text(
        encoding="utf-8"
    )
    assert "record_path(cache, cfg.project_root)" in source
    assert '"cache": str(' not in source


def test_the_stage2_metrics_of_a_moved_run_are_read_from_the_new_root(tmp_path: Path) -> None:
    """The other half of the same defect: the image metrics behind the transfer coefficient.

    A row names its restoration run; ``stage2_metrics`` used to open that name as an
    absolute path, so on the second machine the PSNR and LPIPS came back NaN and the
    coefficient quietly lost its points.
    """
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_metrics", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    root = tmp_path / "colab" / "lowlight-restoration-detection"
    run = root / "outputs" / "runs" / "20261215-051025_stage2-ae"
    run.mkdir(parents=True)
    (run / "results.json").write_text(
        json.dumps(
            {
                "metrics": {
                    "primary": {"psnr": 21.5, "lpips": 0.31},
                    "input_baseline": {"psnr": 14.2, "lpips": 0.52},
                }
            }
        ),
        encoding="utf-8",
    )

    row = {"restoration_run": record_path(run, root), "checkpoint": "last"}
    metrics = module.stage2_metrics(row, "last", root)

    assert metrics["psnr"] == pytest.approx(21.5)
    assert metrics["input_lpips"] == pytest.approx(0.52)


def test_a_path_from_another_machine_yields_no_stage2_metrics(tmp_path: Path) -> None:
    """A run that is not on this machine is not a run with zero metrics."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_foreign", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    metrics = module.stage2_metrics({"restoration_run": FOREIGN_ABSOLUTE}, "last", tmp_path)

    assert all(math.isnan(value) for value in metrics.values())


def test_inside_the_project_is_decided_by_resolved_paths(tmp_path: Path) -> None:
    """A prefix compare answered False for a path that is inside, and True for a sibling."""
    root = tmp_path / "project"
    inner = root / "outputs" / "cache"
    inner.mkdir(parents=True)
    sibling = tmp_path / "project-cache"
    sibling.mkdir()

    assert is_inside(inner, root)
    assert is_inside(inner / ".." / "cache", root)
    assert is_inside(root, root)
    assert not is_inside(sibling, root)
    assert not is_inside(tmp_path, root)


def test_verify_catches_a_data_yaml_that_addresses_another_machine(
    config, tmp_path: Path
) -> None:
    """A converted dataset restored from another machine fails at verify, not inside Ultralytics.

    It lives here rather than in test_verify.py because what it pins is the cross-machine
    path, not the verification of labels: the same dataset passes every other check in
    that module and then hands Ultralytics an address it cannot open.
    """
    convert_exdark_to_yolo(config, LOGGER)
    data_yaml = config.paths.exdark_yolo / "data.yaml"
    document = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    document["path"] = FOREIGN_ABSOLUTE
    data_yaml.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    checks = {check.name: check for check in verify_converted(config, LOGGER)}

    assert checks["yolo.data_yaml_path"].ok is False
    assert "another machine" in checks["yolo.data_yaml_path"].detail


def test_verify_accepts_the_data_yaml_it_wrote_itself(config) -> None:
    """The check has to pass on the tree convert_labels just wrote, or it is noise."""
    convert_exdark_to_yolo(config, LOGGER)
    checks = {check.name: check for check in verify_converted(config, LOGGER)}

    assert checks["yolo.data_yaml_path"].ok is True


# ---------------------------------------------------------------------------------------------
# the readers of the index, which used to open the record as a plain path
# ---------------------------------------------------------------------------------------------
def _cached_row(directory: Path, frames: int = 2) -> None:
    """One real chunk of ``frames`` records, as Stage 3 writes it."""
    import numpy as np

    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / f"chunk_{0:05d}_{frames:05d}.npz",
        image_id=np.array([f"image-{index}" for index in range(frames)]),
        brightness=np.full(frames, 0.1, dtype=np.float64),
        image_area=np.full(frames, 640.0 * 480.0, dtype=np.float64),
        n_gt=np.ones(frames, dtype=np.int64),
        n_pred=np.ones(frames, dtype=np.int64),
        gt_boxes=np.tile(np.array([[10.0, 10.0, 50.0, 50.0]]), (frames, 1)),
        gt_classes=np.zeros(frames, dtype=np.int64),
        pred_boxes=np.tile(np.array([[10.5, 10.5, 50.5, 50.5]]), (frames, 1)),
        pred_classes=np.zeros(frames, dtype=np.int64),
        pred_scores=np.full(frames, 0.9, dtype=np.float64),
    )


def _index(run_dir: Path, rows: list[dict]) -> Path:
    """Write a ``per_image.json`` the way a Stage 3 run does."""
    run_dir.mkdir(parents=True, exist_ok=True)
    written = run_dir / "per_image.json"
    written.write_text(json.dumps(per_image_index(rows)), encoding="utf-8")
    return written


def test_a_recorded_cache_resolves_against_the_project_root_not_the_cwd(tmp_path: Path) -> None:
    """The rule every reader of the index uses: resolve, then refuse the cross-machine case."""
    from src.stage3 import recorded_cache

    root = tmp_path / "project"
    entry = {"cache": "outputs/cache/stage3-baseline/yolo26s-none"}
    elsewhere = tmp_path / "somewhere-else"
    elsewhere.mkdir()
    os.chdir(elsewhere)
    try:
        assert recorded_cache(entry, root) == root / entry["cache"]
    finally:
        os.chdir(Path(__file__).resolve().parents[1])


def test_a_recorded_cache_from_another_machine_is_refused_by_name(tmp_path: Path) -> None:
    """A row measured elsewhere is not a row with no chunks; the message has to say which."""
    from src.stage3 import recorded_cache

    with pytest.raises(FileNotFoundError) as excinfo:
        recorded_cache({"cache": FOREIGN_ABSOLUTE}, tmp_path)

    assert "another machine" in str(excinfo.value)
    assert FOREIGN_ABSOLUTE in str(excinfo.value)


def test_the_mde_differences_are_read_from_the_project_root(tmp_path: Path) -> None:
    """Run from another directory, the MDE script found no chunks in any row.

    It opened the index's record as a plain path while ``run_stats.py`` resolved the same
    record against the project root, so the same run produced a report there and an empty
    table with a note here.
    """
    script = Path(__file__).resolve().parents[1] / "scripts" / "make_mde.py"
    spec = importlib.util.spec_from_file_location("_make_mde_cwd", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    root = tmp_path / "project"
    baseline_cache = root / "outputs" / "cache" / "stage3-baseline" / "yolo26s-none"
    arm_cache = root / "outputs" / "cache" / "stage3" / "yolo26s-ae"
    _cached_row(baseline_cache)
    _cached_row(arm_cache)
    run_dir = root / "outputs" / "runs" / "20261215-051025_stage3"
    _index(
        run_dir,
        [
            {
                "detector": "yolo26s",
                "preprocessing": "none",
                "family": None,
                "seed": None,
                "images": 2,
                "cache": record_path(baseline_cache, root),
                "kind": "baseline",
            },
            {
                "detector": "yolo26s",
                "preprocessing": "ae(seed=0)",
                "family": "ae",
                "seed": 0,
                "images": 2,
                "cache": record_path(arm_cache, root),
                "kind": "restoration",
            },
        ],
    )

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    os.chdir(elsewhere)
    try:
        arms, notes = module.arm_differences(
            run_dir,
            detector="yolo26s",
            baseline="none",
            metrics=("map50",),
            root=root,
        )
    finally:
        os.chdir(Path(__file__).resolve().parents[1])

    assert notes == []
    assert [arm["arm"] for arm in arms] == ["ae(seed=0)"]
    assert arms[0]["pairs"] == 2
