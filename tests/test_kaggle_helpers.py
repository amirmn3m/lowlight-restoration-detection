"""The Kaggle notebook's helpers: the paths Kaggle gives it, and what they do.

Everything here is synthetic. The point is that the notebook's logic is tested
like the rest of the project instead of only being read.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tarfile
from pathlib import Path
from types import ModuleType

import pytest

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def load_kaggle_helpers() -> ModuleType:
    """Import ``notebooks/kaggle_helpers.py`` by path, whatever the working directory."""
    spec = importlib.util.spec_from_file_location("kaggle_helpers", NOTEBOOKS / "kaggle_helpers.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["kaggle_helpers"] = module
    spec.loader.exec_module(module)
    return module


kaggle_helpers = load_kaggle_helpers()


def test_the_notebook_works_in_the_kaggle_directories() -> None:
    assert kaggle_helpers.WORKING == Path("/kaggle/working")
    assert kaggle_helpers.INPUT == Path("/kaggle/input")
    assert kaggle_helpers.PROJECT == Path("/kaggle/working/lowlight-restoration-detection")


def test_project_ready_names_the_cell_that_has_not_run() -> None:
    with pytest.raises(RuntimeError, match="does not contain the project"):
        kaggle_helpers.project_ready()


def test_no_attached_dataset_means_no_data(tmp_path: Path) -> None:
    (tmp_path / "some-other-dataset").mkdir()
    assert kaggle_helpers.find_attached_data(tmp_path) is None
    assert kaggle_helpers.find_attached_data(tmp_path / "missing") is None


def test_a_prepared_data_directory_is_found(tmp_path: Path) -> None:
    data = tmp_path / "lowlight-data" / "lowlight-restoration-detection" / "data"
    (data / "raw" / "exdark").mkdir(parents=True)
    assert kaggle_helpers.find_attached_data(tmp_path) == data


def test_a_converted_tree_also_counts_as_data(tmp_path: Path) -> None:
    data = tmp_path / "cache" / "data"
    (data / "processed" / "exdark_yolo").mkdir(parents=True)
    assert kaggle_helpers.find_attached_data(tmp_path) == data


def test_a_data_tar_is_found(tmp_path: Path) -> None:
    tar = tmp_path / "lowlight-data" / "lowlight-data.tar"
    tar.parent.mkdir(parents=True)
    tar.write_bytes(b"")
    assert kaggle_helpers.find_attached_data(tmp_path) == tar


def test_a_plain_data_tar_is_found(tmp_path: Path) -> None:
    tar = tmp_path / "cache" / "data.tar"
    tar.parent.mkdir(parents=True)
    tar.write_bytes(b"")
    assert kaggle_helpers.find_attached_data(tmp_path) == tar


def test_a_tar_of_something_else_is_not_data(tmp_path: Path) -> None:
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "metadata.tar").write_bytes(b"")
    assert kaggle_helpers.find_attached_data(tmp_path) is None


def test_restore_data_copies_and_replaces(tmp_path: Path) -> None:
    source = tmp_path / "input" / "data"
    (source / "raw" / "exdark").mkdir(parents=True)
    (source / "raw" / "exdark" / "imageclasslist.txt").write_text("rows", encoding="utf-8")
    dest = tmp_path / "project" / "data"
    (dest / "stale").mkdir(parents=True)

    message = kaggle_helpers.restore_data(source, dest)

    assert (dest / "raw" / "exdark" / "imageclasslist.txt").read_text(encoding="utf-8") == "rows"
    assert not (dest / "stale").exists()
    assert "copied" in message


def test_restore_data_extracts_a_tar(tmp_path: Path) -> None:
    packed = tmp_path / "cache" / "data"
    (packed / "raw").mkdir(parents=True)
    (packed / "raw" / "marker.txt").write_text("x", encoding="utf-8")
    tar = tmp_path / "lowlight-data.tar"
    with tarfile.open(tar, "w") as archive:
        archive.add(packed, arcname="data")
    dest = tmp_path / "project" / "data"

    kaggle_helpers.restore_data(tar, dest)

    assert (dest / "raw" / "marker.txt").is_file()


def test_restore_data_reports_a_missing_source(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        kaggle_helpers.restore_data(tmp_path / "nothing", tmp_path / "data")


def write_run(root: Path, metadata: dict, results: dict | None = None) -> Path:
    """A run directory with the metadata, and optionally the results, it wrote."""
    run = root / "20261211-120000_baseline"
    run.mkdir()
    (run / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    if results is not None:
        (run / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return run


def test_run_device_reads_the_requested_device_when_there_are_no_results(tmp_path: Path) -> None:
    run = write_run(
        tmp_path,
        {
            "device": "cuda",
            "environment": {
                "gpu": {"count": 2, "devices": [{"name": "Tesla T4", "total_memory_gb": 15.6}]},
                "packages": {"torch": "2.9.0+cu126"},
            },
        },
    )

    report = kaggle_helpers.run_device(run)

    assert report == {
        "run": "20261211-120000_baseline",
        "device": "cuda",
        "requested": "cuda",
        "resolved": False,
        "gpu_name": "Tesla T4",
        "vram_gb": 15.6,
        "gpu_count": 2,
        "torch": "2.9.0+cu126",
    }


def test_run_device_prefers_the_device_the_run_actually_resolved(tmp_path: Path) -> None:
    "The gate bug this guards: metadata says cuda even when --device cpu was passed."
    run = write_run(
        tmp_path,
        {"device": "cuda", "environment": {"gpu": {"count": 2, "devices": [{"name": "Tesla T4"}]}}},
        {"settings": {"device": "cpu"}},
    )

    report = kaggle_helpers.run_device(run)

    assert report["device"] == "cpu"
    assert report["requested"] == "cuda"
    assert report["resolved"] is True


def test_run_device_reports_the_gpu_when_the_run_used_it(tmp_path: Path) -> None:
    run = write_run(
        tmp_path,
        {"device": "cuda", "environment": {"gpu": {"count": 2, "devices": [{"name": "Tesla T4"}]}}},
        {"settings": {"device": "cuda:0"}},
    )

    assert kaggle_helpers.run_device(run)["device"] == "cuda:0"


def test_run_device_without_metadata_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        kaggle_helpers.run_device(tmp_path)


def test_run_device_tolerates_a_cpu_run(tmp_path: Path) -> None:
    run = tmp_path / "20261211-120000_baseline"
    run.mkdir()
    (run / "metadata.json").write_text(json.dumps({"device": "cpu", "environment": {}}), encoding="utf-8")

    report = kaggle_helpers.run_device(run)

    assert report["device"] == "cpu"
    assert report["gpu_name"] is None


def _finished_run(root: Path, name: str) -> Path:
    """A run directory that wrote results.json, so it actually finished."""
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "results.json").write_text('{"stage": "baseline"}', encoding="utf-8")
    return run_dir


def test_latest_run_picks_the_newest_finished_run_of_that_stage(tmp_path: Path) -> None:
    runs = tmp_path / "outputs" / "runs"
    for name in ("20261211-100000_baseline", "20261211-120000_baseline", "20261211-130000_verify"):
        _finished_run(runs, name)
    assert kaggle_helpers.latest_run("baseline", project=tmp_path).name == "20261211-120000_baseline"


def test_latest_run_skips_a_newer_interrupted_run(tmp_path: Path, capsys) -> None:
    """A newer directory with no results.json is not this step's output."""
    runs = tmp_path / "outputs" / "runs"
    _finished_run(runs, "20261211-120000_baseline")
    partial = runs / "20261211-140000_baseline"
    partial.mkdir(parents=True)
    (partial / "run.log").write_text("interrupted\n", encoding="utf-8")
    assert kaggle_helpers.latest_run("baseline", project=tmp_path).name == "20261211-120000_baseline"
    assert "20261211-140000_baseline" not in capsys.readouterr().out  # reported only when it is the only option


def test_latest_run_refuses_a_stage_where_every_run_was_interrupted(tmp_path: Path, capsys) -> None:
    runs = tmp_path / "outputs" / "runs"
    partial = runs / "20261211-140000_baseline"
    partial.mkdir(parents=True)
    (partial / "run.log").write_text("interrupted\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="interrupted"):
        kaggle_helpers.latest_run("baseline", project=tmp_path)
    assert "20261211-140000_baseline" in capsys.readouterr().out


def test_latest_run_without_that_stage_raises(tmp_path: Path) -> None:
    (tmp_path / "outputs" / "runs").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        kaggle_helpers.latest_run("baseline", project=tmp_path)


def test_require_gpu_stops_on_a_cpu_only_report() -> None:
    report = {"torch": "2.9.0", "cuda": None, "cuda_available": False, "devices": []}
    with pytest.raises(RuntimeError, match="Accelerator"):
        kaggle_helpers.require_gpu(report)


def test_require_gpu_returns_a_report_that_has_a_device() -> None:
    report = {
        "torch": "2.9.0",
        "cuda": "12.6",
        "cuda_available": True,
        "devices": [{"index": 0, "name": "Tesla P100", "total_memory_gb": 15.9}],
    }
    assert kaggle_helpers.require_gpu(report)["devices"][0]["name"] == "Tesla P100"


def test_the_pinned_opencv_is_the_one_in_the_requirements() -> None:
    requirements = (NOTEBOOKS.parent / "requirements-colab.txt").read_text(encoding="utf-8")
    # contrib, because BRISQUE (cv2.quality) only exists in the contrib distributions, and
    # headless because neither Colab nor Kaggle shows a window.
    assert (
        f"opencv-contrib-python-headless=={kaggle_helpers.OPENCV_HEADLESS_VERSION}" in requirements
    )
    assert "\nopencv-python==" not in requirements, "the GUI distribution would fight the headless one"
    assert "\nopencv-python-headless==" not in requirements, (
        "the plain headless wheel has no cv2.quality, so it would remove the quality axis"
    )
