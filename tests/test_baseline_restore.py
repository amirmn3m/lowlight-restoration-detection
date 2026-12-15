"""The restore step selects baseline rows by identity, never by file shape."""

from __future__ import annotations

from pathlib import Path

from src.baseline_restore import (
    BASELINE_FOLDER,
    BASELINE_ROWS,
    discard_rows_not_covering,
    restore_baseline_rows,
)


def _chunk(directory: Path) -> None:
    directory.mkdir(parents=True)
    (directory / "chunk_0000.npz").write_bytes(b"x")


def test_a_stage3_cache_is_found_but_never_restored(tmp_path: Path) -> None:
    drive, cache, said = tmp_path / "drive", tmp_path / "cache", []
    for name in ("yolo26s__last", "yolo11s__last"):
        _chunk(drive / "lowlight-results" / "20261213-133452_stage2-ae" / "stage3" / name)
    assert restore_baseline_rows(drive, cache, said.append) == "absent"
    assert not cache.exists() or not any(cache.iterdir())
    assert sum("found but not a baseline row" in line for line in said) == 2


def test_the_six_real_rows_are_restored(tmp_path: Path) -> None:
    drive, cache = tmp_path / "drive", tmp_path / "cache"
    for name in BASELINE_ROWS:
        _chunk(drive / "lowlight-results" / "cache" / BASELINE_FOLDER / name)
    _chunk(drive / "lowlight-results" / "x" / "stage3" / "yolo26s__last")
    said: list[str] = []
    assert restore_baseline_rows(drive, cache, said.append) == "restored"
    assert sorted(p.name for p in cache.iterdir()) == sorted(BASELINE_ROWS)
    assert not (cache / "yolo26s__last").exists()


def test_a_partial_set_restores_nothing(tmp_path: Path) -> None:
    drive, cache = tmp_path / "drive", tmp_path / "cache"
    for name in BASELINE_ROWS[:4]:
        _chunk(drive / "cache" / BASELINE_FOLDER / name)
    assert restore_baseline_rows(drive, cache, lambda _line: None) == "absent"
    assert not cache.exists() or not any(cache.iterdir())


def test_a_correct_name_outside_the_baseline_folder_is_not_a_baseline_row(tmp_path: Path) -> None:
    drive, cache = tmp_path / "drive", tmp_path / "cache"
    for name in BASELINE_ROWS:
        _chunk(drive / "somewhere" / name)
    assert restore_baseline_rows(drive, cache, lambda _line: None) == "absent"


def _row_with_frames(directory: Path, frames: int, marker: str | None = None) -> None:
    """A row directory holding one real chunk of ``frames`` records, and its key."""
    import numpy as np

    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / f"chunk_{0:05d}_{frames:05d}.npz",
        image_id=np.array([f"image-{index}" for index in range(frames)]),
        n_gt=np.zeros(frames, dtype=np.int64),
        n_pred=np.zeros(frames, dtype=np.int64),
        gt_boxes=np.zeros((0, 4), dtype=np.float64),
        gt_classes=np.zeros(0, dtype=np.int64),
        pred_boxes=np.zeros((0, 4), dtype=np.float64),
        pred_classes=np.zeros(0, dtype=np.int64),
        pred_scores=np.zeros(0, dtype=np.float64),
    )
    if marker is not None:
        (directory / "fingerprint.json").write_text(marker, encoding="utf-8")


def test_the_restore_carries_the_key_the_cache_is_judged_by(tmp_path: Path) -> None:
    """The chunks are keyed on the ground-truth hash, and the restore used to drop the key.

    A restored row without its fingerprint.json is a row nothing can compare, so a resumed
    pass reuses records measured against other labels.
    """
    drive, cache = tmp_path / "drive", tmp_path / "cache"
    for name in BASELINE_ROWS:
        _row_with_frames(drive / "lowlight-results" / "cache" / BASELINE_FOLDER / name, 2, "{}")
    assert restore_baseline_rows(drive, cache, lambda _line: None) == "restored"
    assert all((cache / name / "fingerprint.json").is_file() for name in BASELINE_ROWS)


def test_a_row_from_another_membership_is_deleted_rather_than_reused(tmp_path: Path) -> None:
    """A row measured on the 2,563-frame split does not cover the 2,557 the split holds."""
    cache = tmp_path / "cache"
    _row_with_frames(cache / "yolo26s-none", 3, "old")
    _row_with_frames(cache / "yolo26s-gamma", 2, "new")
    said: list[str] = []
    discarded = discard_rows_not_covering(cache, 2, said.append)
    assert discarded == ["yolo26s-none"]
    assert not list((cache / "yolo26s-none").glob("chunk_*.npz"))
    assert not (cache / "yolo26s-none" / "fingerprint.json").exists()
    assert len(list((cache / "yolo26s-gamma").glob("chunk_*.npz"))) == 1
    assert (cache / "yolo26s-gamma" / "fingerprint.json").is_file()
    assert any("deleted, not reused" in line and "this split holds 2" in line for line in said)


def test_a_chunk_that_will_not_load_is_deleted_and_named(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    (cache / "yolo26s-clahe").mkdir(parents=True)
    (cache / "yolo26s-clahe" / "chunk_00000_00512.npz").write_bytes(b"not an npz")
    said: list[str] = []
    assert discard_rows_not_covering(cache, 512, said.append) == ["yolo26s-clahe"]
    assert any("unreadable" in line for line in said)


def test_an_empty_or_absent_cache_is_left_alone(tmp_path: Path) -> None:
    assert discard_rows_not_covering(tmp_path / "absent", 10, lambda _line: None) == []
    (tmp_path / "empty").mkdir()
    assert discard_rows_not_covering(tmp_path / "empty", 10, lambda _line: None) == []
