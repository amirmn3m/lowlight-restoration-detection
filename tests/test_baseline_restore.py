"""The restore step selects baseline rows by identity, never by file shape."""

from __future__ import annotations

from pathlib import Path

from src.baseline_restore import BASELINE_FOLDER, BASELINE_ROWS, restore_baseline_rows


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
