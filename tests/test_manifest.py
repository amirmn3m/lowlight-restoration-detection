"""The manifest is what makes a run name the exact files it used."""

from __future__ import annotations

from pathlib import Path

from src.manifest import build_manifest, verify_manifest


def write_files(root: Path) -> None:
    (root / "images").mkdir(parents=True)
    (root / "images" / "a.jpg").write_bytes(b"first")
    (root / "images" / "b.jpg").write_bytes(b"second")


def test_manifest_records_every_file_and_verifies(tmp_path: Path) -> None:
    root = tmp_path / "data"
    write_files(root)
    manifest = build_manifest(root, label="toy")
    assert manifest["file_count"] == 2
    assert manifest["total_bytes"] == len(b"first") + len(b"second")
    assert set(manifest["files"]) == {"images/a.jpg", "images/b.jpg"}
    assert len(manifest["files"]["images/a.jpg"]["sha256"]) == 64

    report = verify_manifest(root, manifest)
    assert report["ok"] is True
    assert report["checked"] == 2


def test_a_changed_file_is_reported(tmp_path: Path) -> None:
    root = tmp_path / "data"
    write_files(root)
    manifest = build_manifest(root)
    (root / "images" / "a.jpg").write_bytes(b"changed")
    report = verify_manifest(root, manifest)
    assert report["ok"] is False
    assert report["changed"] == ["images/a.jpg"]


def test_a_missing_and_an_extra_file_are_reported(tmp_path: Path) -> None:
    root = tmp_path / "data"
    write_files(root)
    manifest = build_manifest(root)
    (root / "images" / "b.jpg").unlink()
    (root / "images" / "c.jpg").write_bytes(b"third")
    report = verify_manifest(root, manifest)
    assert report["missing"] == ["images/b.jpg"]
    assert report["extra"] == ["images/c.jpg"]
    assert report["ok"] is False


def test_suffix_filter_keeps_the_manifest_small(tmp_path: Path) -> None:
    root = tmp_path / "data"
    write_files(root)
    (root / "notes.txt").write_text("ignored")
    manifest = build_manifest(root, suffixes={".jpg"})
    assert manifest["file_count"] == 2
