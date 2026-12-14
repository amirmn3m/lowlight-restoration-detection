"""A SHA-256 manifest of the dataset, so a run can name the exact files it used.

Downloading is not the same as having the right data. The manifest records the
hash of every image once; a later run compares against it and stops if a file
changed, went missing or appeared. That turns "I used ExDark" into "I used these
7,363 files with these hashes".
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from src.logging_utils import write_json

__all__ = ["build_manifest", "load_manifest", "sha256_file", "verify_manifest"]

_CHUNK = 1 << 20
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def sha256_file(path: Path, chunk: int = _CHUNK) -> str:
    """Hash one file in chunks, so a 2 GB dataset never lands in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _iter_files(root: Path, suffixes: Iterable[str] | None) -> Iterable[Path]:
    """Every regular file under ``root``, optionally filtered by suffix."""
    wanted = set(suffixes) if suffixes else None
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if wanted is not None and path.suffix.lower() not in wanted:
            continue
        yield path


def build_manifest(
    root: Path,
    *,
    suffixes: Iterable[str] | None = None,
    label: str = "",
    limit: int | None = None,
) -> dict[str, Any]:
    """Hash every file under ``root`` and return the manifest.

    Args:
        root: Directory to walk.
        suffixes: Only include these file suffixes, e.g. ``{".jpg"}``. ``None``
            includes every file.
        label: Short name recorded in the manifest, e.g. ``exdark``.
        limit: Optional cap on the number of files, for a quick check.

    Returns:
        ``{"root", "label", "generated_at", "file_count", "total_bytes", "files": {...}}``.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"manifest root does not exist: {root}")
    files: dict[str, dict[str, Any]] = {}
    total = 0
    for path in _iter_files(root, suffixes):
        if limit is not None and len(files) >= limit:
            break
        size = path.stat().st_size
        files[path.relative_to(root).as_posix()] = {"sha256": sha256_file(path), "bytes": size}
        total += size
    return {
        "root": str(root),
        "label": label,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "file_count": len(files),
        "total_bytes": total,
        "files": files,
    }


def load_manifest(path: Path) -> dict[str, Any]:
    """Read a manifest written by :func:`write_manifest`."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(path: Path, manifest: dict[str, Any]) -> Path:
    """Write a manifest as JSON next to the data it describes."""
    write_json(path, manifest)
    return path


def verify_manifest(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Compare the files on disk with the manifest.

    Args:
        root: Directory the manifest was built from.
        manifest: The loaded manifest.

    Returns:
        ``{"checked", "missing", "changed", "extra", "ok"}`` where the first
        three are lists of relative paths.
    """
    expected: dict[str, dict[str, Any]] = manifest.get("files", {})
    missing: list[str] = []
    changed: list[str] = []
    seen: set[str] = set()
    for relative, entry in expected.items():
        path = root / relative
        seen.add(relative)
        if not path.is_file():
            missing.append(relative)
            continue
        if sha256_file(path) != entry["sha256"]:
            changed.append(relative)
    suffixes = {Path(name).suffix.lower() for name in expected} or _IMAGE_SUFFIXES
    extra = [
        path.relative_to(root).as_posix()
        for path in _iter_files(root, suffixes)
        if path.relative_to(root).as_posix() not in seen
    ]
    return {
        "checked": len(expected),
        "missing": sorted(missing),
        "changed": sorted(changed),
        "extra": sorted(extra),
        "ok": not (missing or changed or extra),
    }
