"""Record what produced a run: the git commit and the exact package set.

A results table that cannot be tied back to a commit and a package list is not
reproducible, and a thesis needs that tie. Both are written next to the results
rather than into a shared file, so every run keeps its own copy.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from src.logging_utils import write_json, write_text

__all__ = ["config_digests", "git_info", "pip_freeze_lines", "record_provenance", "sha256_file"]

_TIMEOUT_SECONDS = 30


def _run(command: list[str], cwd: Path) -> str | None:
    """Run a short command and return its stdout, or None when it is unavailable."""
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def git_info(project_root: Path) -> dict[str, Any]:
    """Describe the checkout this run came from.

    Args:
        project_root: Repository root.

    Returns:
        ``{"available": bool, "commit": ..., "branch": ..., "dirty": bool, ...}``.
        ``available`` is False when the project is not a git checkout, which is
        the normal state for a downloaded zip, and the run is still valid.
    """
    commit = _run(["git", "rev-parse", "HEAD"], project_root)
    if not commit:
        return {
            "available": False,
            "reason": "not a git checkout, or git is not installed",
        }
    status = _run(["git", "status", "--porcelain"], project_root)
    return {
        "available": True,
        "commit": commit,
        "short_commit": commit[:12],
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], project_root) or "",
        "describe": _run(["git", "describe", "--tags", "--always"], project_root) or "",
        "dirty": bool(status),
        "uncommitted_files": len(status.splitlines()) if status else 0,
    }


def pip_freeze_lines() -> list[str]:
    """The installed distributions, as ``pip freeze`` would print them.

    ``pip freeze`` is tried first because that is the list a reader expects. When
    pip is not importable (a stripped environment), the same information is read
    from the installed package metadata instead, so the file is never empty.
    """
    frozen = _run([sys.executable, "-m", "pip", "freeze"], Path.cwd())
    if frozen:
        return [line for line in frozen.splitlines() if line.strip()]
    lines: list[str] = []
    for distribution in sorted(metadata.distributions(), key=lambda item: item.metadata["Name"] or ""):
        name = distribution.metadata["Name"]
        if name:
            lines.append(f"{name}=={distribution.version}")
    return lines


def record_provenance(project_root: Path, run_dir: Path, logger: logging.Logger) -> dict[str, Any]:
    """Write ``pip-freeze.txt`` and ``git.json`` into the run directory.

    Args:
        project_root: Repository root.
        run_dir: This run's directory.
        logger: Logger for the one-line summary.

    Returns:
        A dictionary to merge into the run metadata.
    """
    git = git_info(project_root)
    freeze = pip_freeze_lines()
    write_json(run_dir / "git.json", git)
    write_text(run_dir / "pip-freeze.txt", "\n".join(freeze) + "\n")
    if git["available"]:
        logger.info(
            "provenance: commit %s%s, %d packages",
            git["short_commit"],
            " (dirty)" if git["dirty"] else "",
            len(freeze),
        )
    else:
        logger.info("provenance: %s; %d packages", git["reason"], len(freeze))
    return {"git": git, "packages": len(freeze), "pip_freeze": "pip-freeze.txt", "git_json": "git.json"}


def sha256_file(path: Path) -> str:
    """The sha256 of a file's bytes, read in blocks so a large file is not held in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def config_digests(run_dir: Path) -> dict[str, Any]:
    """The hashes of the two configuration files a run keeps beside its results.

    ``config.yaml`` is the merged, resolved configuration the run actually used, so its hash is
    the identity of the recipe that produced the numbers: two runs that differ in one override
    hash differently, and a reviewer re-derives the same value with ``sha256sum config.yaml``
    from the run directory alone. ``config.source.yaml`` is the untouched stage file, hashed
    separately because it is what a later edit would change.

    Args:
        run_dir: The run directory, as ``start_run`` created it.

    Returns:
        ``{"resolved_file", "resolved_sha256", "source_file", "source_sha256"}``. A hash is
        ``None`` when that file is not in the run directory, which says "not recorded" rather
        than an empty digest that reads like a value.
    """
    run_dir = Path(run_dir)
    resolved = run_dir / "config.yaml"
    source = run_dir / "config.source.yaml"
    return {
        "resolved_file": resolved.name,
        "resolved_sha256": sha256_file(resolved) if resolved.is_file() else None,
        "source_file": source.name,
        "source_sha256": sha256_file(source) if source.is_file() else None,
    }
