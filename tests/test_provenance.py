"""A run has to name the code and the configuration that produced it.

The twelve Stage 1 runs of 12 December 2026 could not be tied to any commit: every one of them
wrote ``git.json`` with ``{"available": false, "reason": "not a git checkout"}``, because the tree
had been unpacked from a delivery zip in ``/content`` instead of cloned. A reviewer holding those
numbers can therefore only assume which code made them, and the next full recompute is the one the
paper will rely on.

So three facts belong in every run's own metadata: the commit, whether the working tree was dirty
when the run started, and the hash of the resolved configuration the run used. These tests hold
those three, and hold the fourth case - no git at all - to an explicit record rather than a field
that is simply absent.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src.config import load_config
from src.provenance import config_digests, git_info

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "stage1.yaml"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(repo: Path, *arguments: str) -> str:
    """Run one git command in a test repository and return its stdout."""
    completed = subprocess.run(
        ["git", *arguments],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
        env={
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "HOME": str(repo),
        },
    )
    return completed.stdout.strip()


def _repository(path: Path) -> Path:
    """A committed git repository with one tracked file."""
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "--quiet", "-b", "main")
    (path / "tracked.txt").write_text("first\n", encoding="utf-8")
    _git(path, "add", "tracked.txt")
    _git(path, "commit", "--quiet", "-m", "first")
    return path


def test_a_clean_checkout_records_the_exact_commit(tmp_path: Path) -> None:
    """The commit is the one git reports, not a short form, a tag or a guess."""
    repo = _repository(tmp_path / "repo")

    info = git_info(repo)

    assert info["available"] is True
    assert info["commit"] == _git(repo, "rev-parse", "HEAD")
    assert info["dirty"] is False
    assert info["uncommitted_files"] == 0


def test_a_dirty_tree_records_that_it_was_dirty(tmp_path: Path) -> None:
    """An uncommitted edit is the state that makes a number unreproducible, so it is recorded."""
    repo = _repository(tmp_path / "repo")
    (repo / "tracked.txt").write_text("edited after the commit\n", encoding="utf-8")
    (repo / "untracked.txt").write_text("never added\n", encoding="utf-8")

    info = git_info(repo)

    assert info["available"] is True
    assert info["dirty"] is True
    assert info["uncommitted_files"] == 2
    assert info["commit"] == _git(repo, "rev-parse", "HEAD")


def test_no_git_is_recorded_rather_than_left_absent(tmp_path: Path) -> None:
    """A downloaded zip is a normal state, and it says so in words a reader can act on."""
    plain = tmp_path / "unpacked"
    plain.mkdir()

    info = git_info(plain)

    assert info["available"] is False
    assert info["reason"], "an unavailable checkout has to say why it is unavailable"


def test_a_run_records_the_commit_the_dirty_flag_and_the_config_hash(tmp_path: Path) -> None:
    """The three facts in the run's own metadata.json, which travels with the numbers."""
    from src.cli import finish_run, start_run

    repo = _repository(tmp_path / "repo")
    cfg = load_config(
        CONFIG_PATH,
        [f"paths.data_root={tmp_path / 'data'}", f"outputs.root={tmp_path / 'outputs'}", "device=cpu"],
        project_root=repo,
    )

    context = start_run(cfg, "provenance_test")
    finish_run(context, {"ok": True})
    metadata = json.loads((context.run_dir / "metadata.json").read_text(encoding="utf-8"))
    provenance = metadata["provenance"]

    assert provenance["git"]["commit"] == _git(repo, "rev-parse", "HEAD")
    assert provenance["git"]["dirty"] is False
    # The resolved configuration the run actually used, by the bytes it left in the run
    # directory: a reviewer recomputes this with sha256sum and gets the same value.
    resolved = hashlib.sha256((context.run_dir / "config.yaml").read_bytes()).hexdigest()
    assert provenance["config"]["resolved_sha256"] == resolved
    assert metadata["config_hash"] == resolved
    assert provenance["config"]["source_sha256"] == hashlib.sha256(
        (context.run_dir / "config.source.yaml").read_bytes()
    ).hexdigest()


def test_a_run_from_a_dirty_tree_says_so_in_its_metadata(tmp_path: Path) -> None:
    """The run that matters is the one started from a tree with an edit in it."""
    from src.cli import finish_run, start_run

    repo = _repository(tmp_path / "repo")
    (repo / "tracked.txt").write_text("edited\n", encoding="utf-8")
    cfg = load_config(
        CONFIG_PATH,
        [f"paths.data_root={tmp_path / 'data'}", f"outputs.root={tmp_path / 'outputs'}", "device=cpu"],
        project_root=repo,
    )

    context = start_run(cfg, "provenance_test")
    finish_run(context, {"ok": True})
    provenance = json.loads((context.run_dir / "metadata.json").read_text(encoding="utf-8"))[
        "provenance"
    ]

    assert provenance["git"]["dirty"] is True


def test_a_run_outside_a_checkout_records_that_git_was_unavailable(tmp_path: Path) -> None:
    """No commit is not the same as no field: the record says git could not be read."""
    from src.cli import finish_run, start_run

    plain = tmp_path / "unpacked"
    plain.mkdir()
    cfg = load_config(
        CONFIG_PATH,
        [f"paths.data_root={tmp_path / 'data'}", f"outputs.root={tmp_path / 'outputs'}", "device=cpu"],
        project_root=plain,
    )

    context = start_run(cfg, "provenance_test")
    finish_run(context, {"ok": True})
    provenance = json.loads((context.run_dir / "metadata.json").read_text(encoding="utf-8"))[
        "provenance"
    ]

    assert provenance["git"]["available"] is False
    assert provenance["git"]["reason"]
    # The configuration hash does not depend on git, so it is recorded either way.
    assert provenance["config"]["resolved_sha256"]


def test_the_config_digest_covers_the_resolved_file_and_not_the_source_alone(tmp_path: Path) -> None:
    """Two runs of one stage file with different overrides must not hash the same."""
    base = [f"paths.data_root={tmp_path / 'data'}", f"outputs.root={tmp_path / 'outputs'}"]
    first = load_config(CONFIG_PATH, [*base, "device=cpu", "seed=0"])
    second = load_config(CONFIG_PATH, [*base, "device=cpu", "seed=1"])
    for index, cfg in enumerate((first, second)):
        run = tmp_path / f"run{index}"
        run.mkdir()
        (run / "config.yaml").write_text(repr(cfg.to_dict()), encoding="utf-8")
        (run / "config.source.yaml").write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    one = config_digests(tmp_path / "run0")
    two = config_digests(tmp_path / "run1")

    assert one["resolved_sha256"] != two["resolved_sha256"]
    assert one["source_sha256"] == two["source_sha256"]
