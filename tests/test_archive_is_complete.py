"""The delivery archive must hold the whole project.

Two pushes in a row shipped a zip without ``src/data``: the packer excluded any
path component named ``data``, which swallowed the ``src/data`` package along with
the downloaded ``data/`` folder. Nineteen modules import ``src.data``, so the
delivered trainer could not even be imported. These tests are the ones that would
have caught it, and they are what the packaging step runs.

The expected file list is built here, independently of the packer's own filter, so
that a bug in that filter cannot hide behind itself. The only things allowed to be
absent are the short explicit list below.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: The whole exclusion allowlist. Anything not covered by this must be in the
#: archive. It is short on purpose: adding to it is a decision, not an accident.
EXCLUDED_TOP_LEVEL = {"data", "outputs", ".git", ".venv", "venv"}
EXCLUDED_ANYWHERE = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".mypy_cache", ".ruff_cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}
EXCLUDED_NAMES = {".DS_Store", "Thumbs.db"}
#: The one thing kept from inside an excluded directory.
KEEP_INSIDE_EXCLUDED = {"outputs/README.md"}


def _load(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_pkg_{name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder():
    return _load("build_archive")


def _expected(root: Path) -> set[str]:
    """Every file the archive must hold, computed without the packer's filter."""
    package = root.name
    wanted: set[str] = set()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        parts = path.relative_to(root).parts
        if "/".join(parts) in KEEP_INSIDE_EXCLUDED:
            wanted.add(f"{package}/{'/'.join(parts)}")
            continue
        if parts[0] in EXCLUDED_TOP_LEVEL:
            continue
        if any(part in EXCLUDED_ANYWHERE for part in parts):
            continue
        if path.suffix.lower() in EXCLUDED_SUFFIXES:
            continue
        if path.name in EXCLUDED_NAMES:
            continue
        wanted.add(f"{package}/{'/'.join(parts)}")
    return wanted


def _members(archive_path: Path) -> set[str]:
    with zipfile.ZipFile(archive_path) as archive:
        return {name for name in archive.namelist() if not name.endswith("/")}


@pytest.fixture(scope="module")
def archive(tmp_path_factory, builder) -> Path:
    out = tmp_path_factory.mktemp("archive") / "project.zip"
    return builder.build(out, ROOT)


def test_every_source_file_is_in_the_archive(archive: Path) -> None:
    """The test that would have failed on both of the last two pushes."""
    expected = _expected(ROOT)
    present = _members(archive)
    missing = sorted(expected - present)
    assert not missing, f"{len(missing)} file(s) in the tree are missing from the archive: {missing[:10]}"


def test_the_archive_holds_nothing_that_is_not_in_the_tree(archive: Path) -> None:
    extra = sorted(_members(archive) - _expected(ROOT))
    assert not extra, f"the archive holds {len(extra)} file(s) that are not in the tree: {extra[:10]}"


def test_the_archive_holds_every_module_the_trainer_imports(archive: Path) -> None:
    """The named regression: the src/data package, which both bad zips dropped."""
    present = _members(archive)
    for module in ("verify", "datamodule", "download", "lol_split", "synthetic",
                   "exdark_to_yolo", "exdark_official", "annotations", "__init__"):
        member = f"{ROOT.name}/src/data/{module}.py"
        assert member in present, f"{member} is missing from the archive"
    assert f"{ROOT.name}/src/train.py" in present
    assert f"{ROOT.name}/scripts/train_restoration.py" in present


def test_the_archive_holds_every_markdown_the_tree_has(archive: Path) -> None:
    """Run notes travel with the code: a missing one is a delivery bug."""
    present = _members(archive)
    for page in sorted(ROOT.glob("*.md")):
        assert f"{ROOT.name}/{page.name}" in present, f"{page.name} is missing from the archive"


def test_the_gate_catches_a_missing_file(tmp_path: Path, builder) -> None:
    """The packaging gate has to fail on a hole, or it is decoration."""
    archive = tmp_path / "holed.zip"
    members = builder.expected_members(ROOT)
    dropped = next(m for m in members if m.endswith("src/data/verify.py"))
    with zipfile.ZipFile(archive, "w") as handle:
        for member in members:
            if member == dropped:
                continue
            handle.write(ROOT / Path(member).relative_to(ROOT.name), member)
    with pytest.raises(SystemExit) as error:
        builder.verify(archive, ROOT)
    assert "src/data/verify.py" in str(error.value)


def test_the_gate_catches_the_src_data_regression(tmp_path: Path, builder) -> None:
    """Rebuild the exact bug: exclude anything named 'data', then check the gate."""
    archive = tmp_path / "old-bug.zip"
    members = [m for m in builder.expected_members(ROOT) if "/data/" not in m]
    with zipfile.ZipFile(archive, "w") as handle:
        for member in members:
            handle.write(ROOT / Path(member).relative_to(ROOT.name), member)
    with pytest.raises(SystemExit) as error:
        builder.verify(archive, ROOT)
    message = str(error.value)
    assert "src/data/verify.py" in message or "src/data" in message


def test_the_archive_imports_from_an_empty_directory(archive: Path, builder) -> None:
    """Extract it somewhere empty and import every entry point from there."""
    output = builder.import_check(archive, ROOT)
    assert "all imports ok" in output
    assert "FAIL" not in output
    for module in ("src.train", "src.data.verify", "src.runs", "src.evaluate_restoration"):
        assert f"import ok  {module}" in output
    # The two scripts that produce every number in the thesis. Both were absent from the hand
    # list this check used to keep, so neither was verified before delivery.
    for script in ("scripts/run_stage3.py", "scripts/run_stats.py"):
        assert f"import ok  {script}" in output


def test_the_import_check_covers_every_script_in_the_tree(builder) -> None:
    """The checked scripts are read from disk, so a new one cannot slip past the gate.

    The list this replaced named twelve of the twenty-seven scripts in the tree and had gone
    stale. A script that could not import would have reached the delivered archive while the
    packaging step printed "all imports ok".
    """
    on_disk = {f"scripts/{path.name}" for path in (ROOT / "scripts").glob("*.py")}
    assert set(builder.REQUIRED_SCRIPTS) == on_disk


def test_the_packaging_step_runs_the_check(tmp_path: Path) -> None:
    """``scripts/build_archive.py`` verifies in the same call it writes."""
    out = tmp_path / "cli.zip"
    result = subprocess.run(
        [sys.executable, "scripts/build_archive.py", "--out", str(out), "--no-import-check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "every file in the tree is present" in result.stdout
    assert out.is_file()
    assert _members(out) == _expected(ROOT)
