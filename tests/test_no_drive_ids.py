"""No Drive file id survives in the tree, and nothing addresses a file by one.

A Drive file id changes every time the file behind it is edited, so a path built on
one is stale the next time anything is uploaded. The project used to travel as a zip
addressed that way: every code path, every notebook and the delivery process named an
id, and each re-upload broke them one at a time.

This test is the gate. It reads every file in the tree - code, notebooks, configs and
the prose - and fails on a Drive id, on a Drive download URL, or on a hardcoded
absolute path to somebody's machine. The list of retired ids is the point: a new one
added by a later session is exactly the regression this is here to catch.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: The shape of a Google Drive file id: 33 characters, starting with "1". Matching the
#: shape rather than a list of the four ids this project used is deliberate - a list only
#: catches the ids someone remembered to write down, and the one that comes back is the
#: new one. Nothing in this tree is 33 characters of that alphabet for any other reason:
#: a SHA-256 is 64 hex characters and cannot match.
DRIVE_ID = re.compile(r"(?<![A-Za-z0-9_-])1[A-Za-z0-9_-]{32}(?![A-Za-z0-9_-])")

#: Directories that hold no source: the repository's own metadata, caches, and the
#: virtualenv or build tree the documented setup creates inside the project root. ``.venv``
#: is here because README section 2 makes one there, and a site-packages tree carries other
#: projects' absolute Windows paths - the gate reads this project, not its dependencies.
GENERATED_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
    ".venv",
    "venv",
    ".tox",
    ".nox",
    "build",
    "dist",
    "node_modules",
    ".mypy_cache",
    ".ruff_cache",
    "site-packages",
}

#: Text files worth reading. Everything else is data (a fixture PNG) or a run output.
TEXT_SUFFIXES = {".py", ".ipynb", ".md", ".yaml", ".yml", ".json", ".txt", ".cfg", ".ini", ""}

#: Where a Drive id or a download URL would appear if one came back.
DRIVE_URL = re.compile(r"drive\.(?:google\.com|usercontent\.google\.com)")
#: An absolute path into somebody's home directory or a Windows drive. Colab's and
#: Kaggle's own roots (/content, /kaggle) are not somebody's machine: they are the
#: platform's, and the notebooks address the checkout under them by design.
ABSOLUTE_PATH = re.compile(r"(?:^|[\"'\s(])(?:[A-Za-z]:\\\\|/home/[a-z]|/Users/[A-Za-z])")


def text_files() -> list[Path]:
    """Every tracked-looking text file in the project, excluding this test's own data."""
    found = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(part in GENERATED_DIRS or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        # Never committed, and generated: the datasets and the smoke tree under data/,
        # and every run under outputs/. A run's row.json records the absolute path of the
        # cache it read, which is right for that run and irrelevant to the repository.
        if relative.parts[0] == "data":
            continue
        if relative.parts[0] == "outputs" and path.name != "README.md":
            continue
        if path.name == "external_frame.png":
            continue
        found.append(path)
    return found


def notebook_sources() -> dict[str, str]:
    """Every code and markdown cell of every notebook, as plain text."""
    cells: dict[str, str] = {}
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells[path.name] = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    return cells


def drive_id_hits(name: str, text: str) -> list[str]:
    """Drive-shaped ids in one file's text.

    ``name`` is the file's name relative to the project root. There is no exception: the id this
    project once published is gone from the tree, and one that comes back fails here.
    """
    hits = []
    for match in DRIVE_ID.finditer(text):
        line = text[: match.start()].count("\n") + 1
        hits.append(f"{name}:{line} holds a Drive-shaped id ({match.group(0)[:6]}...)")
    return hits


def test_no_drive_file_id_appears_anywhere() -> None:
    hits = []
    for path in text_files():
        hits += drive_id_hits(
            path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8", errors="replace")
        )
    assert not hits, "a Drive file id is back in the tree:\n" + "\n".join(hits)


def test_no_drive_download_url_appears_in_the_notebooks() -> None:
    """The notebooks fetch code from the repository, not from a Drive link."""
    hits = [
        f"{name}: {match.group(0)}"
        for name, source in notebook_sources().items()
        for match in DRIVE_URL.finditer(source)
    ]
    assert not hits, "a Drive URL is back in a notebook:\n" + "\n".join(hits)


def test_the_code_and_configs_name_no_absolute_path() -> None:
    """Every path is resolved from the project root or from configs/base.yaml."""
    hits = []
    for path in text_files():
        if path.suffix not in {".py", ".yaml", ".yml", ".json", ".cfg", ".ini"}:
            continue
        if path.name == "external_frame.png":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            match = ABSOLUTE_PATH.search(line)
            if match:
                hits.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:100]}")
    assert not hits, "an absolute path is back in the code:\n" + "\n".join(hits)


@pytest.mark.parametrize("name", ["colab_stage1.ipynb", "colab_continue.ipynb"])
def test_every_notebook_gets_the_code_from_the_repository(name: str) -> None:
    """A clone is the only entry point, and it says which commit landed."""
    source = notebook_sources()[name]
    assert "git\", \"clone" in source or '"git", "clone' in source, f"{name} does not clone"
    assert "clone_or_update" in source, f"{name} does not record the commit it ran"
    assert "REPO_URL" in source, f"{name} does not name the repository"


def test_the_grid_driver_is_at_the_root_and_names_scripts_that_exist() -> None:
    """``python run_grid.py`` is the documented entry point, so it must be there and work.

    The driver was written after the frozen snapshot, which is exactly how it went missing
    from the tree once already. It runs the project's scripts as subprocesses, so a renamed
    script breaks it at run time and nowhere else: every script it names is checked here.
    """
    driver = ROOT / "run_grid.py"
    assert driver.is_file(), "run_grid.py is missing from the project root"
    source = driver.read_text(encoding="utf-8")
    assert "def main(" in source and "__main__" in source
    named = set(re.findall(r'child\(\s*"([^"]+)"', source))
    assert named, "run_grid.py names no child script"
    for script in sorted(named):
        assert (ROOT / "scripts" / script).is_file(), f"run_grid.py runs scripts/{script}, which is not there"
    # It is covered by the Drive and absolute-path gates above like any other source file.
    assert driver in text_files()
