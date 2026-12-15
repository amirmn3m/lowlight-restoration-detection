#!/usr/bin/env python
"""Build the delivery archive, and prove it holds the whole project.

Two pushes in a row shipped a zip without ``src/data``. Nineteen modules import
``src.data``, so the delivered archive could not even import the trainer. The
cause was an exclusion rule that matched a *path component* named ``data``
anywhere, which silently swallowed the ``src/data`` package along with the
project's ``data/`` folder.

So the rule here is written the way the exclusion is actually meant: ``data`` and
``outputs`` are excluded only at the top level of the project (the downloaded
datasets and the run directories), while ``__pycache__`` and friends are excluded
wherever they appear. Nothing else is filtered.

The archive is then checked against the source tree file by file, and each
member's bytes are compared with the file on disk. A missing or truncated file is
an error, not a warning: this script is the packaging step, and a zip that cannot
import its own trainer must never reach the Drive.

Every script in ``scripts/`` is import-checked from the extracted archive, not a
hand-picked few: the list that used to live here named twelve of the twenty-seven
scripts and omitted the two that produce the thesis's numbers.

Usage
-----
    python scripts/build_archive.py                     # build + verify + import check
    python scripts/build_archive.py --out /tmp/x.zip    # somewhere else
    python scripts/build_archive.py --no-import-check   # skip the extraction step
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.name
DEFAULT_OUT = ROOT.parent / f"{PACKAGE}.zip"

#: Excluded only when they are the first part of the path inside the package.
#: ``data/`` is the downloaded datasets, ``outputs/`` is run directories; neither
#: belongs in a delivery archive, and neither is code.
EXCLUDED_TOP_LEVEL = {
    "data",
    "outputs",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
    ".mypy_cache",
    ".ruff_cache",
}
#: Excluded wherever they appear.
EXCLUDED_ANYWHERE = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".mypy_cache", ".ruff_cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}
EXCLUDED_NAMES = {".DS_Store", "Thumbs.db"}
#: Files inside an excluded directory that still belong in the archive: the
#: placeholder that explains what the excluded directory is for.
KEEP_INSIDE_EXCLUDED = {"outputs/README.md"}

#: The modules the delivered archive must be able to import. If one of these is
#: missing, the archive is broken even if it looks complete.
REQUIRED_MODULES = [
    "src.config",
    "src.train",
    "src.runs",
    "src.data",
    "src.data.duplicates",
    "src.data.verify",
    "src.data.datamodule",
    "src.data.lol_split",
    "src.data.synthetic",
    "src.data.download",
    "src.data.exdark_to_yolo",
    "src.data.exdark_official",
    "src.data.annotations",
    "src.evaluate_restoration",
    "src.models",
    "src.losses",
    "src.plots",
    "src.external",
    "src.vendor.zero_dce_model",
    "src.vendor.retinexformer_arch",
    "src.quality",
]
#: The scripts the delivered archive must be able to run: every script in the tree, read from
#: disk rather than kept by hand. The hand list this replaced named twelve of the twenty-seven
#: scripts in the tree and had gone stale, and the two it left out were ``run_stage3.py`` and
#: ``run_stats.py`` - the scripts that produce every number in the thesis. A list maintained
#: beside a growing directory is stale the moment a script is added, and a script that cannot
#: import is exactly the delivery fault this check exists to catch.
REQUIRED_SCRIPTS = sorted(f"scripts/{path.name}" for path in (ROOT / "scripts").glob("*.py"))


def excluded(relative: Path) -> bool:
    """Whether a path inside the package is deliberately left out of the archive."""
    parts = relative.parts
    if not parts:
        return True
    if relative.as_posix() in KEEP_INSIDE_EXCLUDED:
        return False
    if parts[0] in EXCLUDED_TOP_LEVEL:
        return True
    if any(part in EXCLUDED_ANYWHERE for part in parts):
        return True
    if relative.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return relative.name in EXCLUDED_NAMES


def expected_members(root: Path = ROOT) -> list[str]:
    """Every file that belongs in the archive, as archive paths, sorted."""
    root = Path(root)
    package = root.name
    members: list[str] = []
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        relative = path.relative_to(root)
        if excluded(relative):
            continue
        members.append(f"{package}/{relative.as_posix()}")
    return members


def build(out: Path = DEFAULT_OUT, root: Path = ROOT) -> Path:
    """Write the archive and verify it against the tree in the same call."""
    root = Path(root)
    out = Path(out)
    members = expected_members(root)
    if not members:
        raise SystemExit(f"refusing to build: {root} holds no files to package")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            archive.write(root / Path(member).relative_to(root.name), member)
    verify(out, root)
    return out


def verify(archive_path: Path, root: Path = ROOT) -> list[str]:
    """Fail unless the archive holds every expected file, byte for byte."""
    archive_path = Path(archive_path)
    expected = expected_members(root)
    with zipfile.ZipFile(archive_path) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        present = set(names)
        missing = [member for member in expected if member not in present]
        extra = sorted(present - set(expected))
        damaged: list[str] = []
        for member in expected:
            if member not in present:
                continue
            on_disk = (Path(root) / Path(member).relative_to(Path(root).name)).read_bytes()
            in_zip = archive.read(member)
            if hashlib.sha256(on_disk).digest() != hashlib.sha256(in_zip).digest():
                damaged.append(member)
        bad = archive.testzip()
    problems: list[str] = []
    if missing:
        problems.append(f"{len(missing)} file(s) in the tree are missing from the archive: {missing[:10]}")
    if extra:
        problems.append(f"{len(extra)} file(s) in the archive are not in the tree: {extra[:10]}")
    if damaged:
        problems.append(f"{len(damaged)} file(s) differ from the tree: {damaged[:10]}")
    if bad:
        problems.append(f"the archive is corrupt at {bad}")
    if problems:
        raise SystemExit("archive check failed:\n  " + "\n  ".join(problems))
    return expected


def import_check(archive_path: Path, root: Path = ROOT) -> str:
    """Extract into an empty directory and import every entry point from there.

    The data root is a temporary path: nothing here needs the datasets, and this
    must not touch a real one. What it proves is that the archive holds every
    module the delivered code imports, which is exactly what the last two pushes
    did not.
    """
    archive_path = Path(archive_path)
    workspace = Path(tempfile.mkdtemp(prefix="archive-check-"))
    try:
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(workspace)
        package = workspace / Path(root).name
        if not (package / "src").is_dir():
            raise SystemExit(f"the archive does not contain {Path(root).name}/src")
        missing = [module for module in REQUIRED_MODULES if not _module_path(package, module)]
        missing += [script for script in REQUIRED_SCRIPTS if not (package / script).is_file()]
        if missing:
            raise SystemExit(f"the archive is missing {len(missing)} required file(s): {missing}")

        data_root = workspace / "data-root-that-does-not-exist"
        code = _import_program(package, data_root)
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(package),
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            raise SystemExit(
                "import check failed inside the extracted archive:\n"
                f"{result.stdout}\n{result.stderr}"
            )
        return result.stdout.strip()
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def _module_path(package: Path, module: str) -> Path | None:
    relative = Path(*module.split("."))
    for candidate in (package / f"{relative}.py", package / relative / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _import_program(package: Path, data_root: Path) -> str:
    """A small program that imports everything and prints one line per import."""
    modules = "\n".join(f"    {name!r}," for name in REQUIRED_MODULES)
    scripts = "\n".join(f"    {name!r}," for name in REQUIRED_SCRIPTS)
    return f'''
import importlib, importlib.util, os, sys
from pathlib import Path

package = Path({str(package)!r})
os.environ.setdefault("LOWLIGHT_DATA_ROOT", {str(data_root)!r})
sys.path.insert(0, str(package))

modules = [
{modules}
]
scripts = [
{scripts}
]

failures = []
for name in modules:
    try:
        importlib.import_module(name)
        print(f"import ok  {{name}}")
    except Exception as error:  # noqa: BLE001 - the message is the point
        failures.append(f"{{name}}: {{type(error).__name__}}: {{error}}")
        print(f"import FAIL {{name}}: {{type(error).__name__}}: {{error}}")

for name in scripts:
    path = package / name
    spec = importlib.util.spec_from_file_location("check_" + Path(name).stem, path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        print(f"import ok  {{name}}")
    except SystemExit:
        print(f"import ok  {{name}} (exited cleanly on import)")
    except Exception as error:  # noqa: BLE001
        failures.append(f"{{name}}: {{type(error).__name__}}: {{error}}")
        print(f"import FAIL {{name}}: {{type(error).__name__}}: {{error}}")

if failures:
    print("FAILURES:", len(failures))
    for line in failures:
        print("  ", line)
    raise SystemExit(1)
print("all imports ok")
'''


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="archive path")
    parser.add_argument("--root", type=Path, default=ROOT, help="source tree to package")
    parser.add_argument(
        "--no-import-check",
        action="store_true",
        help="skip extracting the archive and importing from it",
    )
    args = parser.parse_args(argv)

    archive = build(args.out, args.root)
    members = expected_members(args.root)
    size = archive.stat().st_size
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(f"archive  : {archive}")
    print(f"files    : {len(members)}")
    print(f"bytes    : {size}")
    print(f"sha256   : {digest}")
    print(f"check    : every file in the tree is present, byte for byte")
    if not args.no_import_check:
        output = import_check(archive, args.root)
        print("imports  :")
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
