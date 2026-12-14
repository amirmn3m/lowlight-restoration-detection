"""Helpers the Kaggle notebook imports, so its cells do not depend on each other.

Kaggle differs from Colab in four ways that change how this pipeline is wired up,
and those differences live here rather than in the notebook cells:

* There is no Google Drive to mount. The project arrives as a Kaggle Dataset under
  ``/kaggle/input``, which is read-only, so it is copied into ``/kaggle/working``
  before anything runs (that copy happens in the notebook's own bootstrap cell,
  because the helpers cannot be imported until the project is there).
* ``/kaggle/working`` is the only directory that survives the session: it becomes
  the notebook's output, which is how results and a prepared dataset leave Kaggle.
* Prepared data can be attached as a second dataset. That is Kaggle's version of
  the Drive cache the Colab notebook uses, and :func:`find_attached_data` detects
  it so the download step can be skipped.
* The accelerator is a per-notebook setting that is not stored in the file, so the
  GPU is checked in a fresh interpreter before and after the install and the
  notebook stops rather than silently running on the CPU.

The runner is the Colab one (``colab_helpers.run``), so both notebooks execute the
pipeline through exactly the same code and neither is a fork of the other.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from collections.abc import Sequence
from pathlib import Path
from shutil import copytree, rmtree
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from colab_helpers import (  # noqa: E402
    CHECKED_PACKAGES,
    OPENCV_HEADLESS_VERSION,
    check_imports as _check_imports,
    install_opencv_headless,
    pip_install,
    run,
    uninstall_opencv,
)

__all__ = [
    "CHECKED_PACKAGES",
    "INPUT",
    "OPENCV_HEADLESS_VERSION",
    "PROJECT",
    "WORKING",
    "check_imports",
    "find_attached_data",
    "fresh_gpu_report",
    "install_opencv_headless",
    "latest_run",
    "pip_install",
    "project_ready",
    "require_gpu",
    "restore_data",
    "run",
    "run_device",
    "run_project",
    "uninstall_opencv",
]

#: The only directory whose contents survive the session and become the output.
WORKING = Path("/kaggle/working")

#: Read-only mount point for every attached dataset.
INPUT = Path("/kaggle/input")

#: Where the notebook's bootstrap cell copies the project.
PROJECT = WORKING / "lowlight-restoration-detection"

#: A directory counts as prepared data when it has the raw tree or the converted one.
DATA_MARKERS = ("raw/exdark", "processed/exdark_yolo")

#: What to tell someone whose kernel is holding an old build, in Kaggle's words.
KAGGLE_RESTART_HINT = (
    "Do this: Run > Restart & Clear Cell Outputs, then run the notebook from the top. "
    "The install stays for this session, and /kaggle/working stays too, but the cell "
    "that unpacks the project has to run again."
)


def check_imports(packages: tuple[str, ...] = CHECKED_PACKAGES) -> dict[str, str]:
    """Import the packages in a fresh interpreter, with Kaggle's restart wording.

    Args:
        packages: Import names to check.

    Returns:
        ``{import name: version}`` for the packages that imported.

    Raises:
        RuntimeError: when a fresh interpreter cannot import them, which means the
            session needs restarting before any project script will work.
    """
    return _check_imports(packages, restart_hint=KAGGLE_RESTART_HINT)


def project_ready() -> Path:
    """Return the project directory, failing with a useful message if it is absent.

    Returns:
        The unpacked project directory.

    Raises:
        RuntimeError: when the bootstrap cell has not run yet.
    """
    if not (PROJECT / "scripts" / "run_baseline.py").is_file():
        raise RuntimeError(
            f"{PROJECT} does not contain the project yet. Run the cell that unpacks "
            "the attached dataset (section 2) first."
        )
    return PROJECT


def run_project(command: Sequence[str], label: str | None = None) -> float:
    """Run a project script from the project directory and return its wall-clock time.

    Args:
        command: The command and its arguments, e.g. ``["python", "scripts/verify_data.py"]``.
        label: What to call it in the timing line; defaults to the script name.

    Returns:
        The wall-clock seconds it took.
    """
    return run(list(command), label=label, cwd=project_ready())


def find_attached_data(root: Path = INPUT, max_depth: int = 3) -> Path | None:
    """Find prepared data attached as a second dataset.

    Kaggle has no Drive to mount, so a cached copy of ``data/`` travels as a
    dataset: either the directory itself (``.../data`` with ``raw/`` or
    ``processed/`` inside) or a tar of it. This looks for either and returns
    nothing when neither is attached, which is the normal first-session case.

    Args:
        root: The read-only input tree, ``/kaggle/input`` on Kaggle.
        max_depth: How many directory levels below ``root`` to search.

    Returns:
        The data directory or the tar file, or ``None`` when no dataset is attached.
    """
    root = Path(root)
    if not root.is_dir():
        return None
    for current, dirs, files in _walk(root, max_depth):
        for name in sorted(files):
            if name.endswith(".tar"):
                # ``data.tar`` or ``lowlight-data.tar``, never ``metadata.tar``: a tar
                # of anything else would be taken for the dataset and copied in.
                stem = name[: -len(".tar")].lower()
                if stem == "data" or "lowlight" in stem:
                    return current / name
        if current.name == "data" and any((current / marker).exists() for marker in DATA_MARKERS):
            return current
    return None


def restore_data(source: Path, dest: Path | None = None) -> str:
    """Copy attached prepared data into the project, replacing anything already there.

    A copy rather than a symlink is deliberate: ``/kaggle/input`` is a read-only
    mount on a different filesystem, and tools that walk the tree (``pathlib.rglob``
    on Python 3.11, Ultralytics' dataset scan) do not descend into symlinked
    directories, so a symlinked ``data/`` would quietly look empty.

    Args:
        source: The directory or tar returned by :func:`find_attached_data`.
        dest: Destination data root; defaults to ``<project>/data``.

    Returns:
        A one-line description of what was restored, for the notebook to print.

    Raises:
        FileNotFoundError: when the source does not exist.
    """
    source = Path(source)
    dest = Path(dest) if dest is not None else project_ready() / "data"
    if not source.exists():
        raise FileNotFoundError(f"attached data not found at {source}")
    if dest.exists():
        rmtree(dest)
    if source.is_dir():
        copytree(source, dest)
        return f"copied prepared data from {source} to {dest}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(source) as archive:
        try:
            archive.extractall(dest.parent, filter="data")
        except TypeError:  # Python older than the extraction-filter backport
            archive.extractall(dest.parent)
    if not dest.is_dir():
        raise RuntimeError(f"{source} did not contain a data directory at {dest.name}/")
    return f"extracted prepared data from {source} to {dest.parent}"


def fresh_gpu_report() -> dict[str, Any]:
    """Ask a *fresh* interpreter what torch sees, which is what a run will see.

    Returns:
        ``{"torch", "cuda", "cuda_available", "devices": [{"index", "name", "total_memory_gb"}]}``.

    Raises:
        RuntimeError: when a fresh interpreter cannot even import torch.
    """
    script = (
        "import json, torch\n"
        "out = {'torch': torch.__version__, 'cuda': torch.version.cuda,\n"
        "       'cuda_available': torch.cuda.is_available(), 'devices': []}\n"
        "if out['cuda_available']:\n"
        "    for index in range(torch.cuda.device_count()):\n"
        "        props = torch.cuda.get_device_properties(index)\n"
        "        out['devices'].append({'index': index, 'name': props.name,\n"
        "            'total_memory_gb': round(props.total_memory / 1024**3, 2)})\n"
        "print(json.dumps(out))\n"
    )
    finished = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    if finished.returncode != 0:
        raise RuntimeError(
            "a fresh interpreter cannot import torch, so no project script can run.\n"
            "Restart the session (Run > Restart) and run the notebook from the top.\n\n"
            + (finished.stderr or "").strip()
        )
    return json.loads(finished.stdout.strip().splitlines()[-1])


def require_gpu(report: dict[str, Any] | None = None) -> dict[str, Any]:
    """Stop the notebook unless torch can see a GPU, instead of running on the CPU.

    The accelerator is a per-notebook setting that lives in the Kaggle editor, not
    in the notebook file, so a notebook that ran on a GPU yesterday runs on the CPU
    today unless someone flips it back. A slow run that looks like a result is
    worse than a stopped one.

    Args:
        report: A report from :func:`fresh_gpu_report`; computed when omitted.

    Returns:
        The report, once it is known to have a GPU in it.

    Raises:
        RuntimeError: when no GPU is visible, with the exact steps to fix it.
    """
    report = report or fresh_gpu_report()
    if not report.get("cuda_available"):
        raise RuntimeError(
            "No GPU is visible to torch, so this notebook stops here rather than "
            "producing CPU-speed numbers.\n"
            "In the Kaggle editor:\n"
            "  1. Open the right-hand panel and find 'Session options'.\n"
            "  2. Set 'Accelerator' to 'GPU T4 x2' (the only free GPU since the P100\n"
            "     was retired in September 2026).\n"
            "  3. Wait for the session to restart, then run the notebook from the top.\n"
            "The accelerator is a per-notebook setting and is not saved in this file."
        )
    return report


def latest_run(stage: str, project: Path | None = None) -> Path:
    """Return the newest run directory for a stage, e.g. ``"baseline"``.

    Args:
        stage: The stage suffix the scripts use (``download``, ``verify``,
            ``convert``, ``datacard``, ``baseline``, ``benchmark``,
            ``detection_grid``, ``manifest``).
        project: Project directory; defaults to the unpacked one.

    Returns:
        The newest ``outputs/runs/<timestamp>_<stage>`` directory.

    Raises:
        FileNotFoundError: when no run of that stage exists yet.
    """
    root = Path(project) if project is not None else project_ready()
    runs_root = root / "outputs" / "runs"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.runs import finished_runs, partial_runs, why_partial

    # Only a run that wrote results.json is finished. A directory left behind by an
    # interrupted session has a newer name and no results, and must not be read as
    # this step's output.
    finished = finished_runs(runs_root, pattern=f"*_{stage}")
    if finished:
        return finished[-1]
    candidates = sorted(p for p in runs_root.glob(f"*_{stage}") if p.is_dir())
    if not candidates:
        raise FileNotFoundError(f"no {stage!r} run under {runs_root}; run that step first")
    for path in partial_runs(runs_root, pattern=f"*_{stage}"):
        print(why_partial(path))
    raise FileNotFoundError(
        f"every {stage!r} run under {runs_root} was interrupted: none of them wrote results.json. "
        "Run that step again."
    )


def newest_resumable(family: str, seed: int | None = None, project: Path | None = None) -> Path | None:
    """The newest *finished* run of this family (and seed), or ``None``.

    A directory left behind by an interrupted session holds checkpoints and no
    ``results.json``. Its name sorts newer than the run that finished, so picking
    "the newest checkpoint" would silently continue an abandoned run from epoch 3.
    Every interrupted directory is printed before returning, and never returned.
    """
    root = Path(project) if project is not None else project_ready()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.runs import newest_finished, partial_runs, why_partial

    runs_root = root / "outputs" / "runs"
    for path in partial_runs(runs_root, pattern=f"*_stage2-{family}"):
        print("not using " + why_partial(path))
    return newest_finished(runs_root, pattern=f"*_stage2-{family}", family=family, seed=seed)


def run_device(run_dir: Path) -> dict[str, Any]:
    """Report the device that actually produced a run's numbers.

    ``metadata.json`` records the device the config asked for, which is ``cuda``
    even when the script was started with ``--device cpu``. The device the run
    resolved and then used is written to ``results.json`` under ``settings.device``,
    so that is what this reports; the requested one comes along beside it, and the
    metadata value is used only for a run that wrote no results.

    Args:
        run_dir: A run directory written by the project.

    Returns:
        ``{"run", "device", "requested", "resolved", "gpu_name", "vram_gb",
        "gpu_count", "torch"}``, with ``None`` where the run recorded nothing.

    Raises:
        FileNotFoundError: when the run has no ``metadata.json``.
    """
    run_dir = Path(run_dir)
    path = run_dir / "metadata.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing, so this run cannot say what device it used")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    environment = metadata.get("environment") or {}
    gpu = environment.get("gpu") or {}
    devices = gpu.get("devices") or []
    first = devices[0] if devices else {}
    resolved = None
    results_path = run_dir / "results.json"
    if results_path.is_file():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        resolved = (results.get("settings") or {}).get("device")
    return {
        "run": run_dir.name,
        "device": resolved or metadata.get("device"),
        "requested": metadata.get("device"),
        "resolved": resolved is not None,
        "gpu_name": first.get("name"),
        "vram_gb": first.get("total_memory_gb"),
        "gpu_count": gpu.get("count"),
        "torch": (environment.get("packages") or {}).get("torch"),
    }


def _walk(root: Path, max_depth: int) -> list[tuple[Path, list[str], list[str]]]:
    """Walk ``root`` at most ``max_depth`` levels down, breadth first and sorted.

    Args:
        root: Directory to walk.
        max_depth: Depth below ``root`` to descend; 0 means ``root`` only.

    Returns:
        ``(directory, subdirectory names, file names)`` tuples, as ``os.walk`` yields.
    """
    entries: list[tuple[Path, list[str], list[str]]] = []
    for current, dirs, files in os.walk(root):
        path = Path(current)
        depth = len(path.relative_to(root).parts)
        if depth >= max_depth:
            dirs[:] = []
        dirs.sort()
        entries.append((path, list(dirs), sorted(files)))
    return entries
