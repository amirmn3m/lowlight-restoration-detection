"""Helpers the Colab notebook imports, so its cells do not depend on each other.

A notebook cell that defines a function for later cells breaks the moment someone
runs the cells out of order. Keeping the helpers in a real module means every cell
can import what it needs and fail with a clear message if the project has not been
unpacked yet.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Callable

__all__ = [
    "OPENCV_HEADLESS_VERSION",
    "OPENCV_PACKAGES",
    "PROJECT",
    "REQUIREMENTS",
    "check_imports",
    "find_data_cache",
    "clone_or_update",
    "REPO_URL",
    "assert_loaded_from_project",
    "invalidate_project_modules",
    "classify_runs",
    "MY_DRIVE",
    "RESULTS_DIR_ENV",
    "mirror_cache_tree",
    "newest_resumable",
    "install_opencv_headless",
    "pip_install",
    "project_ready",
    "run",
    "uninstall_opencv",
]

#: Where the notebook clones the project.
PROJECT = Path("/content/lowlight-restoration-detection")

#: The Colab requirements file, as an absolute path: the install must not depend on
#: the kernel's working directory, which a restarted session does not preserve.
REQUIREMENTS = PROJECT / "requirements-colab.txt"

#: The three distributions that all install a ``cv2`` package into the same place.
OPENCV_PACKAGES = (
    "opencv-python",
    "opencv-contrib-python",
    "opencv-python-headless",
    "opencv-contrib-python-headless",
)

#: The OpenCV version both notebooks end up with; ``requirements-colab.txt`` pins it.
OPENCV_HEADLESS_VERSION = "4.14.0.94"

#: What to tell someone whose kernel is holding an old numpy/opencv build.
DEFAULT_RESTART_HINT = (
    "Do this: Runtime > Restart session, then run all cells again from the top. "
    "The install is kept; /content is not, so the unpack cell has to run again."
)

#: Packages whose import must work in a fresh interpreter before a run is trusted.
CHECKED_PACKAGES = (
    "numpy",
    "pandas",
    "cv2",
    "matplotlib",
    "PIL",
    "torch",
    "ultralytics",
    "huggingface_hub",
)


def project_ready() -> Path:
    """Return the project directory, failing with a useful message if it is absent."""
    if not (PROJECT / "scripts" / "run_baseline.py").is_file():
        raise RuntimeError(
            f"{PROJECT} does not contain the project yet. Run the unpack cell (cell 3) first."
        )
    return PROJECT


def newest_resumable(
    family: str, seed: int | None = None, project: Path | None = None
) -> Path | None:
    """The newest *finished* run of this family (and seed), or ``None``.

    A directory left behind by an interrupted session holds checkpoints and no
    ``results.json``. Its name sorts newer than the run that finished, so choosing
    "the newest checkpoint" would silently continue an abandoned run from epoch 3
    while a finished 100-epoch run sat beside it. Every interrupted directory is
    printed before returning, and never returned.
    """
    root = Path(project) if project is not None else project_ready()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.runs import newest_finished, partial_runs, why_partial

    runs_root = root / "outputs" / "runs"
    for path in partial_runs(runs_root, pattern=f"*_stage2-{family}"):
        print("not using " + why_partial(path))
    return newest_finished(runs_root, pattern=f"*_stage2-{family}", family=family, seed=seed)


def classify_runs(project: Path | None = None) -> dict:
    """Count the run directories by what each one is, and say what is missing.

    A Stage 3 or Stage 4 directory is a finished result without ever holding a
    ``results.json``: its own marker (``stage3.json``, ``stats.json``, the grid
    figure) is what says it finished. Judging everything by one filename listed
    completed analysis under "interrupted", which reads as work that never
    finished. The rule lives in ``src/runs.py`` so the scripts and the notebook
    cannot disagree.
    """
    root = Path(project) if project is not None else project_ready()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.runs import partial_runs, run_kind, summarise_runs, why_partial

    runs_root = root / "outputs" / "runs"
    summary = summarise_runs(runs_root)
    summary["reasons"] = [
        f"{why_partial(path)} [{run_kind(path)[0]}]" for path in partial_runs(runs_root)
    ]
    return summary


def run(command: list[str], *, label: str | None = None, cwd: Path | None = None) -> float:
    """Run a project command, print what it was and how long it took, and stop on failure.

    Args:
        command: The command and its arguments, e.g. ``["python", "scripts/verify_data.py"]``.
        label: What to call it in the timing line; defaults to the script name.
        cwd: Working directory; defaults to the unpacked project.

    Returns:
        The wall-clock seconds it took.
    """
    directory = cwd or project_ready()
    name = label or (Path(command[1]).name if len(command) > 1 else command[0])
    print(f"\n$ {' '.join(command)}", flush=True)
    started = time.perf_counter()
    subprocess.run(command, cwd=str(directory), check=True)
    elapsed = time.perf_counter() - started
    print(f"-> {name} took {elapsed:.1f} s", flush=True)
    return elapsed


def _is_under(path: Path | str, project: Path) -> bool:
    """Whether ``path`` resolves inside ``project``."""
    try:
        Path(path).resolve().relative_to(project)
    except (ValueError, OSError):
        return False
    return True


def invalidate_project_modules(project: Path | str) -> list[str]:
    """Drop every module that came from this project's tree, then clear the caches.

    The unpack cell deletes the old tree and writes the new one under a live kernel.
    Python does not re-read a module it has already imported, so a cell that imported
    ``src.preflight`` from the previous tree keeps running the old code, and its
    traceback points at the new file. The name has to leave ``sys.modules``; a plain
    re-import is served from the cache, and ``importlib.reload`` only reloads the one
    module you name, not the submodules that imported it.

    Modules are matched two ways, because one is not enough: by name (``src`` and
    ``src.*``, which also catches namespace packages whose ``__file__`` is None), and
    by location (anything whose ``__file__`` or ``__path__`` is under ``project``,
    which is how ``colab_helpers`` itself is imported - by top-level name from
    ``notebooks/``).

    Args:
        project: The freshly unpacked project root.

    Returns:
        The names dropped, sorted, so a cell can print what it invalidated.
    """
    project = Path(project).resolve()
    dropped: list[str] = []
    for name, module in list(sys.modules.items()):
        if name == "src" or name.startswith("src."):
            dropped.append(name)
            continue
        location = getattr(module, "__file__", None)
        if location is not None:
            if _is_under(location, project):
                dropped.append(name)
            continue
        for entry in list(getattr(module, "__path__", []) or []):
            if _is_under(entry, project):
                dropped.append(name)
                break
    for name in dropped:
        sys.modules.pop(name, None)
    # Dropping the names is not enough on its own. CPython decides whether a cached
    # .pyc is still valid from the source's mtime and size, so a file replaced in the
    # same second with the same byte count is served from its old bytecode - the same
    # defect one layer down. The unpack deletes the tree, so this normally finds
    # nothing; it is here for the case where a tree is written over in place.
    for cache in list(project.rglob("__pycache__")):
        shutil.rmtree(cache, ignore_errors=True)
    importlib.invalidate_caches()
    return sorted(dropped)


def assert_loaded_from_project(
    project: Path | str, modules: tuple[str, ...] | list[str]
) -> list[dict[str, str]]:
    """Import each module and prove it is the file inside this tree.

    Import the module after :func:`invalidate_project_modules` and this is the proof
    that the running code is the unpacked code: the module's own ``__file__``, checked
    against the project root, plus a sha256 of that file so the line in the notebook
    is evidence a reader can compare rather than a claim.

    Args:
        project: The freshly unpacked project root.
        modules: Dotted module names, e.g. ``src.preflight``.

    Returns:
        ``[{"module", "file", "sha256"}]`` in the order asked for.

    Raises:
        RuntimeError: when a module's file is not under ``project``, naming it. A
            stale module that slipped through the invalidation is exactly the failure
            this refuses to let pass as a green register.
    """
    project = Path(project).resolve()
    loaded: list[dict[str, str]] = []
    for name in modules:
        module = importlib.import_module(name)
        location = getattr(module, "__file__", None)
        if location is None or not _is_under(location, project):
            raise RuntimeError(
                f"{name} is loaded from {location}, which is not inside {project}. This "
                "kernel is still running the previous tree's code; run the unpack cell "
                "again (it invalidates the project's modules) before trusting anything "
                "below this line."
            )
        path = Path(location).resolve()
        loaded.append(
            {
                "module": name,
                "file": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return loaded


def check_imports(
    packages: tuple[str, ...] = CHECKED_PACKAGES, *, restart_hint: str | None = None
) -> dict[str, str]:
    """Import the packages in a *fresh* interpreter and return their versions.

    A cell that upgrades numpy, pandas or opencv leaves the running kernel holding
    the old compiled extensions, which fails later with an ImportError that looks
    unrelated. Checking in a subprocess proves the environment a run will actually
    use, and the failure message says what to do about it.

    Args:
        packages: Import names to check.
        restart_hint: What to tell the user when the check fails; each platform has
            its own way of restarting a session.

    Returns:
        ``{import name: version}`` for the packages that imported.

    Raises:
        RuntimeError: when a fresh interpreter cannot import them, which means the
            runtime needs restarting before any project script will work.
    """
    script = (
        "import importlib, json\n"
        "out = {}\n"
        "for name in %r:\n"
        "    module = importlib.import_module(name)\n"
        "    out[name] = getattr(module, '__version__', '?')\n"
        "print(json.dumps(out))\n"
    ) % (list(packages),)
    finished = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    if finished.returncode != 0:
        raise RuntimeError(
            "a fresh interpreter cannot import the installed packages, which means this "
            "runtime is still holding the previous numpy/pandas/opencv build.\n"
            + (restart_hint or DEFAULT_RESTART_HINT)
            + "\n\n"
            + (finished.stderr or "").strip()
        )
    versions = json.loads(finished.stdout.strip().splitlines()[-1])
    for name, version in versions.items():
        print(f"  {name:<16} {version}")
    return versions


def pip_install(
    requirements: Path | str = REQUIREMENTS,
    *,
    quiet: bool = True,
    label: str = "the requirements file",
) -> str:
    """Install a requirements file with the running interpreter, failing loudly.

    A ``%pip`` line does not raise when pip fails: IPython prints the error and the
    cell carries on, so the next steps run against a half-installed environment and
    the failure surfaces later as an ImportError whose fix-it advice (restart the
    session) is wrong. This runs the same command as a subprocess, shows pip's
    output, and raises with the end of it, so the cell stops where the problem is.

    Args:
        requirements: The requirements file. Absolute by default, so a kernel whose
            working directory is not the project still finds it.
        quiet: Pass ``-q`` to pip.
        label: What to call the file in the error message.

    Returns:
        The pip output, so the notebook can show what it did.

    Raises:
        RuntimeError: when the file is missing, or when pip exits non-zero.
    """
    path = Path(requirements)
    if not path.is_file():
        raise RuntimeError(
            f"no requirements file at {path}, so nothing can be installed.\n"
            "The project is not unpacked there: run the cell that unpacks it first. "
            "A restarted session has to unpack it again, because /content is wiped."
        )
    command = [sys.executable, "-m", "pip", "install"]
    if quiet:
        command.append("-q")
    command += ["-r", str(path)]
    print(f"\n$ {' '.join(command)}", flush=True)
    finished = subprocess.run(command, capture_output=True, text=True)
    output = ((finished.stdout or "") + (finished.stderr or "")).strip()
    if output:
        print(output, flush=True)
    if finished.returncode != 0:
        tail = "\n".join(output.splitlines()[-25:])
        raise RuntimeError(
            f"pip could not install {label} (exit code {finished.returncode}), so the "
            "packages this run needs are not installed. Nothing after this line ran; "
            "this cell is safe to run again once the cause is fixed.\n\n" + tail
        )
    return output


def uninstall_opencv(packages: tuple[str, ...] = OPENCV_PACKAGES) -> str:
    """Remove every OpenCV distribution before the pinned one is installed.

    Two distributions that both provide ``cv2`` install into the same directory, and
    pip does not treat that as a conflict: whichever installed last wins and the
    other one's files stay behind, so ``import cv2`` loads a mix of two versions and
    fails in ways that look unrelated to opencv. Kaggle ships opencv-python and
    opencv-python-headless at one version and opencv-contrib-python at another, so
    the install starts from none of them.

    Args:
        packages: The distributions to remove.

    Returns:
        The pip output, so the notebook can show what it did.
    """
    finished = subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", *packages],
        capture_output=True,
        text=True,
    )
    return (finished.stdout or finished.stderr).strip()


def install_opencv_headless(version: str = OPENCV_HEADLESS_VERSION) -> str:
    """Make the pinned headless wheel the last thing that wrote into ``cv2/``.

    ``ultralytics`` declares ``opencv-python`` as a dependency, so installing the
    requirements brings that distribution back even though they pin the headless
    one. Removing it and reinstalling the pinned wheel with ``--no-deps`` leaves
    exactly one OpenCV in the environment, and it is the pinned one.

    The pinned wheel is ``opencv-contrib-python-headless``, not the plain headless
    distribution: BRISQUE, the paper's primary quality axis, is ``cv2.quality`` and
    only the contrib builds carry it. Installing the plain headless wheel here would
    quietly remove the quality module from an environment that had it.

    Args:
        version: The pinned version, which ``requirements-colab.txt`` also pins.

    Returns:
        The pip output, so the notebook can show what it did.
    """
    commands = (
        [sys.executable, "-m", "pip", "uninstall", "-y", *OPENCV_PACKAGES],
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--force-reinstall",
            "--no-deps",
            f"opencv-contrib-python-headless=={version}",
        ],
    )
    outputs: list[str] = []
    for command in commands:
        finished = subprocess.run(command, capture_output=True, text=True)
        outputs.append((finished.stdout or finished.stderr).strip())
    return "\n".join(part for part in outputs if part)


#: Where Colab mounts Drive. Shared drives mount beside My Drive under the same tree.
DRIVE_ROOT = Path("/content/drive")

#: The folders Drive keeps for itself; walking into them is useless.
_DRIVE_BOOKKEEPING = (".shortcut-targets-by-id", ".file-revisions-by-id", ".Encrypted")


def drive_roots(root: Path = DRIVE_ROOT) -> list[Path]:
    """The mounted Drive trees worth searching: My Drive and any shared drive.

    Args:
        root: The Drive mount point.

    Returns:
        Every visible directory directly under the mount, empty when Drive is not mounted.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    return [path for path in sorted(root.iterdir()) if path.is_dir() and not path.name.startswith(".")]


def _walk_drive(root: Path, max_depth: int):
    """Yield every path under each mounted Drive, at most ``max_depth`` folders deep."""
    for base in drive_roots(root):
        for current, dirs, files in os.walk(base):
            here = Path(current)
            if len(here.relative_to(base).parts) >= max_depth:
                dirs[:] = []
            dirs[:] = [
                name for name in dirs if name not in _DRIVE_BOOKKEEPING and not name.startswith(".")
            ]
            yield here, files


def _is_drive_shortcut(path: Path) -> bool:
    """True for the tiny URL file a Drive shortcut is, which is not the file itself."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(64)
    except OSError:
        return False
    return b"drive.google.com" in head and not head.startswith(b"PK")


#: The repository the code comes from. A clone is the only entry point.
#:
#: The project used to travel as a zip on a Drive, addressed by a file id, and a
#: Drive id changes every time the file is edited. Every path built on one went
#: stale the next time the zip was re-uploaded. A commit id does not move, so the
#: checkout records the commit instead and a run can name it.
REPO_URL = "https://github.com/amirmn3m/lowlight-restoration-detection.git"


def _scrub(text: str, token: str) -> str:
    """Take a credential out of anything about to be printed or raised."""
    return text.replace(token, "***") if token else text


def _auth_env(token: str) -> dict[str, str]:
    """The environment that carries a token to one git command, and to nothing else.

    The token travels as an ``http.extraheader`` supplied through git's environment
    configuration, never in the remote URL. A URL with a credential in it is copied into
    ``.git/config`` by ``git clone``, where it stays for the life of the checkout and is
    printed by any command that echoes the remote; this entry is read for the one command
    it is set on and is stored nowhere.

    ``GIT_TERMINAL_PROMPT`` is turned off so a rejected credential fails with git's own
    message instead of waiting for a username that no notebook can type.
    """
    if not token:
        return {}
    credential = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
    return {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.extraheader",
        "GIT_CONFIG_VALUE_0": f"Authorization: Basic {credential}",
        "GIT_TERMINAL_PROMPT": "0",
    }


def _git(
    args: list[str], *, cwd: Path | None = None, token: str = "", check: bool = True
) -> subprocess.CompletedProcess:
    """Run one git command; keep its output unless it failed."""
    finished = subprocess.run(
        ["git", *args],
        cwd=None if cwd is None else str(cwd),
        capture_output=True,
        text=True,
        env={**os.environ, **_auth_env(token)},
    )
    if check and finished.returncode != 0:
        detail = _scrub((finished.stderr or finished.stdout or "").strip(), token)
        raise RuntimeError(f"git {' '.join(args)} failed (exit {finished.returncode}):\n{detail}")
    return finished


def _clone(project: Path, url: str, token: str, log: Callable[[str], None]) -> None:
    """Clone into ``project``, adopting an existing non-git tree rather than deleting it.

    A session that ran before this notebook cloned anything already holds the project
    as a plain folder, with the 2 GB of downloaded data inside it. Deleting that folder
    to make room for a clone would throw the download away for nothing: the clone is
    made beside it and only its ``.git`` moves in, so ``reset --hard`` then rewrites the
    tracked files and leaves ``data/`` and ``outputs/`` exactly where they were.
    """
    project.parent.mkdir(parents=True, exist_ok=True)
    staging = project.parent / (project.name + ".clone-tmp")
    if staging.exists():
        shutil.rmtree(staging)
    _git(["clone", "--quiet", "--no-checkout", url, str(staging)], token=token)
    if project.exists() and any(project.iterdir()):
        if (project / ".git").exists():
            shutil.rmtree(staging)
            return
        shutil.move(str(staging / ".git"), str(project / ".git"))
        shutil.rmtree(staging)
        log(f"adopted the existing tree at {project} as a git checkout: data/ and outputs/ kept")
    else:
        if project.exists():
            project.rmdir()
        staging.rename(project)


def clone_or_update(
    project: Path | str = PROJECT,
    url: str = REPO_URL,
    ref: str = "",
    token: str = "",
    log: Callable[[str], None] = print,
    fresh: bool | None = None,
) -> dict:
    """Put the project at ``project`` from ``url`` and return the commit that landed.

    First run: the repository is cloned. Every run after that: the remote is fetched and
    the working tree is reset to it, so a session always runs the code at the commit it
    names, never a mix of an old copy and a new one. ``data/`` and ``outputs/`` are not
    tracked, so a re-used session keeps its download and its runs.

    Args:
        project: Where the tree goes. Defaults to :data:`PROJECT`.
        url: The repository. Defaults to :data:`REPO_URL`.
        ref: A tag, branch or commit to check out. Empty means the default branch tip,
            which is what a session that just wants the current code should use.
        token: A GitHub token for a private repository, read from Colab's secrets by the
            notebook. It is never printed, never written into the record, and never written
            into the checkout's git config: it authenticates each command through git's
            environment (:func:`_auth_env`), not through the remote URL.
        log: Where progress lines go.
        fresh: Whether the tree at ``project`` was just cloned by the caller. ``None``, the
            default, decides from the tree: no ``.git`` means a clone is needed. A notebook
            that clones first, because it has to import this module out of the clone, passes
            ``True``: without it the freshly cloned worktree reads as a pile of edits the
            user made and this call is about to discard.

    Returns:
        The record written to ``outputs/archive_source.json``: which remote, which ref was
        asked for, which branch and commit are on disk, and whether the tree is dirty.
        The file name is historical - it used to record which archive was unpacked.

    Raises:
        RuntimeError: the clone failed, or what landed is not the project.
    """
    project = Path(project)

    fresh = not (project / ".git").is_dir() if fresh is None else bool(fresh)
    discarded = 0
    if not fresh:
        # Only a tree that was already a checkout can have local edits to lose, so a caller
        # that just cloned passes fresh=True and nothing is counted. Deciding from the tree
        # alone is not enough: a worktree that was never checked out reads as one deletion
        # per tracked file, which is a pile of edits the user never made.
        # Tracked files only. A reset rewrites tracked files and leaves untracked ones alone,
        # so the download in data/ is not an edit about to be lost, and neither is a
        # __pycache__ written by importing this module from the fresh clone.
        status = _git(
            ["status", "--porcelain", "--untracked-files=no"], cwd=project, token=token, check=False
        ).stdout
        discarded = len([line for line in status.splitlines() if line.strip()])

    try:
        if fresh:
            _clone(project, url, token, log)
    except RuntimeError as error:
        if token:
            raise
        raise RuntimeError(
            f"could not clone {url}.\n{error}\n"
            "If the repository is private, add a GitHub token as a Colab secret named "
            "GITHUB_TOKEN (key icon in the left sidebar) with read access to it, then run "
            "this cell again. Nothing else in this notebook needs a credential."
        ) from error

    _git(["fetch", "--quiet", "--prune", "--tags", "--force", "origin"], cwd=project, token=token)
    if ref:
        _git(["checkout", "--quiet", "--force", ref], cwd=project, token=token)
        where = ref
    else:
        head = _git(
            ["symbolic-ref", "--short", "refs/remotes/origin/HEAD"], cwd=project, token=token, check=False
        )
        branch = head.stdout.strip().split("/", 1)[-1] if head.returncode == 0 and head.stdout.strip() else ""
        if not branch:
            branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=project, token=token).stdout.strip()
        _git(["checkout", "--quiet", "--force", branch], cwd=project, token=token)
        _git(["reset", "--quiet", "--hard", f"origin/{branch}"], cwd=project, token=token)
        where = branch

    if not (project / "scripts" / "run_baseline.py").is_file():
        raise RuntimeError(
            f"{url} at {where} does not hold the project: scripts/run_baseline.py is not there. "
            "Check that REPO_URL names the repository and not a subfolder of it."
        )

    commit = _git(["rev-parse", "HEAD"], cwd=project, token=token).stdout.strip()
    describe = _git(["describe", "--tags", "--always"], cwd=project, token=token, check=False).stdout.strip()
    dirty = _git(
        ["status", "--porcelain", "--untracked-files=no"], cwd=project, token=token
    ).stdout
    record = {
        "source": "git",
        "remote": url,
        "requested_ref": ref,
        "checked_out": where,
        "commit": commit,
        "short_commit": commit[:12],
        "describe": describe,
        "dirty_files": len([line for line in dirty.splitlines() if line.strip()]),
        "discarded_edits": discarded,
        "files": len(
            [p for p in project.rglob("*") if p.is_file() and ".git" not in p.relative_to(project).parts]
        ),
    }
    log(f"code: {url} at {where}, commit {record['short_commit']}"
        + (f" ({describe})" if describe and describe != record["short_commit"] else ""))
    if discarded:
        log(f"!! discarded {discarded} locally modified file(s) to match the commit")
    if record["dirty_files"]:
        log(f"!! {record['dirty_files']} file(s) still differ from the commit")
    return record


def find_data_cache(root: Path = DRIVE_ROOT, max_depth: int = 3) -> Path | None:
    """The newest tar under the mounted Drive that holds a ``data/`` tree.

    The archive is recognised by what is inside it, so its name and folder do not have
    to match a constant in a notebook cell.

    Args:
        root: The Drive mount point.
        max_depth: How many folders below the mount to search.

    Returns:
        The path to unpack, or None when no prepared cache is there.
    """
    candidates: list[Path] = []
    for here, files in _walk_drive(root, max_depth):
        for name in files:
            if not name.lower().endswith((".tar", ".tar.gz")):
                continue
            path = here / name
            try:
                if _is_drive_shortcut(path):
                    continue
                with tarfile.open(path) as archive:
                    for member in archive.getmembers()[:50]:
                        if member.name == "data" or member.name.startswith("data/"):
                            candidates.append(path)
                            break
            except (OSError, tarfile.TarError):
                continue
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


#: The one setting that names the Drive results folder: the folder inside the user's own My
#: Drive that holds this project's run directories, its figures and its Stage 1 baseline
#: cache. It is a path relative to My Drive - never a folder id - and it has no default.
RESULTS_DIR_ENV = "LOWLIGHT_RESULTS_DIR"

#: The shape of a Drive folder id: 33 characters, starting with "1". A path is never one, so a
#: value that matches is a pasted id rather than a folder name, and is named as that mistake.
_DRIVE_ID = re.compile(r"^1[A-Za-z0-9_-]{32}$")

#: Where Colab mounts My Drive: the account whose own Drive holds the results.
MY_DRIVE = Path("/content/drive/MyDrive")


def results_folder(
    drive: Path | str | None = None, name: str | None = None, *, create: bool = False
) -> Path:
    """The Drive folder this session reads and writes, from the one setting that names it.

    The notebook's configuration cell (section 2) puts the folder's path in
    ``LOWLIGHT_RESULTS_DIR``; a script that is not in a notebook passes ``name``. There is no
    default and nothing is searched for. A session that guesses which folder holds the results
    can land in one somebody else owns and shared with the account, and then reuse a baseline
    cache that was measured on a different split - which is a wrong number in a table, not a
    missing file. So an unset setting stops the cell that needs it and names the cell to edit.

    Args:
        drive: ``My Drive``; defaults to ``/content/drive/MyDrive``.
        name: The folder's path relative to ``My Drive``. Read from the environment when
            omitted.
        create: Make the folder, and any missing parent, when it is not there. Refused when
            ``My Drive`` itself is not mounted: a plain folder made at that path would take the
            results and lose them with the session.

    Returns:
        The absolute path of the folder. Nothing is created unless ``create`` is true.

    Raises:
        RuntimeError: the setting is empty, or names an absolute path, a Drive folder id, a
            path that leaves ``My Drive``, or a path that is an existing file.
    """
    drive = Path(drive) if drive is not None else MY_DRIVE
    chosen = (name if name is not None else os.environ.get(RESULTS_DIR_ENV) or "").strip()
    if not chosen:
        raise RuntimeError(
            "the Drive results folder is not set, and this notebook will not guess one. Set it in "
            'the configuration cell in section 2 - DRIVE_RESULTS_DIR = "thesis-results", the name '
            "of a folder in your own My Drive - then run that cell and this one again. It is a "
            "path relative to My Drive, never a folder id, and there is no default: a guessed "
            "folder can be one somebody else shared with the account, and its baseline cache may "
            "have been measured on a different split."
        )
    if _DRIVE_ID.match(chosen):
        raise RuntimeError(
            f"the Drive results folder is set to a folder id ({chosen[:6]}...), which is not a "
            "path. Set it to the folder's own name in your own My Drive, for example "
            '"thesis-results".'
        )
    relative = Path(chosen)
    if relative.is_absolute():
        raise RuntimeError(
            f"the Drive results folder is set to {chosen}, which is an absolute path. Give the "
            'path relative to My Drive, for example "thesis-results".'
        )
    if ".." in relative.parts:
        raise RuntimeError(
            f"the Drive results folder is set to {chosen}, which leaves My Drive. Give a path "
            'inside My Drive, for example "thesis-results".'
        )
    folder = drive / relative
    if folder.exists() and not folder.is_dir():
        raise RuntimeError(
            f"the Drive results folder is set to {chosen}, and {folder} is a file, not a folder."
        )
    if create:
        if not drive.is_dir():
            raise RuntimeError(
                f"{drive} is not mounted, so anything written there would vanish with the session. "
                "Run the mount cell (section 2) first."
            )
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def mirror_cache_tree(source: Path, target: Path, log: Callable[[str], None] = print) -> int:
    """Copy a cache tree so the copy holds what this session holds, and nothing older.

    A plain ``dirs_exist_ok`` copy merges: every file the session no longer has stays in
    the target. The chunk files are named by the frame range they cover, and a split that
    loses frames ends its last chunk at a different frame, so the merged copy keeps a
    chunk the split no longer reaches. The next session restores that row, finds it covers
    more frames than the split holds, deletes it and recomputes the baseline again - every
    session, for ever. Only ``chunk_*.npz`` are removed; anything else in the target is
    left alone.

    Args:
        source: The session's cache tree, for example ``outputs/cache``.
        target: Where the Drive copy lives.
        log: Callable used for the report line.

    Returns:
        How many stale chunk files were removed.
    """
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    removed = 0
    for row in sorted(path for path in source.rglob("*") if path.is_dir()):
        destination = target / row.relative_to(source)
        if not destination.is_dir():
            continue
        keep = {child.name for child in row.iterdir()}
        for stale in sorted(destination.glob("chunk_*.npz")):
            if stale.name not in keep:
                stale.unlink()
                removed += 1
    shutil.copytree(source, target, dirs_exist_ok=True)
    if removed:
        log(f"removed {removed} chunk file(s) from {target} that this session no longer has")
    return removed


def copy_results_to_drive(
    project: Path | None = None, drive: Path | None = None, results: str | None = None
) -> Path:
    """Copy the session's run outputs to the Drive, and say where they went.

    Called after every stage, not only at the end: a crash in Stage 3 or Stage 4 used to take
    the whole session's training with it, because the only copy cell was the last cell in the
    notebook. The copy is idempotent (``dirs_exist_ok``), so calling it after each stage costs a
    directory walk over what has already been copied and nothing else.

    Args:
        project: The checkout; defaults to :func:`project_ready`.
        drive: ``My Drive``; defaults to ``/content/drive/MyDrive``.
        results: The folder's path relative to ``My Drive``. Read from
            ``LOWLIGHT_RESULTS_DIR`` when omitted, and the cell stops when neither is set.

    Returns:
        The results folder the copy went into.
    """
    project = Path(project) if project is not None else project_ready()
    source = project / "outputs" / "runs"
    if not source.is_dir():
        raise RuntimeError(f"{source} does not exist, so there is nothing to copy")
    # Refuses an unset setting and an unmounted Drive itself, so a session that cannot reach the
    # Drive stops here rather than writing into a plain folder that vanishes with the runtime.
    target = results_folder(drive, results, create=True)
    shutil.copytree(source, target, dirs_exist_ok=True)
    # The baseline per-image records live in outputs/cache, outside outputs/runs, which is why
    # the first dry run of this notebook found none of them on the Drive. Copy them too.
    cache_source = project / "outputs" / "cache"
    if cache_source.is_dir():
        mirror_cache_tree(cache_source, target / "cache")
    archive_source = project / "outputs" / "archive_source.json"
    if archive_source.is_file():
        shutil.copy2(archive_source, target / "archive_source.json")
    return target
