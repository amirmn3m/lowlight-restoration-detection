#!/usr/bin/env python
"""Prove the setup and the tree, in one command.

Every check this project needs before a run, in one pass, one line each: the interpreter, torch
and the GPU, the one OpenCV that carries BRISQUE, the commit and whether the tree is clean, the
configs and the approved recipe, the data tree, and - with ``--full`` - the test suite, the smoke
run and the claim index over that smoke run.

A line is ``PASS``, ``FAIL`` or ``SKIP``, the value that was measured, and on anything that did
not pass, what to do about it. ``SKIP`` is not a failure: it says the check could not run here
and why. The exit status is 0 when every check that ran passed, 1 when any of them failed.

Nothing here trains anything and nothing measures a number: the smoke run is the only pipeline
that runs, and every number it produces is meaningless by design.

Examples
--------
    python scripts/verify_setup.py                 # the fast checks, a few seconds
    python scripts/verify_setup.py --full          # plus the suite, the smoke run and the index
    python scripts/verify_setup.py --data-root D:/thesis/data
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, NamedTuple, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: The interpreter the project pins. ``requirements.txt`` is headed "Pinned dependencies for
#: Python 3.11", and README section 0b step 1 installs "Python 3.11 64-bit".
PYTHON_PIN = (3, 11)

#: The approved training recipe the grid trains and refuses to run without. The value itself is
#: read from ``src.preflight``: one definition, so this check cannot disagree with the gate.
APPROVED_CONFIG = "configs/stage2_strong_stable.yaml"

#: The four distributions that all write ``cv2/``. Exactly one may be installed, and it has to be
#: the contrib one: BRISQUE lives in ``cv2.quality``, which the other three do not ship.
OPENCV_DISTRIBUTIONS = (
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless",
)
OPENCV_PIN_NAME = "opencv-contrib-python"

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"


class Result(NamedTuple):
    """What one check found: its name, its status, the measured value and what to do."""

    name: str
    status: str
    detail: str
    fix: str = ""


class Context:
    """Everything the checks share: where the project is, where the data is, how far to go.

    A plain class rather than a dataclass: ``scripts/build_archive.py`` imports every script
    from an extracted copy without registering it in ``sys.modules``, and a dataclass cannot
    resolve its own string annotations there.
    """

    def __init__(
        self,
        project: Path,
        full: bool,
        given_data_root: Path | None = None,
    ) -> None:
        self.project = project
        self.full = full
        self.given_data_root = given_data_root
        #: The Stage 1 configuration with this run's data root applied, once the configs load.
        self.config: object | None = None
        #: Set by the smoke check: the claim index has nothing to index without it.
        self.smoke_ok = False
        self.log_dir: Path | None = None

    def data_root(self) -> Path:
        """The data directory: ``--data-root`` when given, else the config's, else ``data/``."""
        if self.given_data_root is not None:
            return self.given_data_root
        if self.config is not None:
            return Path(self.config.paths.data_root)
        return self.project / "data"

    def logs(self) -> Path:
        """Where the slow checks write their full output. ``outputs/`` is git-ignored."""
        if self.log_dir is None:
            self.log_dir = self.project / "outputs" / "verify_setup"
            self.log_dir.mkdir(parents=True, exist_ok=True)
        return self.log_dir


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def pinned_version(name: str) -> str | None:
    """The ``==`` pin for a distribution in ``requirements.txt``, or None when it has none."""
    path = ROOT / "requirements.txt"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(rf"^{re.escape(name)}==(\S+)$", text, flags=re.MULTILINE)
    return match.group(1) if match else None


def run_command(command: Sequence[str], cwd: Path, log: Path) -> tuple[int, str]:
    """Run a child process, keep its output in ``log``, and return its code and its last lines.

    The smoke run and the suite print hundreds of lines; the one line this report shows is the
    verdict, and the whole output stays in the log for whoever has to act on it.
    """
    started = time.time()
    with log.open("w", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(str(part) for part in command)}\n")
        handle.flush()
        completed = subprocess.run(
            [str(part) for part in command],
            cwd=str(cwd),
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        handle.write(f"\n[exit {completed.returncode} after {time.time() - started:.0f} s]\n")
    try:
        lines = [line for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        lines = []
    return completed.returncode, (lines[-1] if lines else "")


def last_meaningful_line(text: str) -> str:
    """The last line of a captured block, trimmed to something that fits on one report line."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line = lines[-1] if lines else ""
    return line if len(line) <= 160 else line[:157] + "..."


def image_count(directory: Path) -> int:
    """How many image files a directory holds, ignoring hidden files such as ``.DS_Store``."""
    from src.constants import IGNORED_FILENAMES, IMAGE_EXTENSIONS

    if not directory.is_dir():
        return 0
    return sum(
        1
        for path in directory.iterdir()
        if path.is_file()
        and path.name not in IGNORED_FILENAMES
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_count(directory: Path) -> int:
    """How many YOLO label files a directory holds."""
    if not directory.is_dir():
        return 0
    return sum(1 for path in directory.glob("*.txt") if path.is_file())


# ---------------------------------------------------------------------------------------------
# the machine
# ---------------------------------------------------------------------------------------------
def check_python(ctx: Context) -> Result:
    """The interpreter is the one the project pins."""
    version = sys.version_info
    got = f"{version.major}.{version.minor}.{version.micro}"
    bits = "64-bit" if sys.maxsize > 2**32 else "32-bit"
    detail = f"{got} {platform.python_implementation()}, {bits}"
    if (version.major, version.minor) == PYTHON_PIN:
        return Result("python", PASS, detail)
    pinned = f"{PYTHON_PIN[0]}.{PYTHON_PIN[1]}"
    return Result(
        "python",
        FAIL,
        f"{detail}, and the project pins {pinned}",
        f"install Python {pinned} {bits} and make .venv from it (README section 0b, step 1), "
        f"then run this again inside that environment",
    )


def check_torch(ctx: Context) -> Result:
    """torch imports, and it can see the GPU the grid trains on."""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - a missing or broken torch is the finding
        return Result(
            "torch",
            FAIL,
            f"cannot import torch ({type(exc).__name__}: {exc})",
            "install the pinned environment (README section 2, or Terminal > Run Task > "
            "Setup: install everything)",
        )

    cuda_build = torch.version.cuda
    wheel = f"CUDA {cuda_build}" if cuda_build else "a CPU build"
    if torch.cuda.is_available():
        try:
            properties = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info(0)
        except Exception as exc:  # noqa: BLE001 - a driver that answers the first call only
            return Result(
                "torch",
                PASS,
                f"{torch.__version__} ({wheel}), CUDA available, but the device details "
                f"could not be read ({type(exc).__name__})",
            )
        return Result(
            "torch",
            PASS,
            f"{torch.__version__} ({wheel}), {properties.name}, "
            f"{properties.total_memory / 1024**3:.1f} GB VRAM ({free / 1024**3:.1f} GB free)",
        )

    if not cuda_build:
        return Result(
            "torch",
            FAIL,
            f"{torch.__version__} is a CPU build, so CUDA can never be available",
            "reinstall torch from the CUDA index (README section 2, step 1): "
            "pip install torch==2.14.1 torchvision==0.29.1 --index-url "
            "https://download.pytorch.org/whl/cu130",
        )
    return Result(
        "torch",
        FAIL,
        f"{torch.__version__} ({wheel}), but CUDA sees no device",
        "check the NVIDIA driver with nvidia-smi, then python scripts/check_gpu.py",
    )


def check_opencv(ctx: Context) -> Result:
    """Exactly one OpenCV is installed, it is the contrib one, and ``cv2.quality`` imports."""
    installed: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = (distribution.metadata["Name"] or "").lower()
        if name in OPENCV_DISTRIBUTIONS:
            installed[name] = distribution.version
    pinned = pinned_version(OPENCV_PIN_NAME)
    pin = f"{OPENCV_PIN_NAME}=={pinned}" if pinned else OPENCV_PIN_NAME

    if not installed:
        return Result(
            "opencv",
            FAIL,
            "no OpenCV distribution is installed",
            f"pip install --force-reinstall --no-deps {pin}",
        )
    if len(installed) > 1:
        listed = ", ".join(f"{name} {version}" for name, version in sorted(installed.items()))
        return Result(
            "opencv",
            FAIL,
            f"{len(installed)} distributions write cv2/: {listed}",
            "pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python "
            f"opencv-contrib-python-headless, then pip install --force-reinstall --no-deps {pin} "
            "(README section 2, step 4)",
        )

    name, version = next(iter(installed.items()))
    if name != OPENCV_PIN_NAME:
        return Result(
            "opencv",
            FAIL,
            f"{name} {version} only; cv2.quality (BRISQUE) is contrib-only",
            f"pip uninstall -y {name}, then pip install --force-reinstall --no-deps {pin}",
        )
    if pinned and version != pinned:
        return Result(
            "opencv",
            FAIL,
            f"{name} {version}, not the pinned {pinned}",
            f"pip install --force-reinstall --no-deps {pin}",
        )
    try:
        import cv2
        import cv2.quality  # noqa: F401 - the import is the check
    except Exception as exc:  # noqa: BLE001 - any import failure is the finding
        return Result(
            "opencv",
            FAIL,
            f"{name} {version}, but cv2.quality does not import ({type(exc).__name__})",
            f"pip install --force-reinstall --no-deps {pin}",
        )
    return Result("opencv", PASS, f"{name} {version} (cv2 {cv2.__version__}), cv2.quality imports")


def check_git(ctx: Context) -> Result:
    """The commit this tree is, and whether tracked files have been edited since."""
    if not (ctx.project / ".git").exists():
        return Result(
            "git",
            SKIP,
            "not a git checkout, so there is no commit to report",
            "clone the repository rather than unpacking a copy, so every result can name its commit",
        )

    def git(*arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *arguments], cwd=str(ctx.project), capture_output=True, text=True, check=False
        )

    head = git("rev-parse", "--short", "HEAD")
    if head.returncode != 0:
        return Result(
            "git",
            FAIL,
            f"git cannot read HEAD here ({head.stderr.strip().splitlines()[:1]})",
            "run this from the repository root, with git installed",
        )
    branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    status = git("status", "--porcelain", "--untracked-files=no")
    dirty = [line for line in status.stdout.splitlines() if line.strip()]
    where = f"{head.stdout.strip()} on {branch}"
    if dirty:
        return Result(
            "git",
            FAIL,
            f"{where}, {len(dirty)} tracked file(s) modified",
            "commit or stash them: a result can only be tied to a commit the tree still matches",
        )
    return Result("git", PASS, f"{where}, clean")


# ---------------------------------------------------------------------------------------------
# the configuration
# ---------------------------------------------------------------------------------------------
def check_configs(ctx: Context) -> Result:
    """Every config loads, and the Stage 1 one is kept for the data checks."""
    from src.config import load_config

    # base.yaml is a fragment, not a stage: it carries no ``stage`` key and every stage file
    # extends it, so it is loaded through the seven files below rather than on its own.
    files = sorted(
        path for path in (ctx.project / "configs").glob("*.yaml") if path.name != "base.yaml"
    )
    if not files:
        return Result("configs", FAIL, "no stage configs in configs/", "re-clone the repository")
    broken: list[str] = []
    for path in files:
        try:
            load_config(path)
        except Exception as exc:  # noqa: BLE001 - any load failure is the finding
            broken.append(f"{path.name} ({type(exc).__name__}: {exc})")
    if broken:
        return Result(
            "configs",
            FAIL,
            f"{len(broken)} of {len(files)} do not load: {'; '.join(broken[:3])}",
            "the loader validates every key: the message names the file and the key. "
            "git diff configs/ shows what changed",
        )
    try:
        ctx.config = load_config(
            ctx.project / "configs" / "stage1.yaml",
            [f"paths.data_root={ctx.data_root().as_posix()}"],
        )
    except Exception as exc:  # noqa: BLE001 - reported as a config failure
        return Result(
            "configs",
            FAIL,
            f"{len(files)} load, but stage1.yaml does not with this data root ({type(exc).__name__})",
            "check --data-root: it has to be a directory path, not a file",
        )
    return Result(
        "configs",
        PASS,
        f"{len(files)} stage configs load (base.yaml is the fragment they extend), "
        f"including {APPROVED_CONFIG.split('/')[-1]}",
    )


def check_recipe(ctx: Context) -> Result:
    """The approved recipe hashes to the value the grid refuses to run without."""
    from src.config import load_config, recipe_fingerprint
    from src.preflight import APPROVED_RECIPE_FINGERPRINT, expected_recipe_check

    ok, detail, fix = expected_recipe_check(ctx.project, APPROVED_CONFIG)
    if ok:
        return Result("recipe", PASS, detail)
    fingerprint = ""
    try:
        fingerprint = recipe_fingerprint(load_config(ctx.project / APPROVED_CONFIG, []))
    except Exception:  # noqa: BLE001 - the gate's own message is what matters
        pass
    measured = f"hashes to {fingerprint[:12]}, not {APPROVED_RECIPE_FINGERPRINT[:12]}"
    return Result("recipe", FAIL, f"{detail}; {measured}", fix)


# ---------------------------------------------------------------------------------------------
# the data
# ---------------------------------------------------------------------------------------------
def check_data_root(ctx: Context) -> Result:
    """The data directory exists at all, or says plainly that nothing has been downloaded."""
    if ctx.config is None:
        return Result("data", SKIP, "the configs did not load, so the data paths are unknown")
    root = ctx.data_root()
    if not root.is_dir():
        return Result(
            "data",
            SKIP,
            f"nothing at {root}: the data has not been downloaded yet, and the three data "
            "checks below are skipped for that reason",
            "python scripts/download_data.py (about 1.9 GB, resumable), then run this again",
        )
    return Result("data", PASS, f"{root} exists")


def _no_config(ctx: Context, name: str) -> Result:
    return Result(name, SKIP, "the configs did not load, so the data paths are unknown")


def check_data_lol(ctx: Context) -> Result:
    """LOL holds one dark frame per bright frame in each split the config expects."""
    if ctx.config is None:
        return _no_config(ctx, "data.lol")
    root = Path(ctx.config.paths.lol_root)
    if not root.is_dir():
        return Result("data.lol", SKIP, f"{root} is not there, so LOL has not been downloaded")

    problems: list[str] = []
    counted: list[str] = []
    for split, expected in sorted(ctx.config.data.lol.expected_pairs.items()):
        low = image_count(root / split / "low")
        high = image_count(root / split / "high")
        counted.append(f"{split} {low}/{high} of {expected}")
        if low != expected or high != expected:
            problems.append(f"{split} holds {low} low and {high} high, expected {expected} each")
    if problems:
        return Result(
            "data.lol",
            FAIL,
            "; ".join(problems),
            "python scripts/download_data.py (it resumes), then python scripts/verify_data.py",
        )
    return Result("data.lol", PASS, f"{', '.join(counted)} pairs")


def check_data_exdark(ctx: Context) -> Result:
    """ExDark holds the 7,363 frames the pipeline expects, with annotations beside them."""
    if ctx.config is None:
        return _no_config(ctx, "data.exdark")
    exdark = ctx.config.data.exdark
    root = Path(ctx.config.paths.exdark_raw)
    if not root.is_dir():
        return Result("data.exdark", SKIP, f"{root} is not there, so ExDark has not been downloaded")

    images_dir = root / exdark.images_subdir
    found = image_count(images_dir)
    expected = exdark.expected.images
    if found != expected:
        return Result(
            "data.exdark",
            FAIL,
            f"{found} images in {images_dir.name}/, expected {expected}",
            "python scripts/download_data.py (it resumes), then python scripts/verify_data.py",
        )

    official = root / exdark.official_annotations_subdir
    if official.is_dir():
        source = "the authors' ExDark_Annno tree"
    else:
        mirrors = [root / name for name in exdark.annotation_files.values()]
        if not any(path.is_file() for path in mirrors):
            return Result(
                "data.exdark",
                FAIL,
                f"{found} images, but no annotations at all",
                "python scripts/download_data.py, which fetches the authors' annotation archive",
            )
        source = "the mirror's COCO files, not the authors' release"
    return Result("data.exdark", PASS, f"{found} images (expected {expected}), {source}")


def check_data_converted(ctx: Context) -> Result:
    """The YOLO tree exists, and its own conversion report matches the files on disk."""
    if ctx.config is None:
        return _no_config(ctx, "data.converted")
    from src.data.exdark_to_yolo import SPLITS, conversion_report

    root = Path(ctx.config.paths.exdark_yolo)
    report = conversion_report(root)
    if not report:
        return Result(
            "data.converted",
            SKIP,
            f"{root} holds no conversion_report.json, so the YOLO tree has not been built",
            "python scripts/convert_labels.py",
        )

    expected = report.get("images_per_split") or {}
    problems: list[str] = []
    counted: list[str] = []
    for split in SPLITS:
        images = image_count(root / "images" / split)
        labels = label_count(root / "labels" / split)
        counted.append(f"{split} {images}")
        want = expected.get(split)
        if want is not None and images != want:
            problems.append(f"{split} holds {images} images, its report says {want}")
        if labels != images:
            problems.append(f"{split} holds {images} images and {labels} labels")
    if problems:
        return Result(
            "data.converted",
            FAIL,
            "; ".join(problems),
            "python scripts/convert_labels.py --force rebuilds the tree from the download",
        )
    boxes = report.get("boxes_total")
    tail = f", {boxes} boxes" if isinstance(boxes, int) else ""
    return Result("data.converted", PASS, f"{', '.join(counted)} images, one label each{tail}")


# ---------------------------------------------------------------------------------------------
# the slow checks
# ---------------------------------------------------------------------------------------------
def check_tests(ctx: Context) -> Result:
    """The test suite passes. It needs no data and no GPU, and takes a few minutes."""
    log = ctx.logs() / "pytest.log"
    code, tail = run_command([sys.executable, "-m", "pytest", "-q"], ctx.project, log)
    if code == 0:
        return Result("tests", PASS, tail or "the suite passed")
    return Result(
        "tests",
        FAIL,
        f"pytest exited {code}: {tail or 'no output'}",
        f"the first FAILED line in {log} names the test and the assertion",
    )


def check_smoke(ctx: Context) -> Result:
    """The whole pipeline runs end to end on four synthetic frames, on the CPU."""
    data_root = ctx.data_root()
    log = ctx.logs() / "smoke.log"
    command = [sys.executable, "run_grid.py", "--smoke", "--data-root", str(data_root)]
    code, tail = run_command(command, ctx.project, log)
    if code != 0:
        return Result(
            "smoke",
            FAIL,
            f"run_grid.py --smoke exited {code}: {tail or 'no output'}",
            f"the STOPPED block in {log} names the step and what to do about it",
        )
    runs = data_root / "smoke" / "outputs" / "runs"
    made = sorted(path.name for path in runs.iterdir() if path.is_dir()) if runs.is_dir() else []
    ctx.smoke_ok = True
    return Result("smoke", PASS, f"{len(made)} run directories under {runs.name}/, in {runs.parent}")


def check_claim_index(ctx: Context) -> Result:
    """Every number the smoke run's reports print is a number its artifacts hold."""
    if not ctx.smoke_ok:
        return Result("claims", SKIP, "the smoke run did not finish, so there is nothing to index")
    smoke_outputs = ctx.data_root() / "smoke" / "outputs"
    runs = smoke_outputs / "runs"
    if not runs.is_dir():
        return Result("claims", SKIP, f"{runs} is not there, so the smoke run wrote no runs")

    log = ctx.logs() / "claim_index.log"
    before = {path.name for path in runs.iterdir() if path.is_dir()}
    command = [
        sys.executable,
        "scripts/make_claim_index.py",
        "--runs-root",
        str(runs),
        "--override",
        f"outputs.root={smoke_outputs.as_posix()}",
    ]
    code, tail = run_command(command, ctx.project, log)
    if code != 0:
        return Result(
            "claims",
            FAIL,
            f"make_claim_index.py exited {code}: {tail or 'no output'}",
            f"read {log}: the smoke's Stage 3 run should hold stage3_table.md and stage3.json",
        )

    created = sorted(
        (path for path in runs.iterdir() if path.is_dir() and path.name not in before),
        key=lambda path: path.name,
    )
    summary_path = created[-1] / "claims.json" if created else None
    if summary_path is None or not summary_path.is_file():
        return Result(
            "claims",
            FAIL,
            "the index ran but wrote no claims.json, so nothing was checked",
            f"read {log}",
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    unmatched = len(summary.get("unmatched", []))
    mismatch = len(summary.get("mismatch", []))
    claims = summary.get("claims", 0)
    # How many of those runs hold a report to index at all: ``make_claim_index.READERS`` reads
    # these four artifacts, and a run directory holding none of them (a convert run, an earlier
    # index run) is listed but contributes no claim. Counting those would overstate what was
    # checked.
    artifacts = ("stage3.json", "stats.json", "stage6.json", "results.json")
    indexed = sum(
        1
        for run in summary.get("runs", [])
        if any((Path(run) / name).is_file() for name in artifacts)
    )
    if unmatched or mismatch:
        return Result(
            "claims",
            FAIL,
            f"{claims} claim(s) from {indexed} run(s) with a report: {unmatched} unmatched, "
            f"{mismatch} mismatch",
            f"claims.json names every one of them: {summary_path}",
        )
    return Result(
        "claims",
        PASS,
        f"{claims} claim(s) from {indexed} run(s) with a report: 0 unmatched, 0 mismatch",
    )


# ---------------------------------------------------------------------------------------------
# the list
# ---------------------------------------------------------------------------------------------
class Check(NamedTuple):
    """One entry of the report: its name, the function, and how it is introduced while it runs."""

    name: str
    run: Callable[[Context], Result]
    running: str = ""


#: The checks, in the order they run. The machine first, because a broken interpreter or a
#: missing torch makes every later line a repeat of the same fact; the data before the two slow
#: checks that use it; the claim index last, because it reads what the smoke run wrote.
CHECKS: tuple[Check, ...] = (
    Check("python", check_python),
    Check("torch", check_torch),
    Check("opencv", check_opencv),
    Check("git", check_git),
    Check("configs", check_configs),
    Check("recipe", check_recipe),
    Check("data", check_data_root),
    Check("data.lol", check_data_lol),
    Check("data.exdark", check_data_exdark),
    Check("data.converted", check_data_converted),
    Check("tests", check_tests, running="python -m pytest -q, a few minutes"),
    Check("smoke", check_smoke, running="run_grid.py --smoke, about a minute"),
    Check("claims", check_claim_index, running="make_claim_index.py over the smoke run"),
)

#: The checks ``--full`` adds. Everything else is fast enough to run every time.
SLOW: frozenset[str] = frozenset({"tests", "smoke", "claims"})


def selected(full: bool) -> tuple[Check, ...]:
    """The checks this run performs: all of them with ``--full``, the fast ones without."""
    return CHECKS if full else tuple(check for check in CHECKS if check.name not in SLOW)


def render(result: Result) -> str:
    """One result as the line a reader scans, with the fix indented under a failure."""
    line = f"{result.status:<4}  {result.name:<14}  {result.detail}"
    if result.fix:
        line += f"\n      {'':<14}  -> {result.fix}"
    return line


def summarise(results: Sequence[Result]) -> str:
    """The one-line verdict, which counts every check that ran."""
    passed = sum(1 for result in results if result.status == PASS)
    failed = sum(1 for result in results if result.status == FAIL)
    skipped = sum(1 for result in results if result.status == SKIP)
    head = f"{passed} passed, {failed} failed, {skipped} skipped"
    if failed:
        return f"{head}: not ready - fix the FAIL line(s) above."
    if skipped:
        return f"{head}: every check that ran passed; the skipped ones are named above."
    return f"{head}: the setup is ready."


def run(checks: Iterable[Check], ctx: Context, say: Callable[[str], None] = print) -> int:
    """Run the checks in order, print each result, and return the exit status."""
    results: list[Result] = []
    for check in checks:
        if check.running:
            say(f"....  {check.name:<14}  running: {check.running}")
        try:
            result = check.run(ctx)
        except Exception as exc:  # noqa: BLE001 - a check that crashes is a failed check
            result = Result(
                check.name,
                FAIL,
                f"the check itself raised {type(exc).__name__}: {exc}",
                "this is a defect in scripts/verify_setup.py, not in the setup",
            )
        results.append(result)
        say(render(result))
    say("")
    say(summarise(results))
    return 0 if all(result.status != FAIL for result in results) else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="also run the test suite and the smoke pipeline, and index the smoke run's reports",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="where the datasets live (default: paths.data_root in configs/base.yaml, i.e. data/)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ctx = Context(
        project=ROOT,
        full=args.full,
        given_data_root=Path(args.data_root).expanduser().resolve() if args.data_root else None,
    )
    print(f"checking {ROOT.name} at {ROOT}")
    print(f"mode      {'full: the fast checks, the suite, the smoke run and the claim index' if args.full else 'fast: the checks that take seconds (--full adds the suite and the smoke run)'}")
    print("")
    return run(selected(args.full), ctx)


if __name__ == "__main__":
    raise SystemExit(main())
