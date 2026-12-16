#!/usr/bin/env python
"""Run the frozen grid on this machine, in one command.

    python run_grid.py

That is the whole thing. It runs the eight steps the paper's table and its figures need, in
order, and it is safe to run again after a crash: every step that can be resumed is resumed, and
the steps that cannot are cheap enough to repeat.

    1  the data       download (skipped when present), verify, convert the labels, hash every
                      image into data/manifest.json
    2  Stage 1        the data card, then the frozen detector on the raw test split: the baseline
                      table every restoration delta is subtracted from, measured on the split the
                      config names. Reconverts the tree first when it is not that split, and is
                      skipped by --skip-stage1. See RUN_STAGE1.md
    3  the probe      one training step per family, to report peak VRAM before an hour is spent
    4  the training   ae, vae and gan at seed 0, 100 epochs each, resuming an interrupted run
    5  the test       eval15, scored once per trained model
    6  the detection  yolo26s on the raw, gamma and CLAHE frames and on the frames restored by
                      the three families and the two published arms
    7  the statistics the paired tests, the intervals and the transfer coefficients
    8  the figures    the detection grid and the Stage 3 grid, each drawn into a run directory of
                      its own under outputs/runs, beside the numbers it describes

The four scripts that read what the grid measured - the capacity table, the minimum detectable
effect, the failure cases and the compute table - are not steps of ``main``: they read a finished
run instead of measuring, and two of them cannot be produced once the per-image chunks are gone.
``artifact_step`` is the one place their command line is written, so the notebook that runs them
and the README that documents them cannot drift from the code.

What it does not do, on purpose:

* It never measures the reference detector (yolo11s). The grid that was agreed is the primary
  detector only; the cross-check is deferred, and a second detector would double the most
  expensive step.
* It does not change the recipe. The config is ``configs/stage2_strong_stable.yaml``, the
  approved one, and the run refuses to start if that file's recipe fingerprint is not the
  approved value. If a family does not fit in the card's memory, that is a decision for the
  person running it, not something to fix quietly here.
* It does not fall back to the CPU. ``--device cuda`` is the default and a machine without a
  visible GPU stops at the first check with what to do about it.
* It draws the figures its own results produce, and only those. The Stage 1 baseline figures
  (``scripts/run_baseline.py``) and the latency figure (``scripts/benchmark_latency.py``) belong
  to measurement stages of their own: the baseline figures describe the native-size rows the
  paper does not compare against, and the latency table is machine specific. Running either here
  would add a second, differently scoped measurement to a grid that is already the paper's table.
  Training curves and the per-row detection figures are not missing: they are written by the
  training and Stage 3 steps themselves, inside the run directories those steps create.

* It does not read ``archive/``. The Stage 1 rows this run reports are the ones step 2 just
  measured, on the split the config names; the archived copy of 12 December is a record of a
  different split (2,563 frames, six of them duplicates of training images, where this config
  measures 2,557) and is never an input to anything here.

Every step is a subprocess of the project's own scripts, with this script's arguments, so the
commands are exactly the ones in the README and the notebook. Nothing is reimplemented here.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from src.constants import FAMILIES as _FAMILIES

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: The approved training recipe. The grid trains this and only this.
CONFIG = "configs/stage2_strong_stable.yaml"
#: From the one definition in src.constants; see the note there.
FAMILIES: tuple[str, ...] = _FAMILIES
SEED = 0
EPOCHS = 100
#: The primary detector. The reference detector is deferred: do not add yolo11s here.
DETECTORS: tuple[str, ...] = ("yolo26s",)
#: The two published external arms, both part of the frozen grid.
EXTERNAL: tuple[str, ...] = ("zero_dce", "retinexformer")
#: Working size every arm is measured at, from configs/stage3.yaml. Read from the config at
#: run time; this is only what the report expects to see.
RUNS = ROOT / "outputs" / "runs"

#: The share of the card's total memory above which the probe warns. A step that fits is not a
#: run that fits: the validation pass, allocator fragmentation over a hundred epochs and
#: whatever else the desktop holds all come on top of the one step the probe measures. On a
#: 6 GB laptop card with a browser open, 0.3-1 GB is already gone before torch starts.
HEADROOM_WARNING_SHARE = 0.85


# ---------------------------------------------------------------------------------------------
# console
# ---------------------------------------------------------------------------------------------
def say(message: str = "") -> None:
    """One line of progress, flushed so a redirected log shows it immediately."""
    print(message, flush=True)


def banner(number: str, title: str) -> None:
    say("")
    say("=" * 78)
    say(f"step {number}: {title}")
    say("=" * 78)


def clock(seconds: float) -> str:
    """A duration a tired person can read: 2 h 41 min, 17 min, 42 s."""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {seconds:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


class StepFailed(RuntimeError):
    """A step exited non-zero. Carries what to do next."""

    def __init__(self, step: str, code: int, advice: str):
        super().__init__(f"{step} exited with status {code}. {advice}")
        self.step = step
        self.code = code
        self.advice = advice


# ---------------------------------------------------------------------------------------------
# arguments and the configuration every child gets
# ---------------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help=(
            "where the datasets live (default: <project>/data, which is where "
            "scripts/download_data.py puts them). Point it at an existing tree to skip the "
            "download; the tree must already hold raw/lol and raw/exdark"
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="torch device for training and detection (default: cuda; the run refuses to fall back to the CPU)",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help=(
            "run on the CPU even though --device asked for something else. Off by default: a grid "
            "that quietly runs on the CPU takes about a day instead of a few hours, and that is the "
            "one failure this flag exists to make impossible to hit by accident"
        ),
    )
    parser.add_argument(
        "--allow-working-size-mismatch",
        action="store_true",
        help=(
            "start even when stage3.working_size disagrees with the size this split's own "
            "distribution points at. Off by default: the numbers and the reason are written to "
            "<runs root>/working_size_override.json when it is passed"
        ),
    )
    parser.add_argument(
        "--skip-stage1",
        action="store_true",
        help=(
            "leave out the Stage 1 step: no data card and no baseline. For a run that already has "
            "them, or a machine that cannot fetch the detector weights. A smoke run does not need "
            "it: Stage 1 runs on the synthetic tree like every other step"
        ),
    )
    parser.add_argument(
        "--no-probe",
        action="store_true",
        help="skip the one-step VRAM probe before training",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "prove the plumbing on a tiny synthetic tree with one epoch and two batches, on the CPU, "
            "under <data-root>/smoke. Every number it produces is meaningless; the run directories, "
            "the resume and the artifacts are what it proves"
        ),
    )
    return parser.parse_args(argv)


def data_root(args: argparse.Namespace) -> Path:
    """Where the datasets live.

    A smoke run gets its own root under the real one (``<data-root>/smoke``) so that four
    synthetic frames can never land in the tree the real grid's data gate counts: four extra
    ExDark images would make that count 7,367 and the gate would refuse a correct download.
    """
    base = Path(args.data_root).expanduser().resolve() if args.data_root is not None else (ROOT / "data")
    return base / "smoke" if args.smoke else base


def overrides(args: argparse.Namespace) -> list[str]:
    """Configuration overrides every child script is given, in one place."""
    items = [f"paths.data_root={data_root(args).as_posix()}", f"device={args.device}"]
    if args.smoke:
        # The same shrunk configuration scripts/dry_run_stage2.py uses, plus a Stage 3 that
        # measures two frames. Its outputs go under the smoke tree so a one-epoch run can
        # never sit in outputs/runs looking like a result.
        smoke_root = data_root(args)
        items += [
            f"outputs.root={(smoke_root / 'outputs').as_posix()}",
            "num_workers=0",
            "stage2.restoration.batch=2",
            "stage2.restoration.eval_batch=2",
            "stage2.restoration.data.patch_size=64",
            "stage2.restoration.data.val_count=2",
            'stage2.restoration.data.split_file=""',
            "stage2.restoration.preview_images=2",
            "stage2.restoration.loss.perceptual_pretrained=false",
            "stage2.restoration.eval_lpips=false",
            "stage3.chunk_images=1",
            # The baseline's own bootstrap, shrunk the way the rest of the smoke recipe is: 500
            # resamples per variant is a real measurement, and a smoke run is a plumbing check.
            "evaluation.bootstrap_iterations=25",
            "evaluation.strata_bootstrap_iterations=10",
            # The committed exclusion list names ten frames of the real ExDark download. A
            # synthetic tree holds none of them, and src/data/exclusions.py refuses a list
            # whose frames are not in the split rather than applying the half it recognises,
            # so the smoke run names no list at all: its four frames have no duplicates.
            'data.exdark.exclusions_file=""',
        ]
    return items


def override_flags(args: argparse.Namespace) -> list[str]:
    flags: list[str] = []
    for item in overrides(args):
        flags += ["--override", item]
    return flags


def runs_root(args: argparse.Namespace) -> Path:
    """Where the children write their run directories, read from the same config they read."""
    from src.config import load_config

    cfg = load_config(ROOT / "configs" / "stage1.yaml", overrides(args))
    return Path(cfg.outputs.runs_root)


def child(script: str, argv: list[str], *, args: argparse.Namespace, step: str) -> int:
    """Run one of the project's scripts as a child process, with its output going to ours."""
    command = [sys.executable, str(ROOT / "scripts" / script), *argv]
    say(f"$ python scripts/{script} {' '.join(argv)}")
    started = time.time()
    code = subprocess.call(command, cwd=str(ROOT))
    say(f"-> {script} exited {code} after {clock(time.time() - started)}")
    return code


# ---------------------------------------------------------------------------------------------
# step 0: the gate
# ---------------------------------------------------------------------------------------------
def gate(args: argparse.Namespace) -> str:
    """Refuse to start on the wrong device or the wrong recipe."""
    banner("0", "the machine and the recipe")
    import torch

    from src.preflight import APPROVED_RECIPE_FINGERPRINT, expected_recipe_check
    from src.runtime import environment_metadata, resolve_device

    metadata = environment_metadata()
    packages = metadata["packages"]
    say(f"python      {metadata['python']} on {metadata['platform']}")
    say(f"torch       {packages.get('torch')}   (CUDA build: {torch.version.cuda})")
    say(f"ultralytics {packages.get('ultralytics')}")

    # resolve_device raises when CUDA was asked for and PyTorch cannot see a GPU. That is the
    # guard: there is no code path here that turns "cuda" into "cpu" without saying so.
    try:
        device = resolve_device(args.device)
    except RuntimeError as exc:
        raise StepFailed(
            "step 0 (device)",
            2,
            "PyTorch cannot see the GPU you asked for. Run `python scripts/check_gpu.py`, and if "
            "torch is the CPU build reinstall it from the CUDA index (README step 2). To run "
            "without a GPU deliberately, pass --device cpu --allow-cpu, and expect it to take "
            "about a day instead of a few hours.",
        ) from exc

    if device.type != "cuda" and not args.allow_cpu:
        raise StepFailed(
            "step 0 (device)",
            2,
            f"the run resolved to {device.type}, and this grid is meant to train on the GPU. "
            "Nothing was started. If the CPU is really what you want, pass --allow-cpu and the "
            "run will use it; otherwise fix the GPU first with `python scripts/check_gpu.py`.",
        )

    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        free, total = torch.cuda.mem_get_info(device)
        say(
            f"device      {device} {properties.name}, {properties.total_memory / 1024 ** 3:.1f} GB VRAM "
            f"({free / 1024 ** 3:.1f} GB free right now)"
        )
    else:
        say(f"device      {device}  ** the CPU, because --allow-cpu was passed **")

    ok, detail, fix = expected_recipe_check(ROOT, CONFIG)
    say(f"recipe      {detail}")
    if not ok:
        raise StepFailed("step 0 (recipe)", 2, fix)

    from src.config import load_config, recipe_fingerprint

    fingerprint = recipe_fingerprint(load_config(ROOT / CONFIG, overrides(args)))
    if args.smoke:
        say(
            f"effective   {fingerprint[:16]}...  (the smoke run shrinks the recipe: patch 64, batch 2, "
            "so its runs are a different recipe and can never be mistaken for grid results)"
        )
    elif fingerprint != APPROVED_RECIPE_FINGERPRINT:
        raise StepFailed(
            "step 0 (recipe)",
            2,
            f"the recipe these overrides produce hashes to {fingerprint[:12]}..., not the approved "
            f"{APPROVED_RECIPE_FINGERPRINT[:12]}.... Something is overriding the training recipe; "
            "nothing was started. The approved recipe is the comparison and it is not edited to fit "
            "a machine.",
        )
    else:
        say(f"fingerprint {fingerprint[:16]}...  (the approved recipe, amp off)")
    say(f"data root   {data_root(args)}")
    say(f"runs go to  {runs_root(args)}")
    _check_working_size(args)
    return str(device)


def _check_working_size(args: argparse.Namespace) -> None:
    """Refuse a working size the split's own distribution does not support.

    The Colab preflight has checked this for a while and this grid did not, so a run started
    from here could measure at a size the split does not support while the notebook route
    refused. The rule and the clamp live in :mod:`src.preflight` so both routes use one
    definition of the recommended size.

    A mismatch can be passed with ``--allow-working-size-mismatch``: the run starts and the
    two numbers and the reason are written beside the runs, so the gate protects by default
    without being a dead end on a machine whose data is not the data the rule was written
    against.

    Raises:
        StepFailed: when the configured size disagrees with the recommendation and the flag
            was not given.
    """
    from src.config import load_config
    from src.preflight import dimension_histogram, exdark_images_root, recommended_working_size

    cfg = load_config(ROOT / CONFIG, overrides(args))
    raw = Path(cfg.paths.exdark_raw)
    configured = int(cfg.stage3.working_size)
    if not raw.is_dir():
        say(f"working size {configured} px  (not checked: no raw ExDark tree)")
        return
    histogram = dimension_histogram(exdark_images_root(raw))
    recommended = recommended_working_size(histogram)
    if not histogram or not recommended:
        say(f"working size {configured} px  (no frames to compare it against)")
        return
    longest = max(max(width, height) for width, height in histogram)
    problem = ""
    if configured > 2048:
        problem = (
            f"stage3.working_size is {configured} px, above the 2048 clamp: a frame that large "
            "has an area above stage3.max_restore_pixels, so the restore path would tile again"
        )
    elif configured == 0:
        problem = (
            f"stage3.working_size is 0 (native), but the split has frames up to {longest} px and "
            f"its own distribution points at {recommended} px"
        )
    elif configured != recommended:
        problem = (
            f"stage3.working_size is {configured} px but this split's own distribution points at "
            f"{recommended} px (modal long side, rounded up to a multiple of 32, clamped to "
            "[640, 2048])"
        )
    if not problem:
        say(f"working size {configured} px  (the size this split's distribution points at)")
        return
    if getattr(args, "allow_working_size_mismatch", False):
        record = {
            "configured_px": configured,
            "recommended_px": recommended,
            "longest_source_side_px": int(longest),
            "frames": int(sum(histogram.values())),
            "flag": "--allow-working-size-mismatch",
            "reason": problem,
        }
        path = runs_root(args) / "working_size_override.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        say(f"working size {configured} px  ** MISMATCH ALLOWED, recorded in {path} **")
        say(f"             {problem}")
        return
    raise StepFailed(
        "step 0 (working size)",
        2,
        f"{problem}. Nothing was started. Set stage3.working_size to {recommended} px in "
        "configs/stage3.yaml, or pass --allow-working-size-mismatch to start anyway, which "
        "records the mismatch and its reason beside the runs and continues.",
    )


# ---------------------------------------------------------------------------------------------
# step 1: the data
# ---------------------------------------------------------------------------------------------
def build_smoke_tree(root: Path) -> Path:
    """A miniature ExDark and LOL tree, for the smoke run only.

    The layout is the mirror's: ``JPEGImages/IMGS`` with the frames, ``train.json`` and
    ``test.json`` with COCO boxes, and ``imageclasslist.txt`` with the split column. Four
    frames, one box each, all dark. The numbers from them mean nothing; the paths, the counts
    and the conversion are what this proves.
    """
    import numpy as np
    from PIL import Image

    from src.data.synthetic import build_synthetic_lol

    root = Path(root)
    raw_lol = root / "raw" / "lol" / "lol_dataset"
    if not (raw_lol / "our485" / "low").is_dir():
        build_synthetic_lol(raw_lol, train_pairs=8, val_pairs=3, size=(96, 64))
        say(f"synthetic LOL tree: {raw_lol} (8 train pairs, 3 test pairs)")

    exdark = root / "raw" / "exdark"
    images = exdark / "JPEGImages" / "IMGS"
    if not images.is_dir():
        images.mkdir(parents=True, exist_ok=True)
        plan = [
            ("smoke_0001.jpg", 1, 11),  # split column 1 = train
            ("smoke_0002.jpg", 1, 6),
            ("smoke_0003.jpg", 3, 11),  # split column 3 = test
            ("smoke_0004.jpg", 3, 6),
        ]
        categories = [
            {"id": number - 1, "name": name.capitalize(), "supercategory": "mark"}
            for number, name in enumerate(
                (
                    "bicycle", "boat", "bottle", "bus", "car", "cat",
                    "chair", "cup", "dog", "motorbike", "people", "table",
                ),
                start=1,
            )
        ]
        splits: dict[int, dict[str, list]] = {
            1: {"images": [], "annotations": []},
            3: {"images": [], "annotations": []},
        }
        classlist = ["Name | Class | Light | In/Out | Train/Val/Test"]
        for index, (name, split, class_number) in enumerate(plan):
            rng = np.random.default_rng(index)
            frame = rng.integers(20, 60, size=(64, 96, 3), dtype=np.uint8)
            Image.fromarray(frame).save(images / name)
            splits[split]["images"].append(
                {"file_name": name, "id": index, "width": 96, "height": 64}
            )
            splits[split]["annotations"].append(
                {
                    "id": index,
                    "image_id": index,
                    "category_id": class_number - 1,
                    "bbox": [16.0, 12.0, 40.0, 32.0],
                    "area": 1280.0,
                    "iscrowd": 0,
                }
            )
            classlist.append(f"{name} {class_number} 2 2 {split}")
        for split, target in ((1, "train"), (3, "test")):
            (exdark / "JPEGImages" / f"{target}.json").write_text(
                json.dumps({"categories": categories, **splits[split]}), encoding="utf-8"
            )
        (exdark / "imageclasslist.txt").write_text("\n".join(classlist) + "\n", encoding="utf-8")
        say(f"synthetic ExDark tree: {exdark} (4 frames, 2 of them in the test split)")
    return root


def data_step(args: argparse.Namespace) -> None:
    banner("1", "the data")
    if args.smoke:
        build_smoke_tree(data_root(args))
        say("the official-totals gate is skipped in a smoke run: the tree is synthetic, so its "
            "counts are not ExDark's")
    else:
        code = child("download_data.py", override_flags(args), args=args, step="download")
        if code != 0:
            raise StepFailed(
                "the download",
                code,
                "It resumes: run the same command again. If it keeps failing, the log above "
                "names the mirror that failed; a partial download is not lost.",
            )
        code = child("verify_data.py", override_flags(args), args=args, step="verify")
        if code != 0:
            raise StepFailed(
                "the data check",
                code,
                "The data does not match the published ExDark totals or the LOL pair counts, and "
                "nothing below this point would be comparable with a published number. Read the "
                "failed check it printed. Do not pass --no-official-totals to get past it.",
            )
    code = child("convert_labels.py", override_flags(args), args=args, step="convert")
    if code != 0:
        raise StepFailed(
            "the label conversion",
            code,
            "The label conversion failed; the error it printed is the last thing above this "
            "banner. A bad box is named there with its image, and a folder the run cannot write "
            "to is named there too, which is what a read-only outputs/ looks like.",
        )
    code = child("make_manifest.py", override_flags(args), args=args, step="manifest")
    if code != 0:
        raise StepFailed(
            "the data manifest",
            code,
            "The manifest is the SHA-256 of every downloaded image, and it is what lets a run "
            "name the exact files behind its numbers. It reads the tree and changes nothing, so "
            "running the same command again is safe.",
        )


# ---------------------------------------------------------------------------------------------
# step 2: Stage 1 - the data card and the frozen-detector baseline
# ---------------------------------------------------------------------------------------------
def stage1_membership(args: argparse.Namespace) -> dict | None:
    """How the converted tree differs from the split the config names, or ``None``.

    ``None`` means the membership cannot be re-derived here: the raw ExDark split list is not on
    disk, which is a fixture state rather than a run state (``scripts/download_data.py`` puts it
    there). Everything downstream then trusts the converted tree, which is what the evaluator
    itself says in that case.
    """
    from src.config import load_config
    from src.evaluate import converted_membership, membership_difference

    cfg = load_config(ROOT / CONFIG, overrides(args))
    split = str(cfg.baseline.split)
    return membership_difference(cfg, split, converted_membership(cfg, split))


def reconvert_if_stale(args: argparse.Namespace) -> None:
    """Rebuild the converted tree when it is not the membership the config's split names.

    The tree under ``paths.exdark_coco`` is derived: ``scripts/convert_labels.py`` applies the
    committed exclusions once, and nothing downstream re-reads the official split list. An
    exclusion added after that conversion leaves the dropped frame in the tree, and a baseline
    that scores it reports a number the exclusion exists to keep out - the archived 12 December
    baseline was measured on 2,563 frames for exactly that reason, where this config's split is
    2,557. The evaluator refuses such a tree, and a refusal in the middle of the grid leaves a
    person with a stale tree and a message telling them to run a script by hand. So the step
    rebuilds it here and says what it is doing, and a tree that still disagrees afterwards is a
    failure rather than something to score.

    Raises:
        StepFailed: when the reconversion fails, or the tree still disagrees afterwards.
    """
    difference = stage1_membership(args)
    if difference is None:
        say("the converted tree's membership was not re-derived: no raw ExDark split list is on disk")
        return
    if difference["matches"]:
        say(f"the converted tree holds exactly the {difference['expected']} frames this split names")
        return
    say("")
    say(
        f"the converted tree is not this split: {len(difference['extra'])} frame(s) in it are not "
        f"members (for example {difference['extra'][:3]}) and {len(difference['missing'])} "
        f"member(s) are missing from it (for example {difference['missing'][:3]})."
    )
    say(
        "reconverting, because a baseline scored on frames the split does not name is a number "
        "the exclusions exist to keep out"
    )
    code = child("convert_labels.py", ["--force", *override_flags(args)], args=args, step="reconvert")
    if code != 0:
        raise StepFailed(
            "the reconversion",
            code,
            "The converted tree was stale and could not be rebuilt, so there is nothing to score. "
            "The error above names the image or the folder it failed on; a folder the run cannot "
            "write to is what a read-only outputs/ looks like.",
        )
    code = child("make_manifest.py", override_flags(args), args=args, step="manifest")
    if code != 0:
        raise StepFailed(
            "the data manifest",
            code,
            "The manifest is the sha256 of every image and has to describe the tree that was just "
            "rebuilt. It reads the tree and changes nothing, so running this command again is safe.",
        )
    difference = stage1_membership(args)
    if difference is None or not difference["matches"]:
        raise StepFailed(
            "the reconversion",
            1,
            "It exited 0 but the converted tree still is not this split's membership. Do not score "
            "anything until this is understood: the split list, the exclusion file and the "
            "conversion report are the three things to compare.",
        )
    say(f"the rebuilt tree holds exactly the {difference['expected']} frames this split names")


def stage1_step(args: argparse.Namespace) -> Path:
    """The data card, then the frozen detector on the raw test split: the Stage 1 table.

    This is the one stage of the paper's table that used to live outside the pipeline, as a
    manual ``scripts/run_baseline.py`` after the grid. The consequence was a baseline measured on
    whatever tree happened to be on disk - the archived rows are 2,563 frames where this config's
    split is 2,557 - beside a detection table measured on the split the code names. So the step
    is here: the tree is checked and rebuilt if it is stale, the data card describes the dataset
    the baseline is scored on, and the baseline rows land in a run directory of their own with
    the commit, the dirty flag and the config hash in its metadata.

    The chain this step sits at the end of is step 1's - download with the md5 check the config
    pins, verify, convert, manifest - plus the detector weights, which ``src/evaluate.py``
    resolves through ``src.external.DETECTOR_WEIGHTS`` and checks against the published size and
    sha256 before loading. Nothing in the chain needs a person: there is no licence click, and
    RUN_STAGE1.md says so with the one exception it has (a machine that cannot reach the mirrors
    needs the archives fetched by hand, and then the same command runs).

    Returns:
        The baseline run directory this step wrote.
    """
    banner("2", "Stage 1: the data card, then the frozen detector on the raw test split")
    runs = runs_root(args)
    reconvert_if_stale(args)

    if args.smoke:
        say("")
        say(
            "the data card is skipped in a smoke run: it describes the whole dataset, and four "
            "synthetic frames would be a figure of noise. The baseline below still runs, on the "
            "same four frames, so the step's plumbing is exercised"
        )
    else:
        draw_step(
            args,
            runs,
            "make_data_card.py",
            [],
            suffix="_datacard",
            name="the data card",
            advice=(
                "The data card only reads the converted dataset and writes a new run directory, so "
                "nothing measured is lost. The log names the image or the file it could not read; "
                "the tree it reads is the one scripts/convert_labels.py produced in step 1, and "
                "running the same command again is safe."
            ),
        )

    say("")
    before = _run_names(runs)
    argv = list(override_flags(args))
    if args.smoke:
        # One detector and no cross-check: the cross-check compares two evaluators on the same
        # detections, and on four synthetic frames both score zero, which proves nothing. The
        # twelve-class cross-check has its own test over real images.
        argv += ["--models", *DETECTORS, "--no-cross-check"]
    code = child("run_baseline.py", argv, args=args, step="baseline")
    if code != 0:
        raise StepFailed(
            "the Stage 1 baseline",
            code,
            "Nothing that was written is lost: the run directory keeps its log and its config. "
            "The error above is the last thing in it - a missing split is what a download that "
            "never finished looks like, and a CUDA error is the device, which this step takes "
            "from the grid's own --device.",
        )
    run_dir = _newest_run(runs, before, "_baseline")
    if run_dir is None or not (run_dir / "results.json").is_file():
        raise StepFailed(
            "the Stage 1 baseline",
            1,
            "it exited 0 but wrote no run directory holding a results.json, which should be "
            "impossible. Do not put a baseline number in the paper until this is understood.",
        )
    say("")
    say(f"the Stage 1 table this run measured: {run_dir}")
    for name in ("summary.md", "results.csv", "results.json"):
        path = run_dir / name
        if path.is_file():
            say(f"   {path}")
    say(
        "these rows come from the run above, not from archive/: the archived copy is a record of "
        "12 December, measured on a different split"
    )
    return run_dir


# ---------------------------------------------------------------------------------------------
# step 3: the VRAM probe
# ---------------------------------------------------------------------------------------------
def headroom_warning(family: str, peak: float, total: float) -> str | None:
    """What to say when a probe that fits is nonetheless close to the card's total.

    The probe's refusal is an out-of-memory error, which is the only honest hard gate: a step
    that fits is a fact. A step that fits at 90 percent of a 6 GB card is not the same as a run
    that fits, because the validation pass at native resolution, the allocator's fragmentation
    over a hundred epochs and the Windows desktop's own use of the card all come after it. This
    is a warning and not a refusal, so a machine that will simply be slow is not stopped.

    Args:
        family: Which arm the probe measured.
        peak: The peak the one-step probe measured, in bytes.
        total: The card's total memory, in bytes.

    Returns:
        The sentence to print, or ``None`` when there is comfortable room.
    """
    if not total or not peak:
        return None
    share = float(peak) / float(total)
    if share < HEADROOM_WARNING_SHARE:
        return None
    return (
        f"  {family:<4} this is {share * 100:.0f} % of the card, which is tight: the validation "
        "pass, fragmentation over a hundred epochs and anything else using the GPU all come on "
        "top of it. Close other GPU users (a browser with hardware acceleration counts) before "
        "training. The batch size is part of the approved recipe and is not changed here."
    )


def probe_step(args: argparse.Namespace) -> None:
    """One real training step per family, reporting the peak VRAM it needed.

    This is the only honest way to answer "does it fit" on a machine nobody has measured: the
    project has no recorded VRAM figure for training, so it is measured here, before an hour of
    training is spent discovering it. The probe runs the same generator, objective and
    discriminator the trainer builds, at the configured batch and patch size, for one step.

    A probe that cannot run is reported and does not stop the grid; a probe that runs and needs
    more memory than the card has does stop it, because that is the failure this step exists to
    catch before the training starts.
    """
    banner("3", "one step per family, to measure peak VRAM")
    import torch

    from src.config import load_config
    from src.losses import RestorationObjective
    from src.models import build_discriminator, build_restorer

    cfg = load_config(ROOT / CONFIG, overrides(args))
    restoration = cfg.stage2.restoration
    batch = int(restoration.batch)
    patch = int(restoration.data.patch_size)
    device = torch.device(args.device if not args.smoke else "cpu")
    if device.type == "cuda":
        torch.cuda.init()

    say(f"batch {batch}, patch {patch}x{patch}, fp32, one forward and one backward per family")
    total_vram = (
        torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0
    )
    measured: dict[str, float] = {}
    for family in FAMILIES:
        try:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            model = build_restorer(
                family, channels=restoration.channels, attention=restoration.attention
            ).to(device)
            objective = RestorationObjective(
                family,
                l1=restoration.loss.l1,
                ssim=restoration.loss.ssim,
                beta_kl=restoration.loss.beta_kl,
                perceptual=restoration.loss.perceptual,
                adversarial=restoration.loss.adversarial,
                perceptual_pretrained=restoration.loss.perceptual_pretrained,
                perceptual_layers=restoration.loss.perceptual_layers,
            )
            optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4)
            discriminator = None
            disc_optimiser = None
            if family == "gan":
                discriminator = build_discriminator(
                    channels=restoration.discriminator.channels,
                    layers=restoration.discriminator.layers,
                ).to(device)
                disc_optimiser = torch.optim.AdamW(discriminator.parameters(), lr=1e-4)
            low = torch.rand(batch, 3, patch, patch, device=device)
            high = torch.rand(batch, 3, patch, patch, device=device)
            output = model(low)
            score = discriminator(low, output.restored) if discriminator is not None else None
            breakdown = objective(output, high, fake_score=score)
            optimiser.zero_grad(set_to_none=True)
            if disc_optimiser is not None:
                disc_optimiser.zero_grad(set_to_none=True)
            breakdown.total.backward()
            optimiser.step()
            if disc_optimiser is not None:
                disc_optimiser.step()
            if device.type == "cuda":
                peak = torch.cuda.max_memory_allocated(device)
            else:
                peak = 0.0
            parameters = sum(p.numel() for p in model.parameters())
            measured[family] = peak
            if device.type == "cuda":
                share = peak / total_vram if total_vram else 0.0
                say(
                    f"  {family:<4} {parameters / 1e6:.2f} M parameters   peak {peak / 1024 ** 3:.2f} GB "
                    f"of {total_vram / 1024 ** 3:.1f} GB ({share * 100:.0f} %)"
                )
                warning = headroom_warning(family, peak, total_vram)
                if warning:
                    say(warning)
            else:
                say(f"  {family:<4} {parameters / 1e6:.2f} M parameters   peak VRAM not measurable on the CPU")
            del model, objective, optimiser, discriminator, disc_optimiser
            del low, high, output, score, breakdown
        except RuntimeError as exc:
            message = str(exc)
            if "out of memory" in message.lower():
                raise StepFailed(
                    f"the VRAM probe ({family})",
                    3,
                    f"{family} does not fit: batch {batch} at {patch}x{patch} ran out of memory. "
                    "Nothing was trained and nothing was changed. The batch size is part of the "
                    "approved recipe, so changing it here would make this family's numbers "
                    "incomparable with the others - that decision belongs to you, not to this "
                    "script. Close other GPU users and try again; if it still does not fit, the "
                    "smallest honest change is to train that one family on a bigger card or a "
                    "Colab T4 and bring the run directory back.",
                ) from exc
            say(f"  {family:<4} the probe could not run ({type(exc).__name__}: {message[:160]})")
            say("       continuing: the training step below reports the same problem if it is real")
        except Exception as exc:  # noqa: BLE001 - a probe must never be what stops the grid
            say(f"  {family:<4} the probe could not run ({type(exc).__name__}: {str(exc)[:160]})")
            say("       continuing: the training step below reports the same problem if it is real")

    if device.type == "cuda" and measured:
        worst = max(measured, key=measured.get)
        say("")
        say(
            f"the largest of the three is {worst} at {measured[worst] / 1024 ** 3:.2f} GB. "
            "The validation pass adds its own peak; it runs in inference mode at the frames' "
            "native 600x400, so it is not usually the larger of the two."
        )


# ---------------------------------------------------------------------------------------------
# step 4: the training
# ---------------------------------------------------------------------------------------------
def _summary(run_dir: Path) -> dict:
    path = Path(run_dir) / "results.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def completed_training_run(runs: Path, family: str, recipe: str, epochs: int) -> Path | None:
    """The finished run of this family, seed and recipe that actually trained the budget.

    A run that completed one epoch is a finished run by the project's own marker, and the smoke
    run writes one. Treating it as "already trained" would skip the real 100 epochs, so the
    recorded budget is compared with the budget this grid asks for: identity, not shape.
    """
    from src.runs import finished_runs

    best: Path | None = None
    for path in finished_runs(runs, pattern=f"*_stage2-{family}", family=family, seed=SEED, recipe=recipe):
        payload = _summary(path)
        if not payload.get("budget_completed", False):
            continue
        if int(payload.get("budget_epochs") or 0) < epochs:
            continue
        best = path
    return best


def resumable_run(runs: Path, family: str, recipe: str) -> Path | None:
    """The newest interrupted run of this family and recipe that has a checkpoint to continue."""
    from src.baseline_restore import run_recipe
    from src.runs import partial_runs

    candidates = [
        path
        for path in sorted(partial_runs(runs, pattern=f"*_stage2-{family}"))
        if (path / "last.pt").is_file() and run_recipe(path) == recipe
    ]
    return candidates[-1] if candidates else None


def training_step(args: argparse.Namespace) -> None:
    banner("4", "training ae, vae and gan at seed 0")
    from src.config import load_config, recipe_fingerprint
    from src.preflight import expected_recipe_check

    ok, detail, fix = expected_recipe_check(ROOT, CONFIG)
    if not ok:
        # `detail` names what actually differs - the fingerprints and the three settings that
        # moved - and it used to be dropped, so a refusal said what to do without saying what
        # was wrong.
        raise StepFailed("step 4 (recipe)", 2, f"{detail}. {fix}")
    recipe = recipe_fingerprint(load_config(ROOT / CONFIG, overrides(args)))
    epochs = 1 if args.smoke else EPOCHS
    runs = runs_root(args)
    say(f"recipe {recipe[:16]}..., {epochs} epoch(s) per family, seed {SEED}")
    say(f"runs under {runs}")
    say("")
    total_started = time.time()
    for family in FAMILIES:
        done = completed_training_run(runs, family, recipe, epochs)
        if done is not None:
            say(f"{family}: already trained ({done.name}); not training it again")
            continue
        argv = [
            "--config", CONFIG,
            "--family", family,
            "--seed", str(SEED),
            "--epochs", str(epochs),
            *override_flags(args),
        ]
        if args.smoke:
            argv += ["--limit-batches", "2", "--limit-val-batches", "1"]
        resume = resumable_run(runs, family, recipe)
        if resume is not None:
            argv += ["--resume", str(resume / "last.pt")]
            say(f"{family}: continuing the interrupted run {resume.name} from its last.pt "
                "(the trainer checks that checkpoint's recipe and seed itself)")
        say("")
        started = time.time()
        code = child("train_restoration.py", argv, args=args, step="train")
        elapsed = time.time() - started
        if code != 0:
            raise StepFailed(
                f"training {family}",
                code,
                "Nothing that was written is lost: the run directory keeps its checkpoints and "
                "history, and this command continues from the last epoch it reached. Read the "
                "last lines of the log first - a divergence guard firing is a finding, not a crash.",
            )
        say(f"-> {family} took {clock(elapsed)}")
        newest = completed_training_run(runs, family, recipe, epochs)
        if newest is not None:
            rows = _history_rows(newest)
            if rows:
                mean_epoch = sum(float(row.get("seconds") or 0) for row in rows) / len(rows)
                say(
                    f"   {len(rows)} epoch(s), mean {mean_epoch:.1f} s per epoch, "
                    f"peak validation PSNR {max(float(row.get('val_psnr') or 0) for row in rows):.2f} dB, "
                    f"final {float(rows[-1].get('val_psnr') or 0):.2f} dB"
                )
    say("")
    say(f"training finished in {clock(time.time() - total_started)}")


def _history_rows(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "history.json"
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [row for row in payload if isinstance(row, dict)] if isinstance(payload, list) else []


# ---------------------------------------------------------------------------------------------
# step 5: the test number
# ---------------------------------------------------------------------------------------------
def test_step(args: argparse.Namespace) -> None:
    banner("4", "eval15, once per trained model")
    argv = override_flags(args)
    if args.smoke:
        argv += ["--no-lpips"]
    code = child("evaluate_stage2.py", argv, args=args, step="eval15")
    if code != 0:
        raise StepFailed(
            "the eval15 pass",
            code,
            "This scores the test split, which training never reads. It is cheap to re-run.",
        )


# ---------------------------------------------------------------------------------------------
# step 6: the detection grid
# ---------------------------------------------------------------------------------------------
def missing_caches(stage3_run: Path) -> list[str]:
    """The rows of a Stage 3 run whose per-image records are not on disk any more.

    A run whose ``results.csv`` is complete but whose chunks are gone is not a run Stage 4 can
    analyse: it stops with status 2 and names these rows. Checking here means step 5 measures
    them again instead of handing step 6 a run that cannot be analysed.
    """
    index = Path(stage3_run) / "per_image.json"
    if not index.is_file():
        return ["per_image.json (the run has no per-image index)"]
    try:
        rows = json.loads(index.read_text(encoding="utf-8")).get("rows") or []
    except (OSError, ValueError):
        return ["per_image.json (unreadable)"]
    missing: list[str] = []
    for row in rows:
        cache = Path(str(row.get("cache") or ""))
        if not cache.is_dir() or not any(cache.glob("chunk_*.npz")):
            missing.append(str(row.get("preprocessing") or cache))
    return missing


def complete_stage3_run(runs: Path) -> Path | None:
    """A Stage 3 run that already holds every arm of the grid, newest last.

    Reusing it matters: the two published arms cache their per-image records inside the Stage 3
    run directory, so a second Stage 3 pass would restore and detect 2,557 frames twice over.
    A run whose rows are all there but whose per-image records are not is not reusable: Stage 4
    refuses it, so that row has to be measured again.
    """
    from src.runs import classify, FINISHED

    wanted = set(FAMILIES) | set(EXTERNAL)
    for path in sorted(Path(runs).glob("*_stage3")):
        if not path.is_dir() or classify(path) != FINISHED:
            continue
        labels = _row_labels(path / "results.csv")
        families = {label.split("(")[0].strip() for label in labels}
        if not wanted <= families:
            continue
        if not _baseline_rows(path / "baseline_reproduction.csv"):
            continue
        gone = missing_caches(path)
        if gone:
            say("")
            say(
                f"{path.name} has every row but not every row's per-image records; missing: "
                f"{', '.join(gone)}. It cannot be analysed, so it is not reused."
            )
            continue
        return path
    return None


def _row_labels(path: Path) -> list[str]:
    """The distinct row labels in a results.csv, one per measured row (not per class)."""
    if not Path(path).is_file():
        return []
    labels: list[str] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("level") or "").lower() == "class":
                continue
            label = str(row.get("preprocessing") or row.get("label") or "").strip()
            if label and label not in labels:
                labels.append(label)
    return labels


def _baseline_rows(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle)]


def checkpoint_dirs(args: argparse.Namespace) -> list[Path]:
    """The finished Stage 2 run directory of each family, as this grid measured them."""
    from src.config import load_config, recipe_fingerprint

    runs = runs_root(args)
    recipe = recipe_fingerprint(load_config(ROOT / CONFIG, overrides(args)))
    epochs = 1 if args.smoke else EPOCHS
    checkpoints: list[Path] = []
    for family in FAMILIES:
        run = completed_training_run(runs, family, recipe, epochs)
        if run is None:
            raise StepFailed(
                "the checkpoints",
                2,
                f"there is no finished {family} run of the approved recipe under {runs}. Step 3 "
                "should have produced one; run this command again and it will train it.",
            )
        checkpoints.append(run)
    return checkpoints


def stage3_step(args: argparse.Namespace) -> Path:
    banner("6", "the detector on raw, gamma, CLAHE and restored frames")
    runs = runs_root(args)
    checkpoints = checkpoint_dirs(args)
    say("checkpoints:")
    for path in checkpoints:
        say(f"  {path.name}")

    existing = complete_stage3_run(runs)
    if existing is not None:
        say("")
        say(f"a complete Stage 3 run is already here: {existing}")
        say("reusing it, because re-measuring would restore and detect every frame again for both "
            "published arms")
        return existing

    argv = [
        "--models", *DETECTORS,
        "--external", *EXTERNAL,
        "--checkpoints", *[str(path) for path in checkpoints],
        *override_flags(args),
    ]
    if args.smoke:
        argv += ["--limit", "2", "--no-cross-check"]
    code = child("run_stage3.py", argv, args=args, step="stage3")
    if code != 0:
        raise StepFailed(
            "the Stage 3 measurement",
            code,
            "Its per-image chunks are cached beside each checkpoint and inside the Stage 3 run "
            "directory, so running this command again continues where it stopped instead of "
            "starting over.",
        )
    from src.runs import classify, FINISHED

    finished = [
        path
        for path in sorted(runs.glob("*_stage3"))
        if path.is_dir() and classify(path) == FINISHED
    ]
    if not finished:
        raise StepFailed(
            "the Stage 3 measurement",
            1,
            "it exited 0 but wrote no finished Stage 3 run directory, which should be impossible. "
            "Do not analyse anything until this is understood.",
        )
    return finished[-1]


# ---------------------------------------------------------------------------------------------
# step 7: the statistics
# ---------------------------------------------------------------------------------------------
def stats_step(args: argparse.Namespace, stage3_run: Path) -> None:
    banner("7", "the paired statistics")
    say(f"analysing {stage3_run}")
    # No --allow-missing-caches here on purpose. A row whose per-image records are gone cannot
    # enter a paired test, and the project now stops rather than quietly dropping it from every
    # table; suppressing that would hide a missing arm behind a report that still looks whole.
    argv = ["--stage3-run", str(stage3_run), *override_flags(args)]
    if args.smoke:
        argv += ["--iterations", "50"]
    code = child("run_stats.py", argv, args=args, step="stats")
    if code == 2:
        raise StepFailed(
            "the statistics",
            code,
            "It stopped because at least one row's per-image records are missing, and it named "
            "which in the log above. That row would have disappeared from every table. Run the "
            "same command again: step 5 sees the missing records and measures those rows again. "
            "Do not pass --allow-missing-caches to get past it.",
        )
    if code != 0:
        raise StepFailed(
            "the statistics",
            code,
            "It reads only the Stage 3 run's own records, so it is cheap to re-run once the "
            "message above is understood.",
        )


# ---------------------------------------------------------------------------------------------
# step 8: the figures
# ---------------------------------------------------------------------------------------------
def _run_names(runs: Path) -> set[str]:
    """The run directories that are already there, so a step's own directory can be told apart."""
    return {path.name for path in runs.iterdir() if path.is_dir()} if runs.is_dir() else set()


def _newest_run(runs: Path, before: set[str], suffix: str) -> Path | None:
    """The run directory a figure step just wrote: new since ``before``, ending in ``suffix``."""
    if not runs.is_dir():
        return None
    fresh = [
        path
        for path in runs.iterdir()
        if path.is_dir() and path.name not in before and path.name.endswith(suffix)
    ]
    return sorted(fresh)[-1] if fresh else None


def _figure_paths(run_dir: Path | None) -> list[Path]:
    """Every figure under one run directory, wherever inside it the script put them."""
    if run_dir is None:
        return []
    return sorted(Path(run_dir).glob("**/fig_*.png"))


def measured_checkpoints(stage3_run: Path) -> list[Path]:
    """The Stage 2 run directories whose rows the Stage 3 run actually measured.

    Read from the Stage 3 run's own per-image index rather than from the runs tree: a column of
    the Stage 3 grid has to be a checkpoint whose row the statistics just analysed, and a newer
    run the grid did not measure must never become a column. Each restoration row's per-image
    cache lives inside the run it came from (``<stage2-run>/stage3/<detector>__<checkpoint>``),
    so the row names its own directory. A row whose cache is not inside a Stage 2 run - the two
    published arms keep theirs in the Stage 3 run - is not a column of this figure.
    """
    index = Path(stage3_run) / "per_image.json"
    if not index.is_file():
        return []
    try:
        rows = json.loads(index.read_text(encoding="utf-8")).get("rows") or []
    except (OSError, ValueError):
        return []
    found: dict[str, Path] = {}
    for row in rows:
        if str(row.get("kind") or "") != "restoration":
            continue
        cache = Path(str(row.get("cache") or ""))
        if not cache.name:
            continue
        run = cache.parent.parent
        if not (run / "results.json").is_file():
            continue
        found[run.name] = run
    return [found[name] for name in sorted(found)]


def draw_step(
    args: argparse.Namespace,
    runs: Path,
    script: str,
    argv: list[str],
    *,
    suffix: str,
    name: str,
    advice: str,
) -> list[Path]:
    """Run one figure script and report the figures it wrote.

    Same shape as every other step - a subprocess of the project's own script, its output in our
    log, and a named failure carrying what to do next - with one difference: a figure script
    writes a run directory of its own, so the figures are found by diffing the runs tree around
    the call instead of assumed from a fixed path.
    """
    before = _run_names(runs)
    code = child(script, [*argv, *override_flags(args)], args=args, step=script)
    if code != 0:
        raise StepFailed(name, code, advice)
    run_dir = _newest_run(runs, before, suffix)
    figures = _figure_paths(run_dir)
    if not figures:
        raise StepFailed(
            name,
            1,
            f"it exited 0 but wrote no figure under a new {suffix} run directory in {runs}, which "
            "should be impossible. Do not put a figure in the paper until this is understood.",
        )
    say("")
    for path in figures:
        say(f"   figure: {path}")
    return figures


def figures_step(args: argparse.Namespace, stage3_run: Path) -> list[Path]:
    """Draw the paper's figures, each beside the run it describes.

    A figure is an artifact of the run that produced the numbers it draws, so every one of these
    lands in a run directory of its own under ``outputs/runs`` - ``<stamp>_datacard``,
    ``<stamp>_detection_grid``, ``<stamp>_stage3-grid`` - next to the results it belongs to, and
    never in a figures tree of its own.

    The two detection grids draw from a Stage 3 run, so they run after the statistics, and the
    Stage 3 grid draws exactly the checkpoints that run measured. The data card is not drawn here:
    it describes the dataset, so it belongs with the Stage 1 table that is scored on it, and step
    2 draws it there - one run directory per artifact, and a run that dies in training still has
    its dataset figures.
    """
    banner("8", "the figures")
    runs = runs_root(args)
    say(f"the Stage 3 run these figures describe: {stage3_run}")
    written: list[Path] = []

    say("")
    say(
        "the dataset's descriptive figures are the data card, which step 2 draws with the Stage 1 "
        "table it belongs to; the two detection grids below draw from whatever tree this run "
        "measured"
    )

    checkpoints = measured_checkpoints(stage3_run)
    if not checkpoints:
        checkpoints = checkpoint_dirs(args)
        say("")
        say(f"the Stage 3 run's per-image index names no Stage 2 run; falling back to the "
            f"{len(checkpoints)} checkpoint(s) this grid trained")

    written += draw_step(
        args,
        runs,
        "make_detection_grid.py",
        [],
        suffix="_detection_grid",
        name="the detection grid",
        advice=(
            "It only draws: it runs the frozen detector over a handful of frames and writes a new "
            "run directory, so nothing measured is lost and running the same command again is "
            "safe. If it failed on the detector weights, the log names the download that failed; "
            "ultralytics fetches them on first use."
        ),
    )
    say("")
    say(f"the Stage 3 grid draws the {len(checkpoints)} checkpoint(s) the statistics analysed:")
    for path in checkpoints:
        say(f"  {path.name}")
    written += draw_step(
        args,
        runs,
        "make_stage3_grid.py",
        ["--checkpoints", *[str(path) for path in checkpoints]],
        suffix="_stage3-grid",
        name="the Stage 3 grid",
        advice=(
            "It only draws: it restores a handful of frames with the checkpoints this grid trained "
            "and writes a new run directory, so nothing measured is lost and running the same "
            "command again is safe. If it failed loading a checkpoint, the log names the run "
            "directory it could not read."
        ),
    )
    return written


# ---------------------------------------------------------------------------------------------
# the four artifacts that read what the grid measured
# ---------------------------------------------------------------------------------------------
def artifact_step(
    args: argparse.Namespace,
    *,
    script: str,
    suffix: str,
    name: str,
    marker: str,
    advice: str,
    argv: Sequence[str] = (),
) -> tuple[Path, int]:
    """Run one paper-artifact script and return its run directory and its exit code.

    Same shape as every other step - a subprocess of the project's own script, its output in our
    log, the run directory found by diffing the runs tree around the call - with one difference:
    the exit code of these four is not only a pass or a fail. ``make_capacity_table.py`` writes its
    table and exits 1 when the 5 percent capacity claim does not hold, and the MDE and the failure
    cases write their report and exit 1 when no row could be computed. Those are findings about
    the numbers, and the table that carries them is the artifact.

    So 0 and 1 both mean "the table is there", and the code is returned so the caller can say what
    the script concluded. 2 and above is a refusal - a missing Stage 3 run, an unusable run root -
    and that is the case that leaves no table, so it is the case that raises.

    Returns:
        The run directory the script created, and the exit code it returned.

    Raises:
        StepFailed: when the script refused to start, or wrote no ``marker`` at all.
    """
    runs = runs_root(args)
    before = _run_names(runs)
    code = child(script, [*argv, *override_flags(args)], args=args, step=name)
    run_dir = _newest_run(runs, before, suffix)
    table = None if run_dir is None else Path(run_dir) / marker
    if code >= 2 or table is None or not table.is_file():
        raise StepFailed(name, code, advice)
    if code != 0:
        say(f"-> {name} exited {code} and wrote {table.name} anyway: that code is the script's "
            "verdict on the table, not a missing artifact")
    return Path(run_dir), code


# ---------------------------------------------------------------------------------------------
# the summary
# ---------------------------------------------------------------------------------------------
def summarise(
    args: argparse.Namespace,
    stage3_run: Path | None,
    stage1_run: Path | None,
    figures: list[Path],
    started: float,
) -> None:
    say("")
    say("=" * 78)
    say(f"done in {clock(time.time() - started)}")
    say("=" * 78)
    runs = runs_root(args)
    say(f"runs: {runs}")
    if runs.is_dir():
        for path in sorted(runs.iterdir()):
            if path.is_dir():
                say(f"  {path.name}")
    if stage1_run is not None:
        say("")
        say("the Stage 1 table this run measured (not the archived copy):")
        for name in ("summary.md", "results.csv"):
            path = stage1_run / name
            if path.is_file():
                say(f"  {path}")
    if stage3_run is not None:
        table = stage3_run / "stage3_table.md"
        if table.is_file():
            say("")
            say(f"the detection table: {table}")
        report = sorted(runs.glob("*_stage4"))
        if report:
            say(f"the statistics report: {report[-1]}")
    if figures:
        say("")
        say(f"the figures ({len(figures)}), each in the run directory that produced it:")
        for path in figures:
            say(f"  {path}")
    say("")
    say("These are one-checkpoint-per-family measurements at one seed: the between-seed spread, "
        "the seed-level transfer coefficient and any three-condition verdict are not evaluable "
        "from this grid, and the results section has to say so.")


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        # A smoke run is a CPU check on a machine that has no data and no GPU; it says so and
        # it cannot be mistaken for a grid, because every number it writes is meaningless.
        args.device = "cpu"
        args.allow_cpu = True
    started = time.time()
    stage3_run: Path | None = None
    stage1_run: Path | None = None
    figures: list[Path] = []
    try:
        gate(args)
        data_step(args)
        # The working-size check runs again here because on a first run there is nothing to
        # check it against at step 0: the raw tree does not exist yet, the gate says so and
        # skips, and the run that matters is exactly that one. After the download the split is
        # on disk, so this is the call that can refuse a size the data does not support.
        _check_working_size(args)
        if args.skip_stage1:
            banner("2", "Stage 1 is skipped")
            say(
                "--skip-stage1 was passed: no data card and no baseline in this run. The paper's "
                "baseline table is then whatever an earlier run measured, and nothing in this run "
                "checks that it is on the split this config names."
            )
        else:
            stage1_run = stage1_step(args)
        if not args.no_probe:
            probe_step(args)
        training_step(args)
        test_step(args)
        stage3_run = stage3_step(args)
        stats_step(args, stage3_run)
        figures = figures_step(args, stage3_run)
    except StepFailed as failure:
        say("")
        say("=" * 78)
        say(f"STOPPED: {failure.step} exited with status {failure.code}")
        say("=" * 78)
        say(failure.advice)
        say("")
        say("Nothing above this point is lost. Run the same command again to continue.")
        return failure.code
    except KeyboardInterrupt:
        say("")
        say("interrupted. Run the same command again to continue from where this stopped.")
        return 130
    summarise(args, stage3_run, stage1_run, figures, started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
