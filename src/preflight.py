"""Cheap checks that run before any expensive work, one PASS or FAIL line each.

Every check here is a failure we have met or would meet tonight. A check returns
``(ok, detail, fix)``; ``run_preflight`` prints the line and raises on the first FAIL
with the fix, so a session stops before it has spent anything.
"""

from __future__ import annotations

import importlib
import math
import shutil
import time
from pathlib import Path
from typing import Callable

from src.imaging import ImageDecodeError, image_size

__all__ = ["PreflightError", "run_preflight", "expected_recipe_check", "writable_check"]

#: The approved Stage 2 recipe, as one number: the sha256 of the whole Stage 2
#: section of ``configs/stage2_strong_stable.yaml`` with no path or device in it
#: (:func:`src.config.recipe_fingerprint`). Comparing three keys and a filename let
#: a changed patch size, learning rate, epoch count, contrast or SSIM weight through
#: the gate; this compares the recipe itself. It changes when the approved recipe
#: changes, deliberately, and updating it is part of approving a new recipe.
APPROVED_RECIPE_FINGERPRINT = "071e180752991edea7eb79fdcd5baf2c116fca95d5f8f63158029fe5aee7c4ed"
#: Free space needed: data (about 6 GB), cache and runs.
MIN_FREE_GB = 12.0
#: What a Colab free session may last. An assumption, not a reading: Colab does not
#: expose the time it has left, so this bounds uptime plus the estimate, no more.
ASSUMED_SESSION_MINUTES = 12 * 60


class PreflightError(RuntimeError):
    """A check failed; the message says which and what to do."""


Check = Callable[[], tuple[bool, str, str]]


def gpu_check(expect_gpu: bool = True) -> tuple[bool, str, str]:
    import torch

    if torch.cuda.is_available():
        return True, torch.cuda.get_device_name(0), ""
    if not expect_gpu:
        return True, "no GPU, and none was expected", ""
    return False, "PyTorch sees no GPU", (
        "Runtime > Change runtime type > T4 GPU, then reconnect. If the quota is used up, wait: "
        "a CPU run of this training is not a substitute."
    )


def drive_mounted_check(mount: Path) -> tuple[bool, str, str]:
    ok = Path(mount).is_dir()
    return ok, str(mount), "" if ok else "Run the mount cell (section 1) and authorise the account."


def writable_check(directory: Path) -> tuple[bool, str, str]:
    """An actual write, read-back and delete. Existence proves nothing about quota or permission."""
    directory = Path(directory)
    if not directory.is_dir():
        return False, f"{directory} does not exist", "Mount the Drive first, or create the folder."
    probe = directory / f".preflight-{int(time.time() * 1000)}.tmp"
    try:
        probe.write_bytes(b"preflight")
        if probe.read_bytes() != b"preflight":
            return False, f"{directory}: read-back differs", "The Drive is not storing writes; remount it."
        probe.unlink()
    except OSError as exc:
        return False, f"{directory}: {exc}", "Free Drive space or fix permissions, then run again."
    return True, f"wrote, read and deleted a probe in {directory}", ""


def disk_check(path: Path, minimum_gb: float = MIN_FREE_GB) -> tuple[bool, str, str]:
    free = shutil.disk_usage(path).free / 1e9
    return free >= minimum_gb, f"{free:.1f} GB free, {minimum_gb:.0f} GB needed", (
        "Delete the old data or runs in the session, or switch to a runtime with more disk."
    )


def expected_recipe_check(project: Path, config: str, expected_name: str = "stage2_strong_stable.yaml"):
    """The config about to train is the approved recipe, compared as a whole.

    The recipe fingerprint covers every setting a training run is made of - the
    optimiser, the augmentation, the patch size, the epochs, the loss weights - so a
    changed value anywhere in it fails the gate, not only the three that used to be
    listed. A path or a device in the file does not change it.
    """
    import sys

    sys.path.insert(0, str(project))
    from src.config import load_config, recipe_fingerprint

    if Path(config).name != expected_name:
        return False, f"about to train {config}", f"Use configs/{expected_name}."
    cfg = load_config(Path(project) / config, [])
    got = recipe_fingerprint(cfg)
    if got != APPROVED_RECIPE_FINGERPRINT:
        r = cfg.stage2.restoration
        return (
            False,
            f"{config} is recipe {got[:12]}, not the approved "
            f"{APPROVED_RECIPE_FINGERPRINT[:12]} (amp={r.amp} determinism={r.determinism} "
            f"dropout={r.dropout})",
            "A setting in this config is not the approved one; fix the config, not the check. "
            "If the new value is a deliberate change to the approved recipe, approve it and "
            "update APPROVED_RECIPE_FINGERPRINT with the new fingerprint.",
        )
    return True, f"{config} is the approved recipe ({got[:12]})", ""


def imports_check(project: Path) -> tuple[bool, str, str]:
    """Every module under src imports from this checkout: a missing file shows up now."""
    import sys

    sys.path.insert(0, str(project))
    failed = []
    for path in sorted((Path(project) / "src").rglob("*.py")):
        name = ".".join(path.relative_to(project).with_suffix("").parts)
        name = name[: -len(".__init__")] if name.endswith(".__init__") else name
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - any failure is the finding
            failed.append(f"{name} ({type(exc).__name__})")
    scripts = [s for s in ("train_restoration", "run_stage3", "run_stats", "evaluate_stage2") if not (Path(project) / "scripts" / f"{s}.py").is_file()]
    failed += [f"scripts/{s}.py missing" for s in scripts]
    return not failed, "all modules import" if not failed else ", ".join(failed[:6]), (
        "The archive is incomplete. Re-extract it from the Drive zip; if it is still missing, "
        "the build gate was bypassed: tell the build owner."
    )


def exdark_images_root(exdark_root: Path) -> Path:
    """The directory the ExDark images actually live in.

    The raw ExDark root also holds the authors' annotations, and that folder carries files
    that look like images to a suffix test: ``annotations.png`` at its top, and whatever else
    the archive happens to include beside the labels. Counting the root therefore counts the
    annotation tree's pictures as dataset images, which is a count that is neither the
    expected total nor a subset of it. The images are under ``JPEGImages/`` in every layout
    this project writes; the root is returned unchanged for a tree that predates that, so an
    older extraction still gets a number instead of a zero.
    """
    images = Path(exdark_root) / "JPEGImages"
    return images if images.is_dir() else Path(exdark_root)


def image_extensions(directory: Path) -> dict[str, int]:
    """Every image file below ``directory``, counted by lower-case extension.

    Case-insensitive on purpose: ExDark's own release and the Hugging Face mirror mix
    ``.jpg``, ``.JPG`` and ``.png``, so a count keyed on one spelling of one extension
    is not a count of the images the loader will read.
    """
    from src.constants import IGNORED_FILENAMES, IMAGE_EXTENSIONS

    counts: dict[str, int] = {}
    if not Path(directory).is_dir():
        return counts
    for path in Path(directory).rglob("*"):
        if not path.is_file() or path.name in IGNORED_FILENAMES:
            continue
        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            counts[suffix] = counts.get(suffix, 0) + 1
    return counts


def dimension_histogram(directory: Path, limit: int | None = None) -> dict[tuple[int, int], int]:
    """How many image files are at each ``(width, height)``.

    The working size is chosen from this distribution rather than from a round number, so
    the evidence has to be in the run output. The header is read, not the pixels: the size is
    in the file's first bytes, and decoding the whole download to measure it would cost more
    than the rest of the preflight put together. The walk covers every image under the root,
    all 7,363 of them, not one split: the size rule is about the frames a run restores, and
    the tail of that distribution is in the split, not only in the test set.

    Args:
        directory: Root to walk.
        limit: Stop after this many files, for a caller that only wants a sample.

    Returns:
        ``{(width, height): count}``, empty when the directory is missing.
    """
    from src.constants import IGNORED_FILENAMES, IMAGE_EXTENSIONS

    histogram: dict[tuple[int, int], int] = {}
    if not Path(directory).is_dir():
        return histogram
    seen = 0
    for path in sorted(Path(directory).rglob("*")):
        if not path.is_file() or path.name in IGNORED_FILENAMES:
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        size = _image_size(path)
        if size is None:
            continue
        histogram[size] = histogram.get(size, 0) + 1
        seen += 1
        if limit is not None and seen >= limit:
            break
    return histogram


def _image_size(path: Path) -> tuple[int, int] | None:
    """``(width, height)`` from an image header, or ``None`` when it will not open."""
    try:
        return image_size(path)
    except ImageDecodeError:  # a file that will not open is reported elsewhere
        return None


def recommended_working_size(histogram: dict[tuple[int, int], int], *, stride: int = 32) -> int:
    """The working size the distribution itself points at.

    The rule, in order, so it can be argued with:

    1. Take the **modal long side** - the side most frames already have. Downscaling to it
       leaves the majority of the split untouched and shrinks only the tail.
    2. Round it **up** to a multiple of the detector's stride (32), because a restorer's
       output is resampled by a network that halves resolution three times.
    3. Clamp to ``[640, 2048]``. The **lower** clamp is the detector's own behaviour: the
       Ultralytics predictor letterboxes every frame to a square ``imgsz`` with ``scaleup``
       on, so a frame we had downscaled below ``imgsz`` would be upscaled straight back by the
       detector - the invented-pixel path this rule exists to avoid. The **upper** clamp is
       arithmetic: a frame whose long side is at most 2048 has an area of at most
       2048^2 = 4,194,304 px, exactly ``stage3.max_restore_pixels``, so no frame can land above
       the restore budget and the tiling path cannot be reached.

    Returns:
        The size, or ``0`` when the histogram is empty (nothing to choose from).
    """
    if not histogram:
        return 0
    sides: dict[int, int] = {}
    for (width, height), count in histogram.items():
        side = max(int(width), int(height))
        sides[side] = sides.get(side, 0) + int(count)
    modal = max(sides.items(), key=lambda item: (item[1], item[0]))[0]
    rounded = int(math.ceil(modal / float(stride)) * stride)
    return int(min(max(rounded, 640), 2048))


#: COCO's instance-area thresholds, in pixels of the frame the detector is shown. The
#: published ExDark detection numbers are quoted with these, so the only way to compare our
#: split with theirs is to count boxes with the same thresholds at our own working size.
COCO_AREA_THRESHOLDS = (32 * 32, 96 * 96)

#: The project's own strata bins, as a fraction of the frame's area. They are not COCO's
#: thresholds, and the two must never be printed as though they were the same thing.
STRATA_AREA_FRACTIONS = (0.05, 0.15)


def instance_area_counts(
    images_dir: Path,
    labels_dir: Path,
    working_size: int,
) -> dict:
    """How many annotated instances fall in each size bucket, at the working size.

    The published ExDark detection papers quote 570 small / 2,529 medium / 4,018 large over
    the official 2,563-image test split, with boxes mapped to a 640 px frame. Our split can
    only be compared with that if we count the same way: COCO's area thresholds applied to
    boxes scaled to the frame the detector is shown.

    Args:
        images_dir: The split's images, for their dimensions.
        labels_dir: The split's YOLO labels, in the same stem space.
        working_size: Longest side the frame is reduced to; ``0`` keeps native sizes.

    Returns:
        ``{"total", "coco": {...}, "strata": {...}, "frames", "missing_labels",
        "missing_images"}``, with empty buckets when the labels are absent. The two missing
        counters are separate because they are different faults: a label with no image sends a
        reader to the extractor, an image with no label sends them to the annotations.
    """
    from src.constants import EXDARK_TO_COCO_ID

    allowed = set(EXDARK_TO_COCO_ID.values())
    result = {
        "total": 0,
        "frames": 0,
        "missing_labels": 0,
        "missing_images": 0,
        "coco": {"small": 0, "medium": 0, "large": 0},
        "strata": {"small": 0, "medium": 0, "large": 0},
        "working_size": int(working_size),
    }
    if not Path(labels_dir).is_dir():
        return result
    for label_path in sorted(Path(labels_dir).glob("*.txt")):
        size = None
        for candidate in sorted(Path(images_dir).glob(f"{label_path.stem}.*")):
            size = _image_size(candidate)
            if size is not None:
                break
        if size is None:
            # The label is there and the image is not: a different fault from a missing
            # label, and the data gate reports it separately.
            result["missing_images"] += 1
            continue
        width, height = size
        long_side = max(width, height)
        scale = 1.0 if working_size <= 0 or long_side <= working_size else working_size / long_side
        frame_area = (width * scale) * (height * scale)
        rows = [
            line.split()
            for line in label_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        result["frames"] += 1
        for row in rows:
            if len(row) < 5:
                continue
            if int(float(row[0])) not in allowed:
                continue
            area = (float(row[3]) * width * scale) * (float(row[4]) * height * scale)
            result["total"] += 1
            small, medium = COCO_AREA_THRESHOLDS
            if area < small:
                result["coco"]["small"] += 1
            elif area < medium:
                result["coco"]["medium"] += 1
            else:
                result["coco"]["large"] += 1
            fraction = area / frame_area if frame_area else 0.0
            first, second = STRATA_AREA_FRACTIONS
            if fraction < first:
                result["strata"]["small"] += 1
            elif fraction < second:
                result["strata"]["medium"] += 1
            else:
                result["strata"]["large"] += 1
    return result


def undecodable_images(directory: Path, limit: int = 5) -> list[str]:
    """Image files whose header will not open, so the loader would raise on them.

    ``Image.verify()`` reads the file and checks its integrity without decoding the
    pixels, which is fast enough to run over the whole ExDark tree on every session
    and catches a truncated or corrupt file - the failure a count cannot see.
    """
    from PIL import Image

    from src.constants import IGNORED_FILENAMES, IMAGE_EXTENSIONS

    bad: list[str] = []
    for path in Path(directory).rglob("*"):
        if not path.is_file() or path.name in IGNORED_FILENAMES:
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception:  # noqa: BLE001 - any failure means the loader cannot read it
            bad.append(str(path))
            if len(bad) >= limit:
                break
    return bad


def data_check(project: Path) -> tuple[bool, str, str]:
    """The data tree holds the images the config expects, and they all open.

    Three facts are reported separately, because one number would hide the others:
    the total image count against the config's expected total, the extension breakdown
    that explains any difference between a ``.jpg``-only count and the total, and
    whether every counted file will actually open. The counting uses the download
    script's own :func:`src.data.download.count_images` and the expected totals come
    from the same config the download verifies against, so the gate and the downloader
    cannot disagree about how many images there should be.

    A case-sensitive ``rglob("*.jpg")`` here counted 6,195 of ExDark's 7,363 images,
    because the mirror's listing mixes ``.jpg``, ``.JPG`` and ``.png``; the gate then
    rejected a correct tree before training could start.
    """
    import json

    from src.config import load_config
    from src.data.download import count_images

    project = Path(project)
    root = project / "data" / "raw"
    cfg = load_config(project / "configs" / "stage1.yaml", [])
    expected_exdark = int(cfg.data.exdark.expected.images)
    expected_pairs = {name: int(value) for name, value in cfg.data.lol.expected_pairs.items()}

    low, high = [root / "lol" / "lol_dataset" / "our485" / s for s in ("low", "high")]
    eval_low = root / "lol" / "lol_dataset" / "eval15" / "low"
    counts = {p: count_images(p) if p.is_dir() else -1 for p in (low, high, eval_low)}
    exdark = root / "exdark"
    # The images, not the root: the annotations folder sits beside JPEGImages/ and carries
    # pictures of its own, which a suffix test counts as dataset frames.
    image_root = exdark_images_root(exdark)
    images = count_images(image_root) if image_root.is_dir() else -1
    breakdown = image_extensions(image_root)
    breakdown_text = ", ".join(
        f"{suffix or 'no extension'} {count}" for suffix, count in sorted(breakdown.items())
    ) or "none found"

    problems = []
    # No fallback numbers here. A `.get("our485", 485)` would check 485 pairs whenever the
    # config lost that key, which is a count nobody chose, and it would pass a tree the
    # config never described.
    missing = [key for key in ("our485", "eval15") if key not in expected_pairs]
    if missing:
        problems.append(
            "configs/stage1.yaml has no data.lol.expected_pairs."
            + " and no data.lol.expected_pairs.".join(missing)
            + "; the gate will not assume a pair count"
        )
    want_train = expected_pairs.get("our485")
    want_test = expected_pairs.get("eval15")
    if want_train is not None and (counts[low] != want_train or counts[high] != want_train):
        problems.append(
            f"our485 low/high {counts[low]}/{counts[high]}, expected {want_train}/{want_train}"
        )
    if want_test is not None and counts[eval_low] != want_test:
        problems.append(f"eval15 {counts[eval_low]}, expected {want_test}")
    if images != expected_exdark:
        # Not "<": a tree with more images than ExDark has is also not ExDark.
        problems.append(
            f"ExDark images {images}, expected {expected_exdark} "
            f"(by extension, case-insensitively; {breakdown_text})"
        )
    if images > 0:
        bad = undecodable_images(image_root)
        if bad:
            problems.append(
                f"{len(bad)}+ ExDark image(s) will not open, for example {', '.join(bad[:3])}"
            )

    # The path, the seed and the validation count come from the configuration's own
    # defaults rather than a literal repeated here: preflight reads the Stage 1 config,
    # which carries no split block, and a second copy of "configs/lol_split_440_45.json"
    # or of the seed is a second place for the split to move unnoticed.
    from src.config import RestorationDataConfig

    split_config = RestorationDataConfig()
    split_path = project / split_config.split_file
    if split_path.is_file() and counts[low] == want_train:
        from src.data.datamodule import _list_images
        from src.data.lol_split import check_split_document

        split = json.loads(split_path.read_text())
        # The trainer's own listing, not a `.png` filter: the split it applies is a split
        # of _list_images' output, and a second opinion here is how the two come apart.
        stems = [path.stem for path in _list_images(low)]
        problems += check_split_document(
            split, stems, seed=split_config.split_seed, val_count=split_config.val_count
        )
    elif not split_path.is_file():
        problems.append(f"{split_config.split_file} is missing")
    # The working size is chosen from the split's own dimension distribution, so the
    # distribution is printed with the data line: a size nobody can check against the run
    # output is a size somebody will later have to take on trust.
    histogram = dimension_histogram(image_root)
    recommended = recommended_working_size(histogram)
    if histogram:
        ranked = sorted(histogram.items(), key=lambda item: (-item[1], item[0]))
        shown = ", ".join(
            f"{width}x{height} x{count}" for (width, height), count in ranked[:6]
        )
        rest = len(ranked) - 6
        histogram_text = f"dimensions: {shown}" + (f", and {rest} more size(s)" if rest > 0 else "")
        largest = max(max(width, height) for width, height in histogram)
        histogram_text += (
            f"; largest long side {largest} px; {sum(histogram.values())} frame(s) measured"
        )
    else:
        histogram_text = "dimensions: not measured (no image files under the ExDark root)"
    # A missing or unreadable stage3 config is not this gate's business; the gate only
    # reports the size question when it can read the configured number.
    configured: int | None = None
    stage3_config = project / "configs" / "stage3.yaml"
    if histogram and recommended and stage3_config.is_file():
        try:
            from src.config import load_config as _load

            configured = int(_load(stage3_config, []).stage3.working_size)
        except Exception:  # noqa: BLE001 - another gate reports a broken config
            configured = None
    if configured is not None and recommended:
        if configured > 2048:
            problems.append(
                f"stage3.working_size is {configured} px, above 2048: a frame that large has an "
                f"area above stage3.max_restore_pixels, so the restore path would tile again"
            )
        elif configured == 0:
            problems.append(
                "stage3.working_size is 0 (native), but the split has frames up to "
                f"{max(max(w, h) for w, h in histogram)} px and the distribution points at "
                f"{recommended} px. Set it, or say why native is right for this run"
            )
        elif configured != recommended:
            problems.append(
                f"stage3.working_size is {configured} px but this split's own distribution "
                f"points at {recommended} px (modal long side, rounded up to a multiple of 32, "
                "clamped to [640, 2048]). Either set it to the recommended size, or change the "
                "rule itself (recommended_working_size in src/preflight.py) if the split has "
                "changed: there is no override key, so this gate keeps failing until the two "
                "numbers agree"
            )
    # Instance areas, counted the way the published ExDark numbers are counted: COCO's
    # thresholds on boxes scaled to the frame the detector is shown. Printed beside the
    # project's own strata bins, and labelled, because the two use different thresholds and a
    # reader who confuses them would compare two different partitions of the same objects.
    coco_text = strata_text = ""
    if recommended:
        from src.config import load_config as _load_cfg

        stage1 = _load_cfg(project / "configs" / "stage1.yaml", [])
        coco_root = stage1.paths.exdark_coco
        split_name = str(stage1.baseline.split)
        area_counts = instance_area_counts(
            coco_root / "images" / split_name,
            coco_root / "labels" / split_name,
            configured if configured is not None else recommended,
        )
        if area_counts.get("missing_images"):
            # Counted and never printed is the same as not counted: the number existed and no
            # reader of a failing gate ever saw it.
            problems.append(
                f"{area_counts['missing_images']} label(s) in {split_name} have no image beside "
                "them: the annotations describe frames that are not in the tree, so they cannot "
                "be scored and the instance count is short by however many objects they hold"
            )
        if area_counts["total"]:
            coco_text = (
                f"instances at the working size, COCO thresholds (<1024, <9216, >=9216 px): "
                f"{area_counts['total']} total = {area_counts['coco']['small']} small / "
                f"{area_counts['coco']['medium']} medium / {area_counts['coco']['large']} large"
            )
            strata_text = (
                f"the project's own strata bins (<5%, <15%, else of the frame area): "
                f"{area_counts['strata']['small']} / {area_counts['strata']['medium']} / "
                f"{area_counts['strata']['large']}"
            )
    if problems and histogram:
        # Before the detail is joined, not after: the append used to sit below `detail = ...`,
        # so a failing gate dropped the size histogram and the instance counts entirely and a
        # reader with a broken tree was given the counts they had and nothing about sizes.
        problems.append(histogram_text)
        if coco_text:
            problems.append(coco_text)
    detail = "; ".join(problems) or (
        f"{want_train}+{want_test} LOL pairs, {expected_exdark} ExDark images "
        f"({breakdown_text}), all open, split matches; {histogram_text}; "
        f"working size {recommended} px (from that distribution)"
        + (f"; {coco_text}; {strata_text}" if coco_text else "")
    )
    return not problems, detail, (
        "Re-run the data cell (section 4). A partial extraction is deleted and redone, not patched."
    )


def partial_runs_check(runs_root: Path) -> tuple[bool, str, str]:
    """Interrupted run directories exist: say so; they are never results. Not a failure."""
    from src.runs import partial_runs

    partial = partial_runs(Path(runs_root), pattern="*")
    return True, f"{len(partial)} interrupted run(s), none will be used as a result" if partial else "no interrupted runs", ""


def time_check(estimated_minutes: float, uptime_minutes: float | None = None) -> tuple[bool, str, str]:
    if uptime_minutes is None:
        try:
            uptime_minutes = float(Path("/proc/uptime").read_text().split()[0]) / 60
        except OSError:
            return False, "session uptime cannot be read", "Pass uptime_minutes, or treat the budget as unchecked."
    left = ASSUMED_SESSION_MINUTES - uptime_minutes
    return left >= estimated_minutes * 1.1, (
        f"estimated {estimated_minutes:.0f} min, about {left:.0f} min left under an ASSUMED {ASSUMED_SESSION_MINUTES // 60} h limit"
    ), "Start a fresh runtime, or run a shorter piece (one family)."


def run_preflight(checks: list[tuple[str, Check]], say=print) -> None:
    """Run in order, print one line each, raise on the first FAIL."""
    for name, check in checks:
        try:
            ok, detail, fix = check()
        except Exception as exc:  # noqa: BLE001 - a check that cannot run is a failure
            ok, detail, fix = False, f"the check itself failed: {type(exc).__name__}: {exc}", "Fix the cause shown, then run again."
        say(f"{'PASS' if ok else 'FAIL'}  {name} - {detail}")
        if not ok:
            raise PreflightError(f"preflight failed at '{name}': {detail}. {fix}")
