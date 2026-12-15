"""Find and restore the Stage 1 baseline per-image records from a Drive tree.

A directory is a baseline row by identity, not by shape. Anything holding
``chunk_*.npz`` looks the same, and Stage 3's restored-row caches (``yolo26s__last``)
do too, which is how a loose search once restored the wrong two directories. A baseline
row is exactly one of the six names below, directly inside a folder called
``stage3-baseline``. Everything else that holds chunks is reported as found but not a
baseline row, and is never copied.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Sequence

__all__ = [
    "BASELINE_FOLDER",
    "BASELINE_ROWS",
    "baseline_rows_for",
    "discard_rows_not_covering",
    "restore_baseline_rows",
    "restore_stage2_runs",
    "scan_for_baseline_rows",
    "scan_for_stage2_runs",
]

BASELINE_FOLDER = "stage3-baseline"
DETECTORS = ("yolo26s", "yolo11s")
VARIANTS = ("none", "gamma", "clahe")
#: The six row identities, as ``baseline_cache_dir`` names them.
BASELINE_ROWS = tuple(f"{d}-{v}" for d in DETECTORS for v in VARIANTS)


def baseline_rows_for(detectors: Sequence[str]) -> tuple[str, ...]:
    """The row identities a baseline pass over these detectors produces.

    One source of truth for "how many baseline rows should be there". It was the literal six
    in two places and a one-detector Stage 3 command in a third, so a session that had to
    recompute the baseline on the primary detector alone produced a correct three-row cache,
    failed its own check for the missing three, and stopped before training - on the recovery
    path, every session, and only once the six-row Drive copy was gone.
    """
    wanted = [str(name) for name in detectors]
    unknown = [name for name in wanted if name not in DETECTORS]
    if unknown:
        raise ValueError(f"no baseline rows are defined for {unknown}; known: {list(DETECTORS)}")
    return tuple(f"{detector}-{variant}" for detector in wanted for variant in VARIANTS)


def scan_for_baseline_rows(root: Path, max_depth: int = 6) -> tuple[dict[str, Path], list[Path]]:
    """Return ``(baseline rows by name, directories with chunks that are not baseline rows)``."""
    rows: dict[str, Path] = {}
    other: list[Path] = []
    stack = [(Path(root), 0)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            continue
        try:
            children = sorted(current.iterdir())
        except OSError:
            continue
        for child in children:
            if not child.is_dir() or child.name.startswith("."):
                continue
            try:
                has_chunks = any(child.glob("chunk_*.npz"))
            except OSError:
                continue
            if has_chunks:
                if child.name in BASELINE_ROWS and child.parent.name == BASELINE_FOLDER:
                    rows.setdefault(child.name, child)
                else:
                    other.append(child)
                continue
            stack.append((child, depth + 1))
    return rows, other


def restore_baseline_rows(
    root: Path, cache_root: Path, log=print, detectors: Sequence[str] | None = None
) -> str:
    """Copy the baseline rows found under ``root`` into ``cache_root``.

    Args:
        root: The Drive tree to search.
        cache_root: The session's ``outputs/cache/stage3-baseline``.
        log: Callable used for the report lines.
        detectors: The detectors the session will actually measure. Defaults to every known
            detector, and the expected row count follows from it rather than being the literal
            six: a session that measures one detector needs three rows, and refusing its
            correct three-row cache is how the recovery path stopped before training.

    Returns:
        ``"restored"`` when every expected identity was found and copied, ``"absent"``
        otherwise. A partial set is copied nothing, so a half-restored cache can never look
        like a baseline.
    """
    expected = baseline_rows_for(detectors if detectors is not None else DETECTORS)
    rows, other = scan_for_baseline_rows(root)
    for path in other:
        log(f"found but not a baseline row, not restored: {path}")
    missing = [name for name in expected if name not in rows]
    if missing:
        if rows:
            log(
                f"only {len([name for name in expected if name in rows])} of {len(expected)} "
                f"expected baseline rows found; missing {missing}. Nothing restored."
            )
        return "absent"
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    for name in expected:
        destination = cache_root / name
        destination.mkdir(parents=True, exist_ok=True)
        for chunk in rows[name].glob("chunk_*.npz"):
            shutil.copy2(chunk, destination / chunk.name)
        # The key as well as the chunks. The cache is keyed on the ground-truth hash, and a
        # resumed pass discards a row whose key does not match the labels it is about to
        # score against - which is the only thing that stops a row measured on another
        # membership from being reused. Copying the chunks alone left the restored cache
        # with no key, so nothing was compared and nothing was discarded.
        marker = rows[name] / "fingerprint.json"
        if marker.is_file():
            shutil.copy2(marker, destination / marker.name)
        log(f"restored {name} from {rows[name]} ({len(list(destination.glob('chunk_*.npz')))} chunks)")
    return "restored"


def discard_rows_not_covering(cache_root: Path, expected_frames: int, log=print) -> list[str]:
    """Delete the baseline rows whose records do not cover the frames this split holds.

    The cache is keyed on the ground-truth hash, so a row built on another membership is
    not a row this session may reuse, and :func:`restore_baseline_rows` carries that key
    with the chunks. This makes the same decision before anything reads the rows, for two
    reasons: the key is only consulted by a pass that actually resumes, and a session that
    holds a row of the wrong size should say so when it starts rather than after the
    twenty-minute recompute it was trying to avoid.

    Args:
        cache_root: The session's ``outputs/cache/stage3-baseline``.
        expected_frames: The frames the test split holds, from its membership.
        log: Callable used for the report lines.

    Returns:
        The names of the rows whose records were deleted.
    """
    from src.stage3 import count_cached_frames

    cache_root = Path(cache_root)
    if not cache_root.is_dir():
        return []
    discarded: list[str] = []
    for row in sorted(path for path in cache_root.iterdir() if path.is_dir()):
        chunks = sorted(row.glob("chunk_*.npz"))
        if not chunks:
            continue
        try:
            covered = count_cached_frames(row)
            detail = f"{covered} frame(s)"
        except Exception as exc:  # noqa: BLE001 - an unreadable chunk is a row to recompute
            covered = -1
            detail = f"an unreadable set of frames ({exc})"
        if covered == expected_frames:
            continue
        for path in chunks:
            path.unlink()
        marker = row / "fingerprint.json"
        if marker.is_file():
            marker.unlink()
        discarded.append(row.name)
        log(
            f"{row.name}: its records cover {detail} and this split holds {expected_frames}; "
            "deleted, not reused"
        )
    return discarded


#: A Stage 2 run directory is one the trainer produced: it holds the effective config and at
#: least one checkpoint. Identity again, not shape - a folder named like a run without a
#: checkpoint is a run that died before saving anything, and restoring it would let a later
#: session believe it had a trained model.
STAGE2_REQUIRED = ("config.yaml",)
STAGE2_CHECKPOINTS = ("last.pt", "best.pt")


def scan_for_stage2_runs(root: Path, max_depth: int = 4) -> tuple[dict[str, Path], list[Path]]:
    """Return ``(runs that can be restored, folders named like a run but with no checkpoint)``."""
    runs: dict[str, Path] = {}
    incomplete: list[Path] = []
    stack = [(Path(root), 0)]
    while stack:
        directory, depth = stack.pop()
        if depth > max_depth or not directory.is_dir():
            continue
        for child in sorted(directory.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            if "_stage2-" in child.name:
                has_config = all((child / name).is_file() for name in STAGE2_REQUIRED)
                has_weights = any((child / name).is_file() for name in STAGE2_CHECKPOINTS)
                if has_config and has_weights:
                    runs[child.name] = child
                else:
                    incomplete.append(child)
                continue
            stack.append((child, depth + 1))
    return runs, incomplete


def run_recipe(run_dir: Path) -> str | None:
    """The recipe fingerprint a Stage 2 run recorded, or ``None`` when it recorded none.

    Read from ``results.json`` first, because that is what the run itself wrote, and from the
    run's own ``config.yaml`` second, so a run that died before writing results can still be
    identified. ``None`` means unidentifiable, which is not the same as approved.
    """
    import json

    summary = Path(run_dir) / "results.json"
    if summary.is_file():
        try:
            payload = json.loads(summary.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        recorded = payload.get("recipe_fingerprint") or (payload.get("config") or {}).get(
            "recipe_fingerprint"
        )
        if recorded:
            return str(recorded)
    config = Path(run_dir) / "config.yaml"
    if config.is_file():
        try:
            from src.config import load_config, recipe_fingerprint

            return recipe_fingerprint(load_config(config, []))
        except Exception:  # noqa: BLE001 - an unreadable config is an unidentified run
            return None
    return None


def restore_stage2_runs(
    root: Path,
    runs_root: Path,
    log=print,
    recipe: str | None = "__approved__",
    allow_other_recipes: bool = False,
) -> str:
    """Copy trained Stage 2 run directories back from the Drive tree.

    Why this exists: the copy cell writes ``outputs/runs`` to the Drive at the end of a
    session, and the restore cell used to bring back only the Stage 1 baseline records. A
    session that died after training therefore found nothing under ``outputs/runs`` and
    retrained every family from epoch 0, which is the most expensive way to lose a night.

    A run trained under another recipe is **not** restored by default. The Drive tree holds
    the withdrawn amp-on runs, and copying one back puts a checkpoint in ``outputs/runs`` that
    looks exactly like a usable result: Stage 3 would measure it and Stage 4 would print it
    beside the re-measured rows. The recipe is read from the run itself, so this does not rely
    on the folder's name or on anything the session remembers.

    Args:
        root: The Drive tree to search: the results folder this project is configured with, and
            nothing above it.
        runs_root: The session's ``outputs/runs``.
        log: Callable used for the report lines.
        recipe: The fingerprint a run must carry. The default is the project's approved
            recipe; pass ``None`` to restore whatever is there.
        allow_other_recipes: Restore runs of other recipes anyway, naming each one.

    Returns:
        ``"restored"`` when at least one run was copied, ``"absent"`` when the tree holds no
        restorable run, and ``"incomplete"`` when every candidate lacked a checkpoint.
    """
    root = Path(root)
    runs_root = Path(runs_root)
    if not root.is_dir():
        log(f"Stage 2 restore: {root} is not there, so nothing was restored")
        return "absent"
    if recipe == "__approved__":
        from src.preflight import APPROVED_RECIPE_FINGERPRINT

        recipe = APPROVED_RECIPE_FINGERPRINT
    runs, incomplete = scan_for_stage2_runs(root)
    if recipe is not None and not allow_other_recipes:
        kept: dict[str, Path] = {}
        for name, source in runs.items():
            recorded = run_recipe(source)
            if recorded == recipe:
                kept[name] = source
                continue
            log(
                f"  NOT restored: {name} was trained with recipe "
                f"{(recorded or 'unrecorded')[:12]}..., not the approved {recipe[:12]}... "
                "It is a withdrawn run; restoring it would put it in the table beside the "
                "re-measured rows. Pass allow_other_recipes=True to copy it anyway."
            )
        runs = kept
    for path in incomplete:
        log(
            f"  found but not restored: {path.name} has no checkpoint "
            f"({' or '.join(STAGE2_CHECKPOINTS)}); it is a run that did not finish saving"
        )
    if not runs:
        log(f"Stage 2 restore: no trained run under {root}")
        return "incomplete" if incomplete else "absent"
    runs_root.mkdir(parents=True, exist_ok=True)
    copied = 0
    for name, source in sorted(runs.items()):
        target = runs_root / name
        if target.is_dir() and any(target.glob("*.pt")):
            log(f"  kept the session's own copy of {name}")
            continue
        shutil.copytree(source, target, dirs_exist_ok=True)
        copied += 1
        log(f"  restored {name} -> {target}")
    log(
        f"Stage 2 restore: {copied} run(s) copied, {len(runs) - copied} already present. "
        "Each carries its own config.yaml, which the recipe check reads."
    )
    return "restored"
