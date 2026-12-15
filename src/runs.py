"""Which run directory to use, and which ones must never be used.

A Stage 2 run writes ``results.json`` in one place only: after its loop has
finished, or after the divergence guard ended it. That makes ``results.json`` the
completion marker. A directory that holds checkpoints, history and logs but no
``results.json`` was interrupted mid-run: it is not a result, and it must never be
chosen as "the newest run", because its timestamped name sorts *newer* than the
run that actually finished. Picking it up would silently continue from epoch 3 of
a run that was abandoned, while a finished 100-epoch run sat next to it.

Everything that selects a run goes through this module, so the rule is written
once: :func:`newest_finished` for resuming, :func:`finished_runs` for scoring,
:func:`partial_runs` for the loud report of what was skipped and why.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

__all__ = [
    "FINISHED",
    "PARTIAL",
    "RUN_MARKERS",
    "baseline_pass_finished",
    "classify",
    "run_kind",
    "summarise_runs",
    "finished_runs",
    "newest_finished",
    "partial_runs",
    "report_partials",
    "why_partial",
]

#: A run directory whose loop finished (or was stopped by the guard).
FINISHED = "finished"
#: A run directory with checkpoints or history but no completion marker.
PARTIAL = "partial"
#: A directory that matches the run name pattern but holds nothing recognisable.
EMPTY = "empty"

#: Files a run writes before it can possibly be finished.
_TRACES = ("last.pt", "best.pt", "history.json", "history.csv", "run.log", "config.yaml")

#: What each kind of run directory must hold before it counts as finished.
#: Completion is a property of the run's own type, not of one filename: a training
#: run writes ``results.json``, a test run ``test_results.json``, Stage 3
#: ``stage3.json``, the Stage 3 grid its figure, and Stage 4 ``stats.json``. The
#: order matters: the more specific suffixes are tested first.
RUN_MARKERS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("_stage2-test", ("test_results.json",), "Stage 2 test run"),
    ("_stage2-", ("results.json",), "Stage 2 training run"),
    ("_stage3-grid", ("figures/fig_stage3_grid.png",), "Stage 3 grid"),
    ("_stage3", ("stage3.json",), "Stage 3 run"),
    ("_stage4", ("stats.json",), "Stage 4 statistics run"),
)

#: A run type nobody has special-cased yet: the scripts every Stage 1 step uses
#: write ``results.json`` when they finish.
DEFAULT_MARKERS: tuple[str, ...] = ("results.json",)
DEFAULT_KIND = "run"

#: The kinds that are measurements of trained models rather than training itself.
ANALYSIS_SUFFIXES = ("_stage2-test", "_stage3-grid", "_stage3", "_stage4")


def run_kind(run_dir: Path) -> tuple[str, tuple[str, ...]]:
    """The run's type, from its directory name, and the file that marks it finished."""
    name = Path(run_dir).name
    for suffix, markers, prose in RUN_MARKERS:
        if suffix in name:
            return prose, markers
    return DEFAULT_KIND, DEFAULT_MARKERS


def _has(run_dir: Path, marker: str) -> bool:
    """Whether the marker file is there *and* usable.

    A JSON marker has to parse into a non-empty object: a session killed while
    ``results.json`` was being written leaves a truncated file, and counting its
    existence as completion called an interrupted run finished. Every other marker
    (a figure, a checkpoint) is judged by its presence.
    """
    path = Path(run_dir) / marker
    if not path.is_file():
        return False
    if not marker.endswith(".json"):
        return True
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(payload, dict) and bool(payload)


def is_analysis(run_dir: Path) -> bool:
    """Whether this is a Stage 2 test, Stage 3, Stage 3 grid or Stage 4 directory."""
    name = Path(run_dir).name
    return any(suffix in name for suffix in ANALYSIS_SUFFIXES)


def _summary(run_dir: Path) -> dict[str, Any] | None:
    """``results.json`` parsed, or ``None`` when it is absent or unreadable."""
    path = Path(run_dir) / "results.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def baseline_pass_finished(run_dir: Path) -> bool:
    """Whether this is a Stage 3 ``--baseline-only`` pass that finished.

    That pass writes no ``stage3.json``: it measures the raw, gamma and CLAHE rows and stops
    before any restoration row, so the Stage 3 table ``stage3.json`` marks complete is not the
    table it produced. Its own completion record is the run's ``metadata.json``: ``ok`` true
    and a summary that says ``baseline_only`` with nothing left incomplete. Without this the
    directory read as an interrupted run for ever - every later preflight reported a finished
    pass as "a Stage 3 run with no stage3.json, so it never finished", which is how a
    completed twenty-minute measurement gets thrown away.

    Args:
        run_dir: The run directory.

    Returns:
        ``True`` only for a Stage 3 directory whose metadata records a completed baseline pass.
    """
    name = Path(run_dir).name
    if "_stage3" not in name or "_stage3-grid" in name:
        return False
    try:
        payload = json.loads((Path(run_dir) / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        return False
    summary = payload.get("summary")
    if not isinstance(summary, dict) or summary.get("baseline_only") is not True:
        return False
    # ``incomplete`` names the rows the pass could not measure. Absent is not empty: a
    # metadata file without it is not evidence that nothing was missing.
    return summary.get("incomplete") == []


def classify(run_dir: Path) -> str:
    """``FINISHED``, ``PARTIAL`` or ``EMPTY`` for one run directory.

    Finished means the marker for this run's own type is there. A Stage 3
    directory with ``stage3.json`` is finished even though it holds no
    ``results.json``; a Stage 2 directory with checkpoints and no
    ``results.json`` was interrupted. A Stage 3 ``--baseline-only`` pass is the
    one run type whose completion is recorded in its metadata rather than in a
    file of its own; see :func:`baseline_pass_finished`.
    """
    run_dir = Path(run_dir)
    _kind, markers = run_kind(run_dir)
    if all(_has(run_dir, marker) for marker in markers):
        return FINISHED
    if baseline_pass_finished(run_dir):
        return FINISHED
    if any((run_dir / name).exists() for name in _TRACES) or any(
        _has(run_dir, marker) for marker in markers
    ):
        return PARTIAL
    if any(run_dir.iterdir()):
        return PARTIAL
    return EMPTY


def why_partial(run_dir: Path) -> str:
    """One sentence naming what the partial directory holds, for the report."""
    run_dir = Path(run_dir)
    holds = [name for name in _TRACES if (run_dir / name).exists()]
    epochs = ""
    history = run_dir / "history.json"
    if history.is_file():
        try:
            rows = json.loads(history.read_text(encoding="utf-8"))
            epochs = f", {len(rows)} epoch(s) of history"
        except (OSError, ValueError):
            epochs = ", unreadable history"
    elif (run_dir / "history.csv").is_file():
        try:
            lines = (run_dir / "history.csv").read_text(encoding="utf-8").splitlines()
            epochs = f", {max(0, len(lines) - 1)} epoch(s) of history"
        except OSError:
            epochs = ""
    checkpoint = run_dir / "last.pt"
    resume_hint = f" Resume it explicitly with --resume {checkpoint}" if checkpoint.is_file() else ""
    kind, markers = run_kind(run_dir)
    missing = [marker for marker in markers if not _has(run_dir, marker)]
    return (
        f"{run_dir.name}: a {kind} with no {' or '.join(missing)}, so it never finished"
        f" (holds {', '.join(holds) or 'nothing'}{epochs}). It is not a result and will not be "
        f"picked up as the newest run.{resume_hint}"
    )


def _candidates(runs_root: Path, pattern: str = "*stage2-*") -> list[Path]:
    root = Path(runs_root)
    if not root.is_dir():
        return []
    return sorted(path for path in root.glob(pattern) if path.is_dir())


def finished_runs(
    runs_root: Path,
    *,
    pattern: str = "*stage2-*",
    family: str | None = None,
    seed: int | None = None,
    recipe: str | None = None,
) -> list[Path]:
    """Every finished run, oldest first, optionally for one family, seed and recipe.

    A run whose ``results.json`` records a different seed than the one asked for
    is left out: resuming another seed's checkpoint would report a run of a seed
    it was not trained with. A run that predates the field is kept, since there is
    nothing to contradict. When ``recipe`` is given, a run recorded under another
    recipe is left out too: a finished run of the same family and seed under a
    different recipe is not the run being asked for, and treating it as one skips
    training the approved recipe entirely.
    """
    chosen: list[Path] = []
    for path in _candidates(runs_root, pattern):
        if is_analysis(path):
            continue
        if classify(path) != FINISHED:
            continue
        summary = _summary(path)
        if summary is None:
            continue
        if family is not None and summary.get("family") not in (None, family):
            continue
        recorded = summary.get("seed")
        if seed is not None and recorded is not None and int(recorded) != int(seed):
            continue
        if recipe is not None:
            recorded_recipe = summary.get("recipe_fingerprint") or (
                summary.get("determinism") or {}
            ).get("recipe_fingerprint")
            if recorded_recipe != recipe:
                continue
        chosen.append(path)
    return chosen


def partial_runs(runs_root: Path, *, pattern: str = "*") -> list[Path]:
    """Every directory that looks like a run but has no completion marker of its type.

    The default covers every run type: a Stage 3 or Stage 4 directory is judged by
    its own marker, so it is not reported as interrupted for lacking
    ``results.json``. Callers that only care about training runs pass a narrower
    pattern.
    """
    return [
        path
        for path in _candidates(runs_root, pattern)
        if classify(path) in {PARTIAL, EMPTY}
    ]


def summarise_runs(runs_root: Path) -> dict[str, Any]:
    """Count the runs by what they are, so a total can never mean two things.

    Returns:
        ``{finished, interrupted, analysis_complete, analysis_interrupted,
        by_kind, line}``. ``finished`` and ``interrupted`` count training runs;
        the analysis directories are counted separately because a completed Stage 3
        measurement is a result even though it holds no checkpoint.
    """
    root = Path(runs_root)
    finished: list[Path] = []
    interrupted: list[Path] = []
    analysis_done: list[Path] = []
    analysis_lost: list[Path] = []
    by_kind: dict[str, int] = {}
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if not path.is_dir():
                continue
            kind, _markers = run_kind(path)
            by_kind[kind] = by_kind.get(kind, 0) + 1
            state = classify(path)
            if is_analysis(path):
                (analysis_done if state == FINISHED else analysis_lost).append(path)
            elif state == FINISHED:
                finished.append(path)
            else:
                interrupted.append(path)
    line = (
        f"{len(finished)} finished, {len(interrupted)} interrupted, "
        f"{len(analysis_done)} analysis runs complete"
    )
    if analysis_lost:
        line += f" ({len(analysis_lost)} analysis runs interrupted)"
    return {
        "finished": finished,
        "interrupted": interrupted,
        "analysis_complete": analysis_done,
        "analysis_interrupted": analysis_lost,
        "by_kind": by_kind,
        "line": line,
    }


def newest_finished(
    runs_root: Path,
    *,
    pattern: str = "*stage2-*",
    family: str | None = None,
    seed: int | None = None,
    recipe: str | None = None,
) -> Path | None:
    """The run to continue: the newest finished one, never a partial directory.

    A run that completed its budget is preferred over one the divergence guard
    stopped, because the completed one is the result; among equals, the newest
    wins, since a resumed session writes a later directory.
    """
    runs = finished_runs(runs_root, pattern=pattern, family=family, seed=seed, recipe=recipe)
    if not runs:
        return None
    completed = [path for path in runs if (_summary(path) or {}).get("budget_completed", True)]
    return (completed or runs)[-1]


def report_partials(
    runs_root: Path,
    *,
    pattern: str = "*",
    logger: logging.Logger | None = None,
) -> list[str]:
    """Say, once per directory, why a partial run was skipped. Returns the lines."""
    lines = [why_partial(path) for path in partial_runs(runs_root, pattern=pattern)]
    for line in lines:
        if logger is not None:
            logger.warning("%s", line)
        else:
            print(line)
    return lines


def matches(run_dir: Path, family: str | None, seed: int | None) -> bool:
    """Whether a run directory is a run of this family and seed."""
    summary = _summary(run_dir)
    if summary is None:
        return False
    if family is not None and summary.get("family") != family:
        return False
    recorded = summary.get("seed")
    return seed is None or recorded is None or int(recorded) == int(seed)


def names(paths: Iterable[Path]) -> Sequence[str]:
    """Directory names only, for a log line."""
    return [Path(path).name for path in paths]
