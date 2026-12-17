"""Protocol B's per-image records: the pass Stage 6 measures but does not keep.

Stage 6 trains one detector per arm and scores it once on the test split, through
:func:`src.evaluate._predict_records` and :func:`src.evaluate.score_records` - the same pair
Stage 3 uses - so a protocol-B row and a protocol-A row are one quantity measured with two
instruments. What it does not do is *keep* the per-image records: :func:`src.stage6.evaluate_trial`
hands the records straight to ``score_records``, which writes the aggregate tables, and the
records die with the call. Stage 3 keeps them: :func:`src.stage3.collect_records` caches one
chunk of detections per ``stage3.chunk_images`` frames, and ``run_stage3.py`` writes
``per_image.json`` pointing at those chunks. That file is what makes Stage 4's paired tests one
pair per frame instead of one pair per seed.

This module is the missing half of Stage 6. For each trained detector a Stage 6 run left behind,
it re-runs inference over the same test frames through the same chunked, resumable cache, and
writes the same ``per_image.json`` and the same chunks. Nothing is re-scored by different code
and no aggregate number is recomputed a second way: the row this pass produces carries the mAP
:func:`src.evaluate.score_records` gives for the same detections, and it records the mAP the
Stage 6 row reported beside it, so a disagreement between the two is visible in the run rather
than assumed away.

Why inference is re-run instead of recovered: the records were never written. The four trained
detectors exist and their digests match the runs (each row recorded the sha256 of the checkpoint
it scored, and :func:`trained_arms` checks the file on disk against it), so the detections can be
reproduced exactly; the alternative - a Stage 6 that caches on every training run - would change
a stage whose four rows are already published.

What the rows are, in the shape the readers expect:

* ``per_image.json`` carries one entry per arm, with the keys ``run_stage3.py`` writes
  (``detector``, ``preprocessing``, ``family``, ``seed``, ``images``, ``cache``, ``kind``), so
  :func:`src.stage3.per_image_row_label`, :func:`src.stage3.read_row_records` and
  ``scripts/run_stats.py`` read it without a special case. The control arm - the detector
  trained on the original frames - is recorded with ``kind: "baseline"``, because that is what
  it is to every restoration arm: the row the difference is taken against. The extra keys this
  protocol adds (``protocol``, ``detector_seed``, ``restoration_seed``, ``train_weights_sha256``)
  are ignored by those readers and say what trained the instrument.
* Each row's chunks live beside its ``row.json`` in the run directory, exactly as Stage 3 keeps
  them, and ``row.json`` is the same dictionary :func:`src.stage3.write_row_outputs` writes.

One difference is deliberate and recorded in every row: for protocol B the replicate unit is the
*detector* seed, because each restoration arm is one trained detector, while for protocol A it is
the *restoration* seed. ``seed`` therefore carries the detector seed here, and ``restoration_seed``
carries the Stage 2 seed whose checkpoint restored that arm's training frames.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from src.config import Config, ModelSpec
from src.evaluate import (
    GroundTruthIndex,
    VariantResult,
    _load_model,
    score_records,
    strata_frame,
)
from src.logging_utils import write_frame_csv, write_json
from src.paths import record_path, resolve_recorded_path
from src.provenance import sha256_file
from src.stage3 import (
    FRAME_PATH_VERSION,
    SIZE_MULTIPLE,
    collect_records,
    per_image_index,
    with_geometry,
)
from src.stage6 import ExDarkClassSpace, _no_preprocess, protocol_frame

__all__ = [
    "CACHE_FOLDER",
    "EVAL_SUBDIR",
    "TrainedArm",
    "arm_cache_dir",
    "arm_entries",
    "arm_fingerprint",
    "cached_row",
    "measure_arm",
    "newest_stage6_run",
    "row_frame",
    "run_notes",
    "spec_by_name",
    "table_markdown",
    "table_rows",
    "trained_arms",
    "write_row",
]

#: Where a Stage 6 run keeps one evaluation directory per trained detector.
EVAL_SUBDIR = "eval"

#: Where this pass keeps its row caches, under the ``outputs/cache`` tree the other caches
#: live in. Not inside the Stage 6 run: that run is a finished measurement and this pass does
#: not touch it. Not inside this pass's own run directory either, because a run directory is
#: created fresh every time: a cache that moved with it could never be resumed, and the whole
#: point of the chunking is that an interrupted pass continues where it stopped.
CACHE_FOLDER = "stage6b"


@dataclass(frozen=True)
class TrainedArm:
    """One detector a Stage 6 run trained, and everything needed to re-measure it.

    Attributes:
        label: The value the row carries in ``preprocessing``: ``none`` for the control arm,
            ``ae(seed=0)`` for a restoration arm.
        slug: Directory name for this arm inside this run.
        kind: ``baseline`` for a control arm, ``restoration`` for a family arm - the two
            values ``per_image.json`` uses, so the statistics can tell them apart.
        family: The restoration family, or ``None`` for a control arm.
        detector: The detector's configured name (``yolo26s``).
        detector_seed: The seed the detector was trained with. This protocol's replicate unit.
        restoration_seed: The Stage 2 seed whose checkpoint restored this arm's training
            frames, or ``None`` for a control arm.
        restoration_run: That Stage 2 run directory, as the Stage 6 row recorded it.
        weights: The trained checkpoint, resolved on this machine.
        weights_sha256: Its digest, as the Stage 6 row recorded it and re-checked here.
        source_row: The Stage 6 ``row.json`` this arm is re-measured from.
    """

    label: str
    slug: str
    kind: str
    family: str | None
    detector: str
    detector_seed: int
    restoration_seed: int | None
    restoration_run: str | None
    weights: Path
    weights_sha256: str
    source_row: Mapping[str, Any]


def newest_stage6_run(runs_root: str | Path) -> Path | None:
    """The newest Stage 6 run that trained and evaluated at least one detector.

    The run directories are named ``<timestamp>_stage6``, so the last name in sort order is
    the newest. A directory without ``stage6.json`` was interrupted before its table was
    written, and one with no ``eval/`` row has no trained detector to re-measure, so neither
    is a candidate.

    Args:
        runs_root: The directory the grid writes its run directories into.

    Returns:
        The newest usable run directory, or ``None`` when there is none.
    """
    candidates = [
        path
        for path in sorted(Path(runs_root).glob("*_stage6"))
        if (path / "stage6.json").is_file()
        and any((path / EVAL_SUBDIR).glob("*/row.json"))
    ]
    return candidates[-1] if candidates else None


def arm_cache_dir(
    cfg: Config, source_run: Path, arm: TrainedArm, *, limit: int = 0
) -> Path:
    """Where one arm's chunks, ``row.json``, ``results.csv`` and figures are kept.

    Keyed by the Stage 6 run's name and the arm, so a second pass over the same run finds the
    first one's chunks and reuses every finished row. A ``--limit`` pass gets a directory of its
    own: its frames are a prefix of the split, its fingerprint therefore differs from the full
    pass's, and the two would otherwise keep clearing each other's chunks.

    Args:
        cfg: Effective configuration, for where ``outputs/`` is.
        source_run: The Stage 6 run whose detectors are being re-measured.
        arm: The arm this directory belongs to.
        limit: The frame limit of this pass, or ``0`` for the whole split.

    Returns:
        The directory, which may not exist yet.
    """
    root = Path(cfg.outputs.runs_root).parent / "cache" / CACHE_FOLDER / Path(source_run).name
    if limit:
        root = root / f"limit{int(limit)}"
    return root / arm.slug


def _source_rows(run_dir: Path) -> list[Path]:
    """Every ``row.json`` under a Stage 6 run's ``eval/``, in arm order."""
    return sorted((Path(run_dir) / EVAL_SUBDIR).glob("*/row.json"))


def spec_by_name(cfg: Config, name: str) -> ModelSpec:
    """The configured detector spec with this name.

    Raises:
        ValueError: when ``baseline.models`` does not name it, which would mean a Stage 6 row
            was measured with a detector this configuration no longer describes.
    """
    for spec in cfg.baseline.models:
        if spec.name == name:
            return spec
    known = ", ".join(spec.name for spec in cfg.baseline.models)
    raise ValueError(
        f"the Stage 6 rows name the detector {name!r}, which baseline.models does not define "
        f"(it defines {known}). Re-measuring it under another detector's spec would label the "
        "row with an instrument that did not produce it."
    )


def trained_arms(
    run_dir: Path, cfg: Config, logger: Any = None
) -> list[TrainedArm]:
    """The trained detectors one Stage 6 run left behind, with their checkpoints verified.

    The Stage 6 rows are the record of which weights produced which numbers: each row names
    the checkpoint it evaluated and the sha256 of that file. A re-measurement is only the same
    measurement if the bytes are the same, so the digest is re-taken here and a checkpoint that
    does not match its row stops the pass instead of quietly scoring another model under this
    arm's name.

    Args:
        run_dir: A Stage 6 run directory.
        cfg: Effective configuration, for the detector specs and the project root.
        logger: Where each arm and its checkpoint are named.

    Returns:
        One :class:`TrainedArm` per row, in the order the run wrote them.

    Raises:
        FileNotFoundError: when the run holds no evaluation row.
        RuntimeError: when a row's checkpoint is missing, or is not the file the row scored.
    """
    run_dir = Path(run_dir)
    rows = _source_rows(run_dir)
    if not rows:
        raise FileNotFoundError(
            f"{run_dir} holds no {EVAL_SUBDIR}/*/row.json, so it has no trained detector to "
            "re-measure. Run scripts/run_stage6.py first, or point --stage6-run at the run "
            "whose arms were trained."
        )
    arms: list[TrainedArm] = []
    for path in rows:
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"{path} cannot be parsed as a Stage 6 row ({type(exc).__name__}). A row that "
                "will not parse is a partial write; re-run that arm rather than measuring a "
                "detector this pass cannot identify."
            ) from exc
        if not isinstance(row, dict) or not row.get("train_weights"):
            raise RuntimeError(
                f"{path} records no trained checkpoint, so the detector it scored cannot be "
                "re-measured. It was written by a run that stopped before training finished."
            )
        recorded = str(row.get("train_weights_sha256") or "")
        weights = resolve_recorded_path(str(row["train_weights"]), cfg.project_root)
        if not weights.is_file():
            raise RuntimeError(
                f"the {row.get('preprocessing')} arm's checkpoint is not on this machine "
                f"({weights}). The Stage 6 row records it relative to the project root, so the "
                "checkpoint has to be under outputs/runs/ of this clone; copy it back from the "
                "run archive, or re-run that arm."
            )
        digest = sha256_file(weights)
        if recorded and digest != recorded:
            raise RuntimeError(
                f"the checkpoint for the {row.get('preprocessing')} arm is not the file the "
                f"Stage 6 row scored: {weights} hashes to {digest[:12]} and the row records "
                f"{recorded[:12]}. Re-measuring it would put a different detector's numbers "
                "under this arm's name."
            )
        family = row.get("family")
        seed = row.get("detector_seed")
        arms.append(
            TrainedArm(
                label=str(row.get("preprocessing") or row.get("arm") or path.parent.name),
                slug=str(row.get("arm_slug") or path.parent.name),
                # The control arm is this protocol's comparison baseline, exactly as the
                # frozen detector's raw-frame row is protocol A's: the row every restoration
                # arm is subtracted from. `kind` is what makes run_stats take the difference.
                kind="baseline" if row.get("arm_kind") == "control" else "restoration",
                family=None if family is None else str(family),
                detector=str(row.get("model")),
                detector_seed=int(seed) if isinstance(seed, (int, float)) else int(cfg.seed),
                restoration_seed=row.get("restoration_seed"),
                restoration_run=row.get("train_run"),
                weights=Path(weights),
                weights_sha256=recorded or digest,
                source_row=row,
            )
        )
        if logger is not None:
            logger.info(
                "arm %s: %s, checkpoint %s (sha256 %s...)",
                arms[-1].label,
                arms[-1].kind,
                arms[-1].weights,
                arms[-1].weights_sha256[:12],
            )
    return arms


def arm_fingerprint(
    cfg: Config,
    spec: ModelSpec,
    arm: TrainedArm,
    chunk_images: int,
    *,
    gt_sha256: str,
    frames: str = "",
) -> dict[str, Any]:
    """Everything that would make an existing chunk wrong if it changed.

    The same idea as :func:`src.stage3.cache_fingerprint`, and deliberately not that function:
    there the variable that must invalidate the cache is a *restorer's* weights, family and
    epoch, and here it is a *detector's* trained weights, which a Stage 3 row never has. What
    the two share - the pixel path version, the label digest, the frame digest and every
    detector setting - is written with the same names, so a reader comparing the two
    fingerprints sees which part of the recipe moved.

    Args:
        cfg: Effective configuration; the detector settings come from it.
        spec: The detector's configured name, role and weights.
        arm: The arm whose checkpoint the chunks were produced with.
        chunk_images: Images per chunk, which decides where the chunk boundaries fall.
        gt_sha256: Digest of the labels the detections are scored against.
        frames: Digest of the frame pixels the detections were made on.

    Returns:
        The fingerprint, written into the row and beside the chunks.
    """
    if not arm.weights_sha256:
        raise ValueError("a checkpoint without a weights hash cannot be cached")
    if not gt_sha256:
        raise ValueError("a cache fingerprint needs the hash of the labels it was scored against")
    return {
        "protocol": "B",
        "frame_path": FRAME_PATH_VERSION,
        # The instrument, by digest: the trained detector, not the COCO file it started from.
        "weights_sha256": arm.weights_sha256,
        "ground_truth_sha256": gt_sha256,
        "frames_sha256": str(frames),
        "detector": spec.name,
        "imgsz": int(cfg.baseline.imgsz),
        "conf": float(cfg.baseline.conf),
        "iou": float(cfg.baseline.iou),
        "max_det": int(getattr(cfg.baseline, "max_det", 0)),
        "batch": int(cfg.baseline.batch),
        "split": str(cfg.baseline.split),
        "chunk_images": int(chunk_images),
        "working_size": int(getattr(cfg.stage3, "working_size", 0)),
        "size_multiple": SIZE_MULTIPLE,
    }


def cached_row(path: Path, fingerprint: Mapping[str, Any], images: int) -> dict[str, Any] | None:
    """The row already measured there, when it still describes this measurement.

    A resumed pass reuses a finished row instead of re-running its inference. The two things
    that decide whether the stored row is still this row are the fingerprint (the weights, the
    labels, the frames and every detector setting) and the frame count; anything else - a
    rewritten figure, a new log line - does not change what was measured.
    """
    if not Path(path).is_file():
        return None
    try:
        row = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(row, dict):
        return None
    if row.get("cache_fingerprint") != dict(fingerprint):
        return None
    if int(row.get("images", -1)) != int(images):
        return None
    return row


def measure_arm(
    arm: TrainedArm,
    cfg: Config,
    gt: GroundTruthIndex,
    device: str,
    row_dir: Path,
    logger: Any,
    *,
    chunk_images: int,
    fingerprint: Mapping[str, Any],
    resume: bool = True,
    subset: bool = False,
    stage6_run: Path | None = None,
) -> tuple[VariantResult, dict[str, Any]]:
    """Detect every test frame with one trained detector and score the row.

    The work is Stage 3's, called rather than re-implemented: :func:`src.stage3.collect_records`
    runs the chunked, resumable cache over the same frames through
    :func:`src.evaluate._predict_records`, and :func:`src.evaluate.score_records` turns the
    records into a row. The only thing this function adds is what protocol B has that protocol
    A does not - a trained detector instead of a frozen one, and the provenance of the training
    run that produced it.

    Args:
        arm: The trained detector to measure.
        cfg: Effective configuration.
        gt: Ground truth of the frames to measure, in order.
        device: Torch device string.
        row_dir: Where this arm's chunks, ``row.json`` and figures are written.
        logger: Logger.
        chunk_images: Images per cached chunk.
        fingerprint: :func:`arm_fingerprint` for this arm and these frames, computed once by
            the caller so the resume check and the measurement cannot disagree about it.
        resume: Reuse chunks already on disk.
        subset: Whether ``gt`` is a prefix of the test split rather than all of it.
        stage6_run: The Stage 6 run this arm came from, recorded in the row.

    Returns:
        The scored row and the dictionary written to ``row.json``.
    """
    spec = spec_by_name(cfg, arm.detector)
    model = _load_model(str(arm.weights))
    adapter = ExDarkClassSpace(model)
    row_dir = Path(row_dir)
    fingerprint = dict(fingerprint)
    geometry: dict[str, float] = {}
    records, speed, chunks = collect_records(
        adapter,
        cfg,
        gt,
        None,
        device,
        logger,
        cache_dir=row_dir,
        chunk_images=chunk_images,
        resume=resume,
        fingerprint=fingerprint,
        label=arm.label,
        # The frames are the raw test frames: protocol B varies the detector's training data,
        # not the pixels it is shown at test time. `none` is the recipe that leaves a frame
        # alone, which is what every arm of this protocol measures on.
        spec=_no_preprocess(),
        working_size=int(getattr(cfg.stage3, "working_size", 0)),
    )
    # The geometry is filled by `collect_records` from the frames it read, and it is read from
    # the frames either way - a fully resumed row reports the same counts a computed one does.
    geometry["frames_downscaled"] = chunks.get("frames_downscaled", 0)
    geometry["largest_source_area_px"] = chunks.get("largest_source_area_px", 0)
    result = score_records(
        records,
        spec=spec,
        label=arm.label,
        stem=arm.slug,
        model=model,
        cfg=cfg,
        gt=gt,
        logger=logger,
        run_dir=row_dir,
        speed=speed,
    )
    source = arm.source_row
    recorded_map50 = source.get("map50")
    row: dict[str, Any] = {
        "stage": "stage6b",
        "protocol": "B",
        "status": "ok",
        "model": spec.name,
        "role": spec.role,
        "preprocessing": result.preprocessing,
        "arm": source.get("arm"),
        "arm_kind": source.get("arm_kind"),
        "arm_slug": arm.slug,
        "detector_seed": int(arm.detector_seed),
        "restoration_seed": arm.restoration_seed,
        "family": arm.family,
        # The Stage 3 row layout's own names for the same two facts, so the readers that were
        # written against protocol A's rows - run_stats' seed-level points among them - find
        # what they ask for without a branch.
        "seed": int(arm.detector_seed),
        "checkpoint": source.get("train_checkpoint"),
        "restoration_run": arm.restoration_run,
        "train_run": arm.restoration_run,
        "train_checkpoint": source.get("train_checkpoint"),
        "train_weights": record_path(arm.weights, cfg.project_root),
        "train_weights_sha256": arm.weights_sha256,
        "source_run": None if stage6_run is None else record_path(stage6_run, cfg.project_root),
        "source_row": record_path(
            Path(stage6_run) / EVAL_SUBDIR / arm.slug / "row.json"
            if stage6_run is not None
            else Path(arm.slug),
            cfg.project_root,
        ),
        "images": result.images,
        "instances": result.instances,
        "subset": bool(subset),
        "map50": result.map50,
        "map50_ci": [result.map50_low, result.map50_high],
        "map50_95": result.map50_95,
        "map50_95_ci": [result.map50_95_low, result.map50_95_high],
        # What the Stage 6 row reported for the same detector on the same frames. Two numbers
        # that should agree, kept side by side so a disagreement is a line in the run rather
        # than something a reader has to notice for themselves.
        "map50_source": recorded_map50,
        "map50_source_delta": (
            None
            if not isinstance(recorded_map50, (int, float))
            else round(float(result.map50) - float(recorded_map50), 6)
        ),
        "working_size": int(getattr(cfg.stage3, "working_size", 0)),
        "network_input_imgsz": int(cfg.baseline.imgsz),
        "frames_downscaled": int(geometry.get("frames_downscaled", 0)),
        "frames_kept_at_size": int(result.images) - int(geometry.get("frames_downscaled", 0)),
        "largest_source_area_px": int(geometry.get("largest_source_area_px", 0)),
        "chunk_images": int(chunk_images),
        "chunks": chunks,
        "cache_fingerprint": fingerprint,
        "speed": {key: round(value, 3) for key, value in speed.items()},
        "settings": {
            "split": str(cfg.baseline.split),
            "imgsz": int(cfg.baseline.imgsz),
            "conf": float(cfg.baseline.conf),
            "iou": float(cfg.baseline.iou),
            "max_det": int(getattr(cfg.baseline, "max_det", 0)),
            "bootstrap_iterations": int(cfg.evaluation.bootstrap_iterations),
            "bootstrap_confidence": float(cfg.evaluation.bootstrap_confidence),
            "bootstrap_seed": int(cfg.evaluation.bootstrap_seed),
        },
        "variant": result.as_dict(),
        "figures": result.figures,
    }
    # Where the row's own files go, recorded in the row so a later pass finds them without
    # rebuilding the path: `arm_entries` reads the cache from here, and `run_stats.py` reads
    # the row back from beside it.
    row["results_csv"] = record_path(row_dir / "results.csv", cfg.project_root)
    row["results_strata_csv"] = record_path(row_dir / "results_strata.csv", cfg.project_root)
    if row["map50_source_delta"] is not None and abs(row["map50_source_delta"]) > 1e-4:
        logger.warning(
            "%s: this pass measures mAP@0.5 %.5f where the Stage 6 row reported %.5f. The same "
            "detector on the same frames should give the same number; the difference is "
            "recorded in row.json as map50_source_delta rather than dropped.",
            arm.label,
            result.map50,
            float(recorded_map50),
        )
    return result, row


def write_row(result: VariantResult, row: dict[str, Any], row_dir: Path) -> dict[str, str]:
    """Write one arm's ``row.json``, ``results.csv`` and ``results_strata.csv``.

    The frame is :func:`src.stage6.protocol_frame`'s - protocol A's columns first, then this
    protocol's - with the geometry stamped onto every line, which is what
    :func:`src.stage3.write_row_outputs` does for protocol A's rows. The two stages' files
    therefore concatenate, and the geometry guard in ``run_stats.py`` has a column to read.
    """
    row_dir = Path(row_dir)
    row_dir.mkdir(parents=True, exist_ok=True)
    results_csv = row_dir / "results.csv"
    strata_csv = row_dir / "results_strata.csv"
    write_frame_csv(with_geometry(protocol_frame(result, row), row), results_csv)
    write_frame_csv(strata_frame([result]), strata_csv)
    row_path = row_dir / "row.json"
    write_json(row_path, row)
    return {
        "row_json": str(row_path),
        "results_csv": str(results_csv),
        "results_strata_csv": str(strata_csv),
    }


def row_frame(row: Mapping[str, Any], root: str | Path) -> pd.DataFrame:
    """One row's ``results.csv`` as a frame, so the run's table is their concatenation."""
    recorded = row.get("results_csv")
    if recorded:
        candidate = resolve_recorded_path(str(recorded), root)
        if Path(candidate).is_file():
            return pd.read_csv(candidate)
    return pd.DataFrame()


def arm_entries(rows: Sequence[Mapping[str, Any]], cfg: Config) -> list[dict[str, Any]]:
    """The ``per_image.json`` entries for these rows, in the shape Stage 3 writes.

    One entry per arm: the detector, the label, the family, the seed, the frame count, the
    cache directory relative to the project root, and whether the row is a baseline or a
    restoration arm. The last field is what lets ``run_stats.py`` take the difference at all -
    a run whose index records no baseline has nothing to subtract from - and the two extra
    keys say which seed is which, because this protocol has two.

    Args:
        rows: The rows this pass wrote, each carrying ``results_csv``.
        cfg: Effective configuration, for the project root a path is recorded against.

    Returns:
        The entries, in row order.
    """
    entries: list[dict[str, Any]] = []
    for row in rows:
        cache = Path(resolve_recorded_path(str(row["results_csv"]), cfg.project_root)).parent
        entries.append(
            {
                "detector": str(row["model"]),
                "preprocessing": str(row["preprocessing"]),
                "family": row.get("family"),
                "seed": row.get("seed"),
                "images": int(row.get("images", 0)),
                "cache": record_path(cache, cfg.project_root),
                "kind": "baseline" if row.get("arm_kind") == "control" else "restoration",
                "protocol": "B",
                "detector_seed": row.get("detector_seed"),
                "restoration_seed": row.get("restoration_seed"),
                "train_weights_sha256": row.get("train_weights_sha256"),
            }
        )
    return entries


def index(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The ``per_image.json`` payload, built by the function Stage 3 builds it with."""
    return per_image_index(list(entries))


def run_notes(
    rows: Sequence[Mapping[str, Any]],
    *,
    source_run: Path | None,
    subset: bool,
) -> list[str]:
    """What a reader has to know before quoting a number from this pass.

    Args:
        rows: The rows this pass wrote.
        source_run: The Stage 6 run they were re-measured from.
        subset: Whether the frames are a prefix of the test split.

    Returns:
        The notes, in the order the table prints them.
    """
    notes = [
        "Every arm was measured on the same test frames protocol A reports, by the same "
        "chunked detector loop and the same scoring code, so each row here is the same "
        "quantity as its Stage 6 row.",
    ]
    if source_run is not None:
        notes.append(f"Re-measured from the trained detectors of {Path(source_run).name}.")
    deltas = [
        (str(row.get("preprocessing")), float(row["map50_source_delta"]))
        for row in rows
        if isinstance(row.get("map50_source_delta"), (int, float))
    ]
    if deltas:
        worst = max(deltas, key=lambda item: abs(item[1]))
        notes.append(
            "Each row records the mAP the Stage 6 row reported for the same detector "
            f"(map50_source); the largest difference is {worst[1]:+.6f} on {worst[0]}."
        )
    if subset:
        notes.append(
            "THIS RUN IS A SUBSET. Its rows are marked subset in results.csv, in their "
            "row.json and in per_image.json. No number here is a result."
        )
    return notes


# ---------------------------------------------------------------------------
# the table: one line per arm, and what the re-measurement says about itself
# ---------------------------------------------------------------------------


def table_rows(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """One line per arm, with the delta against the control arm at the same seed.

    The delta is a plain difference of mAP@0.5:0.95 against the arm trained on the original
    frames, which is the comparison protocol B asks for; it is not a confidence interval and
    the table does not present it as one. Stage 4 owns the statistics - this table exists so
    that the pass can be read without opening four ``row.json`` files.
    """
    rows = sorted(rows, key=lambda row: (row.get("arm_kind") != "control", str(row.get("preprocessing"))))
    controls: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        if row.get("arm_kind") == "control" and row.get("preprocessing") == "none":
            controls[int(row.get("detector_seed") or 0)] = row
    lines: list[dict[str, Any]] = []
    for row in rows:
        control = controls.get(int(row.get("detector_seed") or 0))
        delta = None
        if control is not None and control is not row:
            try:
                delta = float(row["map50_95"]) - float(control["map50_95"])
            except (KeyError, TypeError, ValueError):
                delta = None
        lines.append(
            {
                "arm": row.get("preprocessing"),
                "kind": row.get("arm_kind"),
                "detector": row.get("model"),
                "seed": row.get("detector_seed"),
                "map50": row.get("map50"),
                "map50_95": row.get("map50_95"),
                "delta_map50_95": delta,
                "images": row.get("images"),
                "stage6_map50": row.get("map50_source"),
                "stage6_delta": row.get("map50_source_delta"),
            }
        )
    return pd.DataFrame(lines)


def table_markdown(frame: pd.DataFrame, *, notes: Sequence[str] = ()) -> str:
    """The table a reader opens first: mAP per arm, and the difference against ``none``."""
    lines = [
        "# Protocol B, per-image records",
        "",
        "One line per arm, measured on the test split with the detector that arm trained.",
        "`delta` is mAP@0.5:0.95 against the `none` arm - the detector trained on the original",
        "frames - at the same seed. `stage6` is the mAP@0.5 the Stage 6 run reported for the same",
        "detector; the two should agree, and a difference is a finding rather than a rounding.",
        "",
        "| arm | kind | detector | seed | mAP@0.5 | mAP@0.5:0.95 | delta | images | stage6 mAP@0.5 | difference |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in frame.to_dict("records"):
        lines.append(
            "| {arm} | {kind} | {detector} | {seed} | {map50} | {map50_95} | {delta} | "
            "{images} | {stage6} | {difference} |".format(
                arm=entry.get("arm"),
                kind=entry.get("kind"),
                detector=entry.get("detector"),
                seed=entry.get("seed"),
                map50=_number(entry.get("map50"), 4),
                map50_95=_number(entry.get("map50_95"), 4),
                delta=_signed(entry.get("delta_map50_95")),
                images=entry.get("images"),
                stage6=_number(entry.get("stage6_map50"), 4),
                difference=_signed(entry.get("stage6_delta"), digits=6),
            )
        )
    if notes:
        lines.append("")
        for note in notes:
            lines.append(f"* {note}")
    return "\n".join(lines) + "\n"


def _number(value: Any, digits: int) -> str:
    """A metric as the table prints it, or a dash when the row does not carry one.

    A missing value reaches here as ``None`` from a row dict and as ``NaN`` from the frame
    built over those dicts, and a table that printed "+nan" for the control arm's own delta
    read as a measurement rather than as the absence of one.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    return "-" if math.isnan(number) else f"{number:.{digits}f}"


def _signed(value: Any, digits: int = 4) -> str:
    """A difference with its sign, or a dash when there is none to print."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    return "-" if math.isnan(number) else f"{number:+.{digits}f}"
