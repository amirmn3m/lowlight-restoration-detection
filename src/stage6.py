"""Stage 6: protocol B, the detector trained on ExDark.

This is protocol B of the proposal. Protocol A (Stages 1 and 3) applies a detector that has
never seen ExDark to the raw test frames and to the frames a restoration network produced,
so it measures what restoration does to a fixed instrument. Protocol B asks the question a
practitioner asks instead: **if the detector is trained on ExDark, does restoration still buy
anything?** For every arm - the original frames, and one arm per restoration family - a
detector of the configured architecture is trained on the ExDark training split, validated on
the validation split, and then evaluated once on the same 2,557-frame test split protocol A
reports, by the same scoring code, into the same row layout. Two protocols, two questions,
one table.

Where the stage sits:

* **Stage 2** trains the restoration networks. This stage consumes one checkpoint per family
  and turns it into an arm: every training and validation frame is restored with it once, and
  the detector is then trained on those frames.
* **Stage 3** is protocol A's measurement. This stage shares its evaluation path - the same
  :func:`src.evaluate._predict_records` over the same :class:`~src.evaluate.GroundTruthIndex`,
  the same :func:`src.evaluate.score_records` - and its test split, so a protocol-B row and a
  protocol-A row are the same quantity measured with differently trained detectors rather
  than two different measurements that happen to be in one table. It does not change what
  protocol A measures: Stage 3's code and rows are untouched.
* **Stage 4** is the statistics. A protocol-B row carries the columns Stage 4 reads
  (:data:`src.evaluate.RESULT_COLUMNS` first, in order), plus the training provenance a
  reader needs to tell the two protocols apart, so nothing has to be inferred from a file
  name.

What the training records, and why each piece is here:

* **The trainer's own numbers, once.** Ultralytics writes ``results.csv`` after every epoch -
  box, classification and distribution-focal (or, on YOLO26, L1) losses for the training and
  validation passes, precision, recall, mAP@0.5 and mAP@0.5:0.95, and the learning rates. That
  file is the history: :func:`history_rows` copies it into ``history.json`` and adds only the
  two sums the overfitting guard needs, and the figures are the trainer's own, so no number in
  this stage is recomputed a second way.
* **A per-epoch record that can be redrawn.** ``history.json`` and ``history.csv`` hold one
  record per epoch with the trainer's column names, so ``results.png`` can be regenerated
  from them without retraining.
* **Early stopping on the configured metric.** The trainer's own stopper is disabled
  (``patience=0``) and :class:`EarlyStopper` applies this project's patience and
  ``min_delta`` to the trainer's reported validation mAP@0.5:0.95, recording every decision
  in ``early_stopping.json``.
* **Weight decay and EMA.** Both are the trainer's own machinery, configured from
  ``stage2.optimizer``: the decay is passed to the trainer, and the EMA decay is set on the
  average the trainer keeps, so the checkpoint this stage evaluates is the averaged one.
* **The train/validation gap.** :func:`src.diagnostics.diagnose_training` reads the same
  history and its verdict is written into the run, so the run reports its own health.

Reproducibility and provenance: one fixed seed per run, recorded with the epochs, the
optimizer settings, the resolved config hash, the git commit, the digest of the checkpoint
the detector started from, and the membership digest of the frames it trained on.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import Config, ModelSpec, PreprocessSpec
from src.constants import EXDARK_CLASSES, EXDARK_TO_COCO_ID
from src.data.exdark_to_yolo import write_data_yaml
from src.diagnostics import diagnose_training
from src.evaluate import (
    GroundTruthIndex,
    VariantResult,
    _load_model,
    _predict_records,
    _read_image,
    results_frame,
    score_records,
    unify_frame,
)
from src.external import detector_weights_digest, verified_detector_weights
from src.logging_utils import write_frame_csv, write_json, write_text
from src.paths import record_path
from src.plots import _rows_to_columns, plot_detector_training_history
from src.preprocess import apply_preprocessing, describe as describe_preprocess
from src.provenance import sha256_file
from src.stage3 import RestorerTransform, _cell, _interval, load_restoration, row_label

__all__ = [
    "Arm",
    "CONTROL_ARMS",
    "EarlyStopper",
    "ExDarkClassSpace",
    "PROTOCOL_COLUMNS",
    "SPLITS",
    "STAGE6_SUBDIR",
    "Trial",
    "arm_slug",
    "build_smoke_dataset",
    "evaluate_trial",
    "history_columns",
    "history_rows",
    "materialise_arm",
    "membership_check",
    "plan_arms",
    "plan_trials",
    "read_results_csv",
    "table_markdown",
    "train_trial",
    "write_table_outputs",
]

#: Subdirectory of a run that holds this stage's own outputs (per-arm rows and figures).
STAGE6_SUBDIR = "stage6"

#: The splits an arm materialises. There is no test arm: every arm is evaluated on the raw
#: test frames, which is the only way the two protocols are the same measurement.
SPLITS: tuple[str, ...] = ("train", "val")

#: The control arms this project can build, from ``evaluation.preprocessing``. ``none`` is
#: the original frames; the other two are the training-free brightenings.
CONTROL_ARMS: tuple[str, ...] = ("none", "gamma", "clahe")

#: The trainer's own column for each number the run reports, so a key is written once.
METRIC_COLUMNS: dict[str, str] = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "map50": "metrics/mAP50(B)",
    "map50_95": "metrics/mAP50-95(B)",
}

#: The columns appended after :data:`src.evaluate.RESULT_COLUMNS` on a protocol-B row. The
#: first block of every row is exactly protocol A's layout, so the two concatenate; these
#: say which protocol the row came from and what trained the detector behind it.
PROTOCOL_COLUMNS: tuple[str, ...] = (
    "protocol",
    "arm",
    "arm_kind",
    "detector_seed",
    "restoration_seed",
    "train_run",
    "train_epochs",
    "best_epoch",
    "stopped_early",
    "train_checkpoint",
    "train_weights_sha256",
    "subset",
)


# ---------------------------------------------------------------------------
# the arms: what trains, and why that set
# ---------------------------------------------------------------------------


#: Anything that is not a letter or a digit becomes one underscore, so a label that carries a
#: threshold (``clahe(clip=2.0, tile=8)``) can name a directory on every filesystem.
_SLUG_UNSAFE = re.compile(r"[^0-9a-z]+")


def arm_slug(name: str, family: str | None, seed: int) -> str:
    """A directory-safe name for one arm, unique per detector seed.

    The seed is part of the name for every arm, not only a restoration one: two seeds of the
    same control arm are two different training runs, and a name that did not say so would put
    the second one's checkpoint in the first one's directory.
    """
    base = family if family is not None else _SLUG_UNSAFE.sub("_", name.strip().lower()).strip("_")
    return f"{base}_train{seed}"


@dataclass(frozen=True)
class Arm:
    """One condition the detector is trained under.

    Attributes:
        label: The name a row carries in its ``preprocessing`` column, in the convention the
            protocol it belongs to already uses: ``none``/``gamma(0.6)``/``clahe(...)`` for a
            control arm (Stage 1's naming) and ``ae(seed=0)`` for a restoration arm (Stage 3's).
        kind: ``control`` or ``restoration``.
        seed: The detector-training seed this arm's run is trained with.
        preprocess: The preprocessing recipe of a control arm; ``None`` for a restoration arm.
        family: The restoration family of a restoration arm, else ``None``.
        restoration_run: The Stage 2 run directory whose checkpoint restores this arm's frames.
        restoration_seed: The Stage 2 seed of that checkpoint.
    """

    label: str
    kind: str
    seed: int
    preprocess: PreprocessSpec | None = None
    family: str | None = None
    restoration_run: Path | None = None
    restoration_seed: int | None = None

    @property
    def slug(self) -> str:
        """Directory name for this arm."""
        if self.family is not None:
            return arm_slug("restoration", self.family, self.seed)
        return arm_slug(self.label, None, self.seed)

    def as_dict(self, root: Path | None = None) -> dict[str, Any]:
        """JSON-ready description, written to ``arms.json``."""
        base = Path(root) if root is not None else Path.cwd()
        return {
            "label": self.label,
            "slug": self.slug,
            "kind": self.kind,
            "seed": self.seed,
            "family": self.family,
            "restoration_seed": self.restoration_seed,
            "restoration_run": None
            if self.restoration_run is None
            else record_path(self.restoration_run, base),
            "preprocessing": None if self.preprocess is None else self.preprocess.name,
        }


def _preprocess_spec(cfg: Config, name: str) -> PreprocessSpec:
    """The configured preprocessing recipe with this name.

    Raises:
        ValueError: when ``evaluation.preprocessing`` does not define it.
    """
    for spec in cfg.evaluation.preprocessing:
        if spec.name == name:
            return spec
    known = ", ".join(spec.name for spec in cfg.evaluation.preprocessing)
    raise ValueError(
        f"stage6.arms names {name!r}, which evaluation.preprocessing does not define "
        f"(it defines {known})"
    )


def _stage2_run_family(run_dir: Path) -> tuple[str | None, int | None]:
    """The family and seed a Stage 2 run recorded, or ``(None, None)``."""
    try:
        payload = json.loads((Path(run_dir) / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(payload, dict):
        return None, None
    family = payload.get("family")
    seed = payload.get("seed")
    return (
        str(family) if family is not None else None,
        int(seed) if isinstance(seed, (int, float)) else None,
    )


def plan_arms(
    cfg: Config,
    runs_root: Path,
    logger: Any = None,
    *,
    checkpoints: Sequence[Path] | None = None,
) -> list[Arm]:
    """The arm list this run trains, from the config and the finished Stage 2 runs.

    The set is configuration, not code: ``stage6.arms`` names the control arms and
    ``stage6.families`` the restoration families, so cutting four arms to one is an edit to
    that file rather than a change here. Each restoration family resolves to the newest
    finished Stage 2 run of that family at ``stage6.restoration_seed``, which is the same
    selection rule Stage 3 uses, so both protocols train behind the same checkpoint.

    Args:
        cfg: Effective configuration.
        runs_root: Where the Stage 2 run directories live.
        logger: Logger, for the line naming each arm and where it came from.
        checkpoints: Stage 2 run directories to use instead of searching ``runs_root``, one
            per family. Their families are read from their own ``results.json``.

    Returns:
        One :class:`Arm` per control arm and per restoration family, in the config's order,
        each carrying ``cfg.stage6.seeds[0]`` as its detector seed. :func:`plan_trials`
        multiplies this by the seed list and the model list.

    Raises:
        ValueError: for a control arm the config does not define, or a family with no
            finished Stage 2 run.
    """
    from src.runs import newest_finished

    arms: list[Arm] = []
    seed = int(cfg.stage6.seeds[0]) if cfg.stage6.seeds else int(cfg.seed)
    for name in cfg.stage6.arms:
        spec = _preprocess_spec(cfg, name)
        arms.append(
            Arm(label=describe_preprocess(spec), kind="control", seed=seed, preprocess=spec)
        )
        if logger is not None:
            logger.info("arm %s: the raw frames, %s", describe_preprocess(spec), name)

    chosen: dict[str, Path] = {}
    if checkpoints:
        for path in checkpoints:
            family, _seed = _stage2_run_family(Path(path))
            if family is None:
                raise ValueError(
                    f"{path} holds no results.json naming a family, so it is not a finished "
                    "Stage 2 run and cannot restore an arm's frames"
                )
            chosen[family] = Path(path)
        missing = [name for name in cfg.stage6.families if name not in chosen]
        if missing:
            raise ValueError(
                f"no checkpoint was given for {', '.join(missing)}, which stage6.families "
                f"names. Pass one --checkpoints directory per family, or remove them from "
                "stage6.families."
            )
    else:
        for family in cfg.stage6.families:
            run = newest_finished(
                runs_root,
                pattern="*stage2-*",
                family=family,
                seed=int(cfg.stage6.restoration_seed),
            )
            if run is None:
                raise ValueError(
                    f"no finished Stage 2 run for family {family} at seed "
                    f"{cfg.stage6.restoration_seed} under {runs_root}, so the {family} arm "
                    "has nothing to restore its frames with. Train it first "
                    f"(python scripts/train_restoration.py --family {family} --seed "
                    f"{cfg.stage6.restoration_seed}), or drop it from stage6.families."
                )
            chosen[family] = run

    for family in cfg.stage6.families:
        run = chosen[family]
        _recorded_family, recorded_seed = _stage2_run_family(run)
        arms.append(
            Arm(
                label=row_label(family, int(recorded_seed or cfg.stage6.restoration_seed)),
                kind="restoration",
                seed=seed,
                family=family,
                restoration_run=Path(run),
                restoration_seed=int(recorded_seed or cfg.stage6.restoration_seed),
            )
        )
        if logger is not None:
            logger.info("arm %s: restored by the Stage 2 run %s", arms[-1].label, Path(run).name)
    return arms


@dataclass(frozen=True)
class Trial:
    """One training run: an arm, a detector and a seed."""

    arm: Arm
    model: ModelSpec

    @property
    def label(self) -> str:
        """``ae(seed=0) on yolo26s``, the way the tables and logs name it."""
        return f"{self.arm.label} on {self.model.name}"

    @property
    def slug(self) -> str:
        """Directory name: the detector first, so one detector's arms sort together."""
        return f"{self.model.name}__{self.arm.slug}"

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready description."""
        return {"label": self.label, "slug": self.slug, **self.arm.as_dict(), "model": self.model.name}


def plan_trials(cfg: Config, arms: Sequence[Arm]) -> list[Trial]:
    """The run set: every arm, times every configured detector, times every seed.

    The model list and the seed list are configuration (``stage6.models``, ``stage6.seeds``),
    so the number of training runs is a property of the config file rather than of this
    function.
    """
    by_name = {spec.name: spec for spec in cfg.baseline.models}
    trials: list[Trial] = []
    for seed in cfg.stage6.seeds:
        for arm in arms:
            for name in cfg.stage6.models:
                trials.append(
                    Trial(arm=dataclasses.replace(arm, seed=int(seed)), model=by_name[name])
                )
    return trials


# ---------------------------------------------------------------------------
# membership: the frames an arm trains on are the split's frames
# ---------------------------------------------------------------------------


def membership_check(cfg: Config, logger: Any = None) -> dict[str, Any]:
    """Prove the training and test trees hold the same frames as the rest of the pipeline.

    The 12-class tree this stage trains on and the COCO-space tree Stage 1 and Stage 3 score
    against are two conversions of one split, and nothing but this check keeps them one
    split: a conversion that ran after an exclusion was added would leave a frame in one tree
    and not the other, and protocol B would then train on a frame it tests on - the duplicate
    the exclusions exist to keep out.

    Returns:
        ``{"splits": {split: {"frames": n, "sha256": digest}}, "matches": bool, ...}``.

    Raises:
        RuntimeError: when the two trees disagree about any split, or either is missing.
    """
    splits: dict[str, Any] = {}
    problems: list[str] = []
    for split in ("train", "val", "test"):
        yolo = Path(cfg.paths.exdark_yolo) / "images" / split
        coco = Path(cfg.paths.exdark_coco) / "images" / split
        yolo_stems = {path.stem for path in yolo.iterdir() if path.is_file()} if yolo.is_dir() else set()
        coco_stems = {path.stem for path in coco.iterdir() if path.is_file()} if coco.is_dir() else set()
        if not yolo_stems:
            problems.append(f"the {split} split of {cfg.paths.exdark_yolo} holds no frames")
        digest = hashlib.sha256("\n".join(sorted(yolo_stems)).encode()).hexdigest()
        splits[split] = {
            "frames": len(yolo_stems),
            "sha256": digest,
            "coco_frames": len(coco_stems),
            "extra_in_training_tree": sorted(yolo_stems - coco_stems)[:5],
            "missing_from_training_tree": sorted(coco_stems - yolo_stems)[:5],
        }
        if yolo_stems != coco_stems:
            problems.append(
                f"the {split} split differs between the two converted trees: "
                f"{len(yolo_stems - coco_stems)} frame(s) only in the training tree, "
                f"{len(coco_stems - yolo_stems)} only in the COCO-space tree"
            )
    if problems:
        raise RuntimeError(
            "the trees protocol B trains on are not the split protocol A scores: "
            + "; ".join(problems)
            + ". Re-run scripts/convert_labels.py so both trees are conversions of the "
            "current split, then start again."
        )
    if logger is not None:
        logger.info(
            "membership: train %d, val %d, test %d frames, identical in both converted trees",
            splits["train"]["frames"],
            splits["val"]["frames"],
            splits["test"]["frames"],
        )
    return {"splits": splits, "matches": True}


# ---------------------------------------------------------------------------
# materialising one arm's frames
# ---------------------------------------------------------------------------


def _save_frame(path: Path, frame: np.ndarray) -> None:
    """Write one BGR frame as a lossless PNG, the way the rest of the project writes images.

    Pillow, not OpenCV: it is what the fixtures and the smoke builders already use, and its
    file handling is Python's own, so a Windows path with a non-ASCII character in it works.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame[:, :, ::-1]).save(path, format="PNG")


def arm_transform(
    arm: Arm,
    cfg: Config,
    device: str | torch.device,
    logger: Any = None,
) -> tuple[Callable[[np.ndarray], np.ndarray], Any]:
    """The callable that turns a raw ExDark frame into the frame this arm trains on.

    Every arm is reduced to ``stage3.working_size`` first, exactly as protocol A's control
    rows are, so the arms differ only in what the restorer or the preprocessing did to the
    pixels - not in the resolution they were resampled from.

    Returns:
        ``(transform, checkpoint)``. The checkpoint is ``None`` for a control arm.
    """
    working_size = int(cfg.stage3.working_size)

    if arm.kind == "restoration":
        if arm.restoration_run is None:
            raise ValueError(f"arm {arm.label} has no Stage 2 run to restore its frames with")
        model, checkpoint = load_restoration(
            Path(arm.restoration_run), "last", device, logger
        )
        restorer = RestorerTransform(
            model,
            device,
            amp=False,
            max_pixels=int(cfg.stage3.max_restore_pixels),
        )

        def restore(frame: np.ndarray) -> np.ndarray:
            return restorer(np.ascontiguousarray(unify_frame(frame, working_size)[0]))

        restore.restorer = restorer  # type: ignore[attr-defined]
        return restore, checkpoint

    spec = arm.preprocess
    if spec is None:  # pragma: no cover - a control arm is built with one
        raise ValueError(f"arm {arm.label} is a control arm with no preprocessing recipe")

    def preprocess(frame: np.ndarray) -> np.ndarray:
        return apply_preprocessing(unify_frame(frame, working_size)[0], spec)

    return preprocess, None


def materialise_arm(
    arm: Arm,
    cfg: Config,
    out_dir: Path,
    device: str | torch.device,
    logger: Any = None,
    *,
    limit: int = 0,
) -> dict[str, Any]:
    """Write one arm's training and validation frames, and the ``data.yaml`` that names them.

    The frames are written losslessly, one per source frame, at ``stage3.working_size``; the
    label files are copied unchanged, because a YOLO label is in normalised coordinates and
    therefore describes the same box at any resolution.

    Args:
        arm: The arm to materialise.
        cfg: Effective configuration.
        out_dir: Where the tree is written. It is created, and an existing tree is replaced.
        device: Device for the restoration pass.
        logger: Logger.
        limit: Materialise at most this many frames per split, for a smoke run. ``0`` means
            every frame.

    Returns:
        A manifest: the arm, the working size, the frame count per split, and a sha256 over
        each split's frame names, so two runs can show they trained on the same frames.
    """
    source = Path(cfg.paths.exdark_yolo)
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    transform, checkpoint = arm_transform(arm, cfg, device, logger)
    started = time.perf_counter()
    manifest: dict[str, Any] = {
        "arm": arm.label,
        "arm_slug": arm.slug,
        "kind": arm.kind,
        "working_size": int(cfg.stage3.working_size),
        "source": record_path(source, cfg.project_root),
        "splits": {},
        "frames": 0,
        "checkpoint": None
        if checkpoint is None
        else {
            "run": record_path(Path(arm.restoration_run or ""), cfg.project_root),
            "family": checkpoint.family,
            "seed": checkpoint.seed,
            "which": checkpoint.which,
            "epoch": checkpoint.epoch,
            "weights_sha256": checkpoint.weights_sha256,
        },
    }
    for split in SPLITS:
        images_dir = source / "images" / split
        labels_dir = source / "labels" / split
        if not images_dir.is_dir():
            raise RuntimeError(
                f"the {split} split is missing ({images_dir}); run scripts/convert_labels.py "
                "first, which writes both converted trees"
            )
        frames = sorted(path for path in images_dir.iterdir() if path.is_file())
        if limit:
            frames = frames[: int(limit)]
        if not frames:
            raise RuntimeError(
                f"the {split} split holds no frames ({images_dir}), so this arm has nothing "
                "to train or validate on"
            )
        for image_path in frames:
            frame = transform(_read_image(image_path))
            _save_frame(out_dir / "images" / split / f"{image_path.stem}.png", frame)
            label = labels_dir / f"{image_path.stem}.txt"
            if label.is_file():
                target = out_dir / "labels" / split / f"{image_path.stem}.txt"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(label, target)
        names = sorted(path.stem for path in frames)
        manifest["splits"][split] = {
            "frames": len(frames),
            "sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        }
        manifest["frames"] += len(frames)
    write_data_yaml(out_dir / "data.yaml", out_dir, EXDARK_CLASSES, SPLITS)
    manifest["seconds"] = round(time.perf_counter() - started, 1)
    restorer = getattr(transform, "restorer", None)
    if restorer is not None:
        manifest["restored_frames"] = int(restorer.images)
        manifest["restored_frames_changed"] = int(restorer.changed)
        manifest["restore_seconds"] = round(float(restorer.seconds), 1)
        manifest["restored_tiled_frames"] = int(restorer.tiled)
    if logger is not None:
        logger.info(
            "arm %s: %d frames materialised in %.1f s (%s)",
            arm.label,
            manifest["frames"],
            manifest["seconds"],
            ", ".join(f"{split} {entry['frames']}" for split, entry in manifest["splits"].items()),
        )
    return manifest


# ---------------------------------------------------------------------------
# training one arm
# ---------------------------------------------------------------------------


@dataclass
class EarlyStopper:
    """Stop when the validation metric has not improved for ``patience`` epochs.

    The trainer's own stopper is switched off (``patience=0``) so that this project's metric,
    patience and ``min_delta`` are the ones that decide, and so that the decision is recorded
    instead of only logged. It reads the trainer's own reported number - the same value
    ``results.csv`` holds - and never recomputes a metric.

    Attributes:
        patience: Epochs without an improvement larger than ``min_delta`` before stopping.
        min_delta: Improvement, in the metric's own units, that counts as an improvement.
        metric_key: The trainer's column for the metric, e.g. ``metrics/mAP50-95(B)``.
        records: One entry per epoch: the value, the best so far, and the epochs since it.
    """

    patience: int
    min_delta: float
    metric_key: str = METRIC_COLUMNS["map50_95"]
    records: list[dict[str, Any]] = field(default_factory=list)
    best: float | None = None
    best_epoch: int | None = None
    stopped_at: int | None = None
    reason: str = ""

    def __call__(self, trainer: Any) -> None:
        """The ``on_fit_epoch_end`` callback: record the epoch, and stop if it is time."""
        epoch = int(getattr(trainer, "epoch", 0)) + 1
        # The trainer calls this hook once more after the loop, for the final validation of
        # best.pt, with the epoch counter bumped one past the last trained epoch. That pass is
        # not an epoch: it would add a record no figure has a column for, and it would count
        # toward the patience a second time - which, on a run that stopped early, reports a
        # stop at an epoch the history does not contain. The trainer's own results file says
        # how many epochs were written, so it is what decides.
        completed = _completed_epochs(trainer)
        expected = completed if completed is not None else len(self.records)
        if epoch != expected:
            return
        metrics = getattr(trainer, "metrics", None) or {}
        raw = metrics.get(self.metric_key) if isinstance(metrics, Mapping) else None
        value = float(raw) if raw is not None else float("nan")
        if not math.isfinite(value):
            self.records.append({"epoch": epoch, "value": None, "best": self.best, "since_best": None})
            return
        improved = self.best is None or value > float(self.best) + float(self.min_delta)
        if improved:
            self.best = value
            self.best_epoch = epoch
        since = None if self.best_epoch is None else epoch - int(self.best_epoch)
        self.records.append(
            {"epoch": epoch, "value": value, "best": self.best, "since_best": since}
        )
        if self.best_epoch is not None and since is not None and since >= int(self.patience):
            self.stopped_at = epoch
            self.reason = (
                f"validation {self.metric_key} peaked at epoch {self.best_epoch} "
                f"({self.best:.4f}) and has not improved by more than {self.min_delta} for "
                f"{since} epochs, which is the configured patience of {self.patience}"
            )
            trainer.stop = True

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready record of the decision."""
        return {
            "metric": self.metric_key,
            "patience": int(self.patience),
            "min_delta": float(self.min_delta),
            "best_epoch": self.best_epoch,
            "best_value": self.best,
            "stopped_at_epoch": self.stopped_at,
            "stopped_early": self.stopped_at is not None,
            "reason": self.reason,
            "epochs": self.records,
        }


def _completed_epochs(trainer: Any) -> int | None:
    """How many epochs the trainer has written to its own results file, or ``None``.

    ``save_metrics`` appends the epoch's row before the ``on_fit_epoch_end`` hook runs, so this
    count is the trainer's own statement of which epoch just finished. ``None`` when the file
    cannot be read, which leaves the caller on its own counter.
    """
    csv_path = getattr(trainer, "csv", None)
    if csv_path is None:
        return None
    try:
        with Path(csv_path).open(encoding="utf-8") as handle:
            return max(0, sum(1 for _ in handle) - 1)
    except OSError:
        return None


def read_results_csv(path: Path) -> list[dict[str, Any]]:
    """The trainer's ``results.csv`` as one record per epoch.

    Column names are stripped (older releases write a leading space) and every value that
    parses as a number becomes a float, so the file reads the same whichever release wrote it.
    """
    frame = pd.read_csv(Path(path), skipinitialspace=True)
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame.to_dict("records")


def loss_columns(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    """The trainer's own training-loss and validation-loss columns, in its own order.

    Read from the file rather than hard-coded, because the detectors differ: YOLO26's trainer
    reports ``train/l1_loss`` where YOLO11's reports ``train/dfl_loss``, so a hard-coded list
    would silently drop a term from one detector's total.
    """
    if not rows:
        return [], []
    names = list(rows[0])
    train = [name for name in names if name.startswith("train/") and name.endswith("_loss")]
    val = [name for name in names if name.startswith("val/") and name.endswith("_loss")]
    return train, val


def history_rows(results_csv: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The per-epoch history: the trainer's own numbers, plus the two sums the guard reads.

    Nothing is recomputed: ``train_loss`` and ``val_loss`` are the sums of the trainer's own
    loss columns, and ``precision``/``recall``/``map50``/``map50_95`` are copies of its own
    metric columns under the names :mod:`src.diagnostics` reads. The raw columns are kept
    beside them, so a figure can be redrawn from this file alone.

    Returns:
        ``(rows, columns)``, where ``columns`` records which trainer columns were found.
    """
    rows = read_results_csv(results_csv)
    train_loss, val_loss = loss_columns(rows)
    for row in rows:
        row["train_loss"] = sum(float(row[name]) for name in train_loss if name in row)
        row["val_loss"] = sum(float(row[name]) for name in val_loss if name in row)
        for name, column in METRIC_COLUMNS.items():
            if column in row:
                row[name] = row[column]
        row["val_map50_95"] = row.get("map50_95")
        row["val_map50"] = row.get("map50")
        row["val_precision"] = row.get("precision")
        row["val_recall"] = row.get("recall")
    columns = {
        "train_loss_columns": train_loss,
        "val_loss_columns": val_loss,
        "metric_columns": {name: column for name, column in METRIC_COLUMNS.items() if rows and column in rows[0]},
        "epochs": len(rows),
    }
    return rows, columns


def history_columns(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    """The history in the shape :func:`src.diagnostics.diagnose_training` reads.

    ``diagnose_training`` looks for ``epoch``, ``train_loss``, ``val_loss`` and
    ``val_<metric>``; this hands it exactly those, from the same records the figures are drawn
    from, so the guard cannot read a column the run never wrote.
    """
    columns = _rows_to_columns(rows)
    # The trainer's own columns stay in, so a figure can be drawn from the same mapping the
    # guard reads and the two can never disagree about what the run recorded.
    for name, key in (
        ("val_map50_95", "map50_95"),
        ("val_map50", "map50"),
        ("val_precision", "precision"),
        ("val_recall", "recall"),
    ):
        columns[name] = columns.get(key, [])
    return {
        name: [
            float(value) if isinstance(value, (int, float)) else float("nan") for value in values
        ]
        for name, values in columns.items()
    }


def train_trial(
    trial: Trial,
    cfg: Config,
    data_yaml: Path,
    trial_dir: Path,
    device: str | torch.device,
    logger: Any = None,
    *,
    init: str | Path | None = None,
    epochs: int | None = None,
) -> dict[str, Any]:
    """Train one detector on one arm's frames, and record everything the run produced.

    Args:
        trial: The arm, detector and seed this run trains.
        cfg: Effective configuration; the training recipe is ``stage2``'s detector block.
        data_yaml: The arm's ``data.yaml``.
        trial_dir: Where the trainer writes. It becomes the trainer's ``save_dir``.
        device: Device string for the trainer.
        logger: Logger.
        init: A checkpoint or model yaml to start from, used instead of the configured,
            hash-verified detector weights. A smoke run passes a model yaml, because fetching
            and verifying the published checkpoint needs the network and the real detector.
        epochs: Epoch budget; ``None`` uses ``stage2.epochs``.

    Returns:
        The training record written to ``training.json``: epochs run, the early-stopping
        decision, the diagnosis, the digests of both checkpoints and the recipe.
    """
    os.environ.setdefault("ULTRALYTICS_SAFE_LOAD", "1")
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        raise RuntimeError(
            "ultralytics is not installed. Activate the project virtual environment and run "
            "'pip install -r requirements.txt'."
        ) from exc

    recipe = cfg.stage2
    budget = int(epochs if epochs is not None else recipe.epochs)
    stopper = EarlyStopper(
        patience=int(recipe.early_stopping.patience),
        min_delta=float(recipe.early_stopping.min_delta),
    )
    ema_record: dict[str, Any] = {}

    def configure_trainer(trainer: Any) -> None:
        """Honour this project's EMA settings on the average the trainer keeps."""
        ema = getattr(trainer, "ema", None)
        if ema is None:
            ema_record.update({"enabled": False, "reason": "the trainer built no EMA"})
            return
        if not recipe.optimizer.ema:
            ema.enabled = False
            ema_record.update({"enabled": False, "reason": "stage2.optimizer.ema is false"})
            return
        decay = float(recipe.optimizer.ema_decay)
        ema.decay = lambda updates: decay * (1 - math.exp(-updates / 2000))
        ema_record.update({"enabled": True, "decay": decay, "ramp_updates": 2000})

    trial_dir = Path(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    weights_path = None if init is not None else verified_detector_weights(str(trial.model.weights))
    start = Path(init) if init is not None else Path(weights_path if weights_path is not None else trial.model.weights)
    model = _load_model(str(start))
    if weights_path is not None:
        digest, digest_source = detector_weights_digest(trial.model.weights, model)
    else:
        digest, digest_source = detector_weights_digest(str(start), model)
    model.add_callback("on_pretrain_routine_end", configure_trainer)
    model.add_callback("on_fit_epoch_end", stopper)

    args = {
        "data": str(data_yaml),
        "epochs": budget,
        "imgsz": int(recipe.imgsz),
        "batch": int(recipe.batch),
        "device": str(device),
        "workers": int(cfg.num_workers),
        "seed": int(trial.arm.seed),
        "deterministic": bool(cfg.stage6.determinism),
        "amp": bool(cfg.stage6.amp),
        # This project's stopper decides; the trainer's own is off.
        "patience": 0,
        "optimizer": str(recipe.optimizer.name),
        "lr0": float(recipe.optimizer.lr0),
        "lrf": float(recipe.optimizer.lrf),
        "momentum": float(recipe.optimizer.momentum),
        "weight_decay": float(recipe.optimizer.weight_decay),
        "warmup_epochs": float(recipe.optimizer.warmup_epochs),
        "cos_lr": recipe.optimizer.schedule == "cosine",
        "mosaic": float(recipe.augmentation.mosaic),
        "mixup": float(recipe.augmentation.mixup),
        "scale": float(recipe.augmentation.scale),
        "translate": float(recipe.augmentation.translate),
        "fliplr": float(recipe.augmentation.fliplr),
        "flipud": float(recipe.augmentation.flipud),
        "hsv_h": float(recipe.augmentation.hsv_h),
        "hsv_s": float(recipe.augmentation.hsv_s),
        "hsv_v": float(recipe.augmentation.hsv_v),
        "project": str(trial_dir.parent),
        "name": trial_dir.name,
        "exist_ok": True,
        "plots": True,
        "val": True,
        "save_period": -1,
        "verbose": True,
    }
    started = time.perf_counter()
    model.train(**args)
    seconds = time.perf_counter() - started
    trainer = getattr(model, "trainer", None)
    save_dir = Path(getattr(trainer, "save_dir", trial_dir))
    results_csv = save_dir / "results.csv"
    if not results_csv.is_file():
        raise RuntimeError(
            f"the trainer finished without writing {results_csv}, so this run has no per-epoch "
            "history and nothing can be reported from it"
        )
    rows, columns = history_rows(results_csv)
    write_json(trial_dir / "history.json", rows)
    shutil.copyfile(results_csv, trial_dir / "history.csv")
    write_json(trial_dir / "early_stopping.json", stopper.as_dict())

    history = history_columns(rows)
    figure = plot_detector_training_history(
        history,
        trial_dir / "figures" / "fig_training_curves.png",
        title=f"{trial.label}: {len(rows)} epoch(s)",
    )
    diagnosis = diagnose_training(history, recipe.early_stopping)
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"
    record = {
        "stage": "stage6",
        "arm": trial.arm.label,
        "arm_kind": trial.arm.kind,
        "arm_slug": trial.arm.slug,
        "model": trial.model.name,
        "seed": int(trial.arm.seed),
        "epochs_budget": budget,
        "epochs_run": len(rows),
        "stopped_early": stopper.stopped_at is not None,
        "best_epoch": stopper.best_epoch,
        "best_metric": stopper.best,
        "metric": stopper.metric_key,
        "patience": int(recipe.early_stopping.patience),
        "min_delta": float(recipe.early_stopping.min_delta),
        "early_stopping": stopper.as_dict(),
        "ema": ema_record,
        "diagnosis": diagnosis.as_summary(),
        "diagnosis_warning": diagnosis.warning_text(),
        "history": {
            "file": "history.json",
            "csv": "history.csv",
            "columns": columns,
            "trainer_csv": record_path(results_csv, cfg.project_root),
        },
        "init": {
            "value": str(trial.model.weights) if weights_path is not None else str(start),
            "sha256": digest,
            "digest_source": digest_source,
            "verified": weights_path is not None,
        },
        "weights": {
            "best": record_path(best_weights, cfg.project_root) if best_weights.is_file() else None,
            "last": record_path(last_weights, cfg.project_root) if last_weights.is_file() else None,
        },
        "recipe": {
            "epochs": budget,
            "batch": int(recipe.batch),
            "imgsz": int(recipe.imgsz),
            "optimizer": str(recipe.optimizer.name),
            "lr0": float(recipe.optimizer.lr0),
            "lrf": float(recipe.optimizer.lrf),
            "momentum": float(recipe.optimizer.momentum),
            "weight_decay": float(recipe.optimizer.weight_decay),
            "warmup_epochs": float(recipe.optimizer.warmup_epochs),
            "schedule": str(recipe.optimizer.schedule),
            "ema": bool(recipe.optimizer.ema),
            "ema_decay": float(recipe.optimizer.ema_decay),
            "augmentation": {
                name: float(getattr(recipe.augmentation, name))
                for name in (
                    "mosaic",
                    "mixup",
                    "scale",
                    "translate",
                    "fliplr",
                    "flipud",
                    "hsv_h",
                    "hsv_s",
                    "hsv_v",
                )
            },
            "amp": bool(cfg.stage6.amp),
            "determinism": bool(cfg.stage6.determinism),
            "imgsz_note": "the network's square input; the frames were materialised at "
            f"{int(cfg.stage3.working_size)} px on the long side",
        },
        "trainer_args": record_path(save_dir / "args.yaml", cfg.project_root)
        if (save_dir / "args.yaml").is_file()
        else None,
        "seconds": round(seconds, 1),
        "figures": {
            **{
                name: record_path(save_dir / name, cfg.project_root)
                for name in KEPT_TRAINER_FILES
                if (save_dir / name).is_file()
            },
            **(
                {"training_curves": record_path(figure, cfg.project_root)}
                if figure is not None
                else {}
            ),
        },
    }
    write_json(trial_dir / "training.json", record)
    if logger is not None:
        logger.info(
            "arm %s: %d epoch(s) in %.0f s, best %s %.4f at epoch %s%s",
            trial.label,
            len(rows),
            seconds,
            stopper.metric_key,
            stopper.best if stopper.best is not None else float("nan"),
            stopper.best_epoch,
            " (early stop)" if stopper.stopped_at else "",
        )
        if record["diagnosis_warning"]:
            logger.warning("%s: %s", trial.label, record["diagnosis_warning"])
    return record


#: The trainer's own files this stage keeps, and what each is for. The figures the trainer
#: writes are kept as they are rather than redrawn: they are the trainer's own numbers.
KEPT_TRAINER_FILES: tuple[str, ...] = (
    "results.csv",
    "results.png",
    "BoxPR_curve.png",
    "BoxP_curve.png",
    "BoxR_curve.png",
    "BoxF1_curve.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "val_batch0_labels.jpg",
    "val_batch0_pred.jpg",
    "args.yaml",
)


# ---------------------------------------------------------------------------
# evaluating a trained detector on the test split
# ---------------------------------------------------------------------------


class ExDarkClassSpace:
    """A trained 12-class ExDark detector, read in the COCO label space protocol A scores in.

    The detector is trained on ExDark's own twelve classes, in ExDark's own order, because that
    is the task the thesis states. Protocol A's ground truth and scoring live in COCO index
    space, where a class is identified by its COCO id rather than by its position in a
    twelve-item list. This wrapper maps the one onto the other at the only place the two meet -
    the predictions - so the scoring code runs unchanged, and the two protocols' rows are the
    same quantity.
    """

    #: ExDark class index -> COCO class id, as one array so the mapping is a lookup.
    COCO_IDS = np.asarray([EXDARK_TO_COCO_ID[name] for name in EXDARK_CLASSES], dtype=np.int64)

    def __init__(self, model: Any) -> None:
        self.model = model

    def __getattr__(self, name: str) -> Any:
        """Everything else - ``names``, ``model``, ``info`` - is the detector's own."""
        return getattr(self.model, name)

    def predict(self, **kwargs: Any) -> list[Any]:
        """Run the detector, then rewrite each prediction's class into COCO space."""
        results = self.model.predict(**kwargs)
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            classes = boxes.cls.detach().cpu().numpy().astype(np.int64)
            limit = len(self.COCO_IDS)
            if classes.size and (int(classes.min()) < 0 or int(classes.max()) >= limit):
                worst = int(classes.max()) if int(classes.max()) >= limit else int(classes.min())
                raise ValueError(
                    f"the detector returned class index {worst}, outside the {limit} ExDark "
                    f"classes this adapter maps (0..{limit - 1}). Clipping it onto the last "
                    "class would report one class's box under another class's name."
                )
            mapped = self.COCO_IDS[classes]
            # ``Boxes.cls`` is a read-only property over the last column of ``data``, and the
            # predictions are inference tensors, which cannot be written in place. So the data
            # is copied, the copy's class column is rewritten, and the copy is installed: the
            # boxes, the scores and the timings are the detector's own, and only the label of
            # each box changes - from ExDark's class index to the COCO id that names it.
            data = boxes.data.clone()
            data[:, -1] = torch.as_tensor(mapped, dtype=data.dtype, device=data.device)
            boxes.data = data
        return results


def evaluate_trial(
    trial: Trial,
    cfg: Config,
    gt: GroundTruthIndex,
    weights: Path,
    device: str | torch.device,
    row_dir: Path,
    logger: Any = None,
    *,
    training: Mapping[str, Any] | None = None,
    subset: bool = False,
) -> tuple[VariantResult, dict[str, Any]]:
    """Score one trained detector on the test split, in protocol A's own row layout.

    The detector is run through :func:`src.evaluate._predict_records` and scored by
    :func:`src.evaluate.score_records`, which is the pair Stage 1 and Stage 3 use, so the row
    that comes out is the same measurement with a different instrument.

    Returns:
        ``(result, row)``. The row is what ``row.json`` holds; ``result`` carries the numbers
        :func:`src.evaluate.results_frame` writes.
    """
    model = _load_model(str(weights))
    adapter = ExDarkClassSpace(model)
    spec = trial.model
    geometry: dict[str, float] = {}
    records, speed = _predict_records(
        adapter,
        cfg,
        gt,
        _no_preprocess(),
        str(device),
        logger,
        label=trial.arm.label,
        working_size=int(cfg.stage3.working_size),
        geometry=geometry,
    )
    stem = trial.slug.replace("/", "_")
    result = score_records(
        records,
        spec=spec,
        label=trial.arm.label,
        stem=stem,
        model=model,
        cfg=cfg,
        gt=gt,
        logger=logger,
        run_dir=Path(row_dir),
        speed=speed,
    )
    digest = _file_digest(Path(weights))
    row: dict[str, Any] = {
        "stage": "stage6",
        "protocol": "B",
        "status": "ok",
        "model": spec.name,
        "role": spec.role,
        "preprocessing": result.preprocessing,
        "arm": trial.arm.label,
        "arm_kind": trial.arm.kind,
        "arm_slug": trial.arm.slug,
        "detector_seed": int(trial.arm.seed),
        "restoration_seed": trial.arm.restoration_seed,
        "family": trial.arm.family,
        "train_run": None
        if trial.arm.restoration_run is None
        else record_path(trial.arm.restoration_run, cfg.project_root),
        "train_checkpoint": str(cfg.stage6.checkpoint),
        "train_weights_sha256": digest,
        "train_weights": record_path(Path(weights), cfg.project_root),
        "images": result.images,
        "instances": result.instances,
        "subset": bool(subset),
        "map50": result.map50,
        "map50_ci": [result.map50_low, result.map50_high],
        "map50_95": result.map50_95,
        "map50_95_ci": [result.map50_95_low, result.map50_95_high],
        "working_size": int(cfg.stage3.working_size),
        "network_input_imgsz": int(cfg.baseline.imgsz),
        "frames_downscaled": int(geometry.get("frames_downscaled", 0)),
        "frames_kept_at_size": int(result.images) - int(geometry.get("frames_downscaled", 0)),
        "largest_source_area_px": int(geometry.get("largest_source_area_px", 0)),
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
        "training": dict(training or {}),
        "variant": result.as_dict(),
        "figures": result.figures,
    }
    return result, row


def _no_preprocess() -> PreprocessSpec:
    """The ``none`` recipe: the frame goes to the detector as it was read.

    Passed to :func:`_predict_records` because it takes a recipe even when the frames are
    already prepared; ``none`` is the one that leaves them alone.
    """
    return PreprocessSpec(name="none")


def _file_digest(path: Path) -> str:
    """sha256 of a file's bytes, so a row names the exact checkpoint it was measured with."""
    return sha256_file(Path(path))


def protocol_frame(result: VariantResult, row: Mapping[str, Any]) -> pd.DataFrame:
    """One row's ``results.csv``: protocol A's columns first, then this protocol's.

    The first :data:`src.evaluate.RESULT_COLUMNS` columns are exactly what Stage 1 and Stage 3
    write, so a protocol-B file concatenates with a protocol-A file and a reader can tell the
    two apart from the ``protocol`` column rather than from the file name.
    """
    frame = results_frame([result])
    for column in PROTOCOL_COLUMNS:
        frame[column] = row.get(column)
    return frame


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------


def table_rows(entries: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """One line per arm, detector and seed, with the delta against the control arm.

    The delta is a plain difference against the same detector's ``none`` arm at the same seed,
    which is the comparison the protocol asks for; it is not a confidence interval and the
    table does not present it as one. Stage 4 owns the statistics.
    """
    by_key: dict[tuple[str, int], Mapping[str, Any]] = {}
    for entry in entries:
        if entry.get("arm_kind") == "control" and entry.get("preprocessing") == "none":
            by_key[(str(entry.get("model")), int(entry.get("detector_seed") or 0))] = entry
    rows: list[dict[str, Any]] = []
    for entry in entries:
        control = by_key.get((str(entry.get("model")), int(entry.get("detector_seed") or 0)))
        delta = None
        if control is not None and control is not entry:
            try:
                delta = float(entry["map50_95"]) - float(control["map50_95"])
            except (KeyError, TypeError, ValueError):
                delta = None
        rows.append(
            {
                "arm": entry.get("preprocessing"),
                "detector": entry.get("model"),
                "kind": entry.get("arm_kind"),
                "detector": entry.get("model"),
                "seed": entry.get("detector_seed"),
                "map50": entry.get("map50"),
                "map50_95": entry.get("map50_95"),
                "map50_ci": _pair(entry.get("map50_ci")),
                "map50_95_ci": _pair(entry.get("map50_95_ci")),
                "epochs": (entry.get("training") or {}).get("epochs_run"),
                "best_epoch": (entry.get("training") or {}).get("best_epoch"),
                "stopped_early": (entry.get("training") or {}).get("stopped_early"),
                "delta_map50_95": delta,
                "subset": bool(entry.get("subset")),
            }
        )
    return pd.DataFrame(rows)


def _pair(pair: Any) -> list[float] | None:
    """A two-element interval as numbers, so the artifact holds what the table prints.

    The markdown formats it; ``stage6.json`` keeps it as two numbers, because a string
    ``"[0.0100, 0.1000]"`` is not a field any checker can compare a printed digit against.
    """
    try:
        low, high = pair
    except (TypeError, ValueError):
        return None
    return [float(low), float(high)]


def _pair_interval(pair: Any) -> str:
    """``[low, high]`` from a row's two-element interval, in Stage 3's own formatting."""
    try:
        low, high = pair
    except (TypeError, ValueError):
        return ""
    return _interval(low, high)


def table_markdown(frame: pd.DataFrame, *, notes: Sequence[str] = ()) -> str:
    """The table a reader opens first: mAP per arm, with its interval and its delta."""
    lines: list[str] = [
        "# Protocol B: the detector trained on ExDark",
        "",
        "One line per arm and detector. `delta` is the difference in mAP@0.5:0.95 against the",
        "same detector's `none` arm at the same seed; it is a difference, not an interval.",
        "",
        "| arm | kind | detector | seed | mAP@0.5 | mAP@0.5:0.95 | 95% interval | epochs | best epoch | stopped early | delta vs none |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in frame.iterrows():
        delta = row.get("delta_map50_95")
        lines.append(
            "| {arm} | {kind} | {detector} | {seed} | {map50} | {map50_95} | {ci} | {epochs} | "
            "{best_epoch} | {stopped} | {delta} |".format(
                arm=row.get("arm"),
                kind=row.get("kind"),
                detector=row.get("detector"),
                seed=row.get("seed"),
                map50=_cell(row.get("map50")),
                map50_95=_cell(row.get("map50_95")),
                ci=_pair_interval(row.get("map50_95_ci")),
                epochs=row.get("epochs"),
                best_epoch=row.get("best_epoch"),
                stopped="yes" if row.get("stopped_early") else "no",
                delta="n/a" if delta is None or (isinstance(delta, float) and math.isnan(delta)) else f"{delta:+.4f}",
            )
        )
    if notes:
        lines.append("")
        lines.extend(f"* {note}" for note in notes)
    return "\n".join(lines) + "\n"


def write_table_outputs(
    run_dir: Path,
    entries: Sequence[Mapping[str, Any]],
    frames: Sequence[pd.DataFrame],
    *,
    notes: Sequence[str] = (),
) -> dict[str, str]:
    """Write ``results.csv``, ``stage6_table.csv`` and ``stage6_table.md``.

    ``results.csv`` is every row's frame concatenated in :data:`PROTOCOL_COLUMNS` order, so it
    is the file a reader concatenates with a Stage 1 or Stage 3 file.
    """
    run_dir = Path(run_dir)
    combined = pd.concat(list(frames), ignore_index=True) if frames else None
    if combined is not None and not combined.empty:
        write_frame_csv(combined, run_dir / "results.csv")
    table = table_rows(entries)
    write_frame_csv(table, run_dir / "stage6_table.csv")
    write_text(run_dir / "stage6_table.md", table_markdown(table, notes=notes))
    return {
        "results_csv": str(run_dir / "results.csv"),
        "table_csv": str(run_dir / "stage6_table.csv"),
        "table_md": str(run_dir / "stage6_table.md"),
        # The rows the table was rendered from, for the run's own stage6.json: the claim index
        # matches a printed number against these rather than against the report it is in.
        "table_rows": table_records(table),
    }


def table_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The table as JSON rows, so a printed number has a field to be matched against."""
    return [_json_ready(row) for row in frame.to_dict("records")]


def _json_ready(row: Mapping[str, Any]) -> dict[str, Any]:
    """One table row as JSON: Python scalars, lists kept, a missing number as ``null``."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, (list, tuple)):
            out[key] = [float(item) for item in value]
        elif isinstance(value, bool):
            out[key] = value
        elif isinstance(value, (int, float)):
            out[key] = None if isinstance(value, float) and math.isnan(value) else float(value)
        else:
            out[key] = value
    return out


# ---------------------------------------------------------------------------
# a synthetic tree, so the whole stage can run without a GPU or the dataset
# ---------------------------------------------------------------------------


def build_smoke_dataset(root: Path, *, train: int = 8, val: int = 4, test: int = 4) -> dict[str, Any]:
    """Write a miniature ExDark-shaped YOLO tree, in both label spaces.

    It exists so that a reviewer can watch the stage work - materialise an arm, train a
    detector for an epoch, write its history, evaluate it and put the row in the table -
    without a GPU, the ExDark download or a Stage 2 run. The numbers it produces are
    meaningless: the frames are noise, the boxes are one fixed rectangle per frame.

    The tree is written in the layout the rest of the pipeline uses
    (``processed/exdark_yolo`` for the 12-class tree and ``processed/exdark_yolo_coco80`` for
    the COCO-space one), so the stage's own membership check and its evaluation read it the way
    they read a real conversion.

    Returns:
        ``{"root", "yolo", "coco", "splits": {split: frames}}``.
    """
    from src.constants import EXDARK_TO_COCO_ID

    root = Path(root)
    yolo = root / "processed" / "exdark_yolo"
    coco = root / "processed" / "exdark_yolo_coco80"
    # A smoke tree is scratch, and a second run has to produce the same tree as the first:
    # writing over whatever was there left the frames of the previous run in place, so the
    # counts drifted (ten training frames for an eight-frame plan) and a stale tree from
    # another builder made the membership check compare two different splits.
    for tree in (yolo, coco):
        if tree.exists():
            shutil.rmtree(tree)
    plan = {"train": int(train), "val": int(val), "test": int(test)}
    #: One class per split, so a prediction can be traced to the label it should match.
    class_id = {"train": 5, "val": 5, "test": 5}
    rng = np.random.default_rng(20261216)
    for split, count in plan.items():
        for index in range(count):
            stem = f"smoke_{split}_{index:02d}"
            frame = rng.integers(24, 64, size=(96, 96, 3), dtype=np.uint8)
            for tree, label in ((yolo, class_id[split]), (coco, EXDARK_TO_COCO_ID[EXDARK_CLASSES[class_id[split]]])):
                _save_frame(tree / "images" / split / f"{stem}.png", frame)
                target = tree / "labels" / split / f"{stem}.txt"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"{label} 0.5 0.5 0.4 0.3\n", encoding="utf-8")
    write_data_yaml(yolo / "data.yaml", yolo, EXDARK_CLASSES, ("train", "val", "test"))
    write_data_yaml(coco / "data.yaml", coco, EXDARK_CLASSES, ("train", "val", "test"))
    return {"root": str(root), "yolo": str(yolo), "coco": str(coco), "splits": plan}
