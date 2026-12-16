#!/usr/bin/env python
"""Train a detector on ExDark for protocol B, and score it on the test split.

Protocol A (Stages 1 and 3) runs a detector that has never seen ExDark on raw and restored
frames. This script runs protocol B: for each arm - the original frames, and one arm per
restoration family - a detector is trained on the ExDark training split, validated on the
validation split, and then evaluated once on the same test split protocol A reports, by the
same scoring code, into the same row layout. One run directory, one table, every figure and
every per-epoch record inside it.

Examples
--------
    # the default run set: the original frames and the three restoration families, yolo26s
    python scripts/run_stage6.py

    # one arm, one family, a short budget
    python scripts/run_stage6.py --override 'stage6.arms=[none]' \\
        --override 'stage6.families=[ae]' --epochs 30

    # the reference detector as a second set of rows
    python scripts/run_stage6.py --override 'stage6.models=[yolo26s, yolo11s]'

    # a smoke run: a synthetic tree, one epoch, CPU, a minute or two, no GPU and no dataset
    python scripts/run_stage6.py --smoke
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.evaluate import build_ground_truth, strata_frame  # noqa: E402
from src.logging_utils import write_frame_csv, write_json  # noqa: E402
from src.paths import record_path, resolve_recorded_path  # noqa: E402
from src.runtime import enable_determinism, resolve_device, seed_everything  # noqa: E402
from src.stage3 import slice_ground_truth  # noqa: E402
from src.stage6 import (  # noqa: E402
    build_smoke_dataset,
    evaluate_trial,
    materialise_arm,
    membership_check,
    plan_arms,
    plan_trials,
    protocol_frame,
    train_trial,
    write_table_outputs,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage6.yaml"))
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        default=None,
        metavar="RUN_DIR",
        help=(
            "Stage 2 run directories to restore the arms' frames with, one per family "
            "(default: the newest finished run of each configured family under outputs/runs)"
        ),
    )
    parser.add_argument("--device", default=None, help="cuda, cuda:0 or cpu")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="training epochs per arm (default: stage2.epochs)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help=(
            "evaluate on the first N test frames only. The row is marked as a subset in "
            "results.csv, in its row.json and in the table, so it cannot be read as a result"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-train and re-evaluate arms that already finished in this run directory",
    )
    parser.add_argument(
        "--keep-frames",
        action="store_true",
        help="keep each arm's materialised frames instead of deleting them after training",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "run the whole stage on a synthetic tree in a temporary root, on the CPU, with a "
            "tiny epoch count: no GPU, no ExDark download, no Stage 2 run needed"
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="where the datasets live (default: <project>/data; --smoke uses <root>/smoke)",
    )
    return parser.parse_args(argv)


def smoke_overrides(args: argparse.Namespace) -> list[str]:
    """The overrides a smoke run needs: a synthetic tree, a CPU, one epoch, a small image.

    The smoke tree is written under ``<data-root>/smoke`` and its runs under
    ``<data-root>/smoke/outputs``, so a one-epoch run on four synthetic frames can never sit
    in ``outputs/runs`` looking like a result.
    """
    base = (
        Path(args.data_root).expanduser().resolve()
        if args.data_root is not None
        else (ROOT / "data")
    )
    # A directory of its own under the smoke root: run_grid's smoke writes a different
    # synthetic tree at ``<data-root>/smoke`` (four frames, its own raw classlist), and two
    # smoke runs sharing one tree left this stage comparing its eight frames against the
    # other builder's split list and stopping on a membership mismatch.
    smoke = base / "smoke" / "stage6"
    items = [
        f"paths.data_root={smoke.as_posix()}",
        f"outputs.root={(smoke / 'outputs').as_posix()}",
        "device=cpu",
        "num_workers=0",
        "stage2.epochs=1",
        "stage2.batch=4",
        "stage2.imgsz=96",
        "baseline.imgsz=96",
        "baseline.batch=4",
        "stage6.amp=false",
        # The bootstrap is a real measurement at 500 resamples; a smoke run is a plumbing
        # check, and its interval is printed as the subset it is.
        "evaluation.bootstrap_iterations=25",
        "evaluation.strata_bootstrap_iterations=10",
        # The committed exclusion list names ten frames of the real ExDark download. A
        # synthetic tree holds none of them, and src/data/exclusions.py refuses a list whose
        # frames are not in the split rather than applying the half it recognises, so a smoke
        # run names no list at all: its frames have no duplicates. run_grid's smoke carries the
        # same override; without it this stage's smoke stopped in build_ground_truth as soon as
        # a raw smoke tree from a grid smoke was on disk.
        'data.exdark.exclusions_file=""',
    ]
    if args.checkpoints:
        # A smoke run with a checkpoint exercises the restoration arm too, and only for the
        # families it was given.
        families = sorted(
            {
                str(json.loads((Path(path) / "results.json").read_text(encoding="utf-8"))["family"])
                for path in args.checkpoints
            }
        )
        items.append("stage6.families=[" + ", ".join(families) + "]")
    else:
        # No Stage 2 run is part of a smoke check, so the restoration arms are the one thing
        # it does not exercise unless a checkpoint is given.
        items.append("stage6.families=[]")
    return items


def _load_json(path: Path) -> dict[str, Any]:
    """A JSON object from a file, or an empty one when it is not there."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def main(argv: Sequence[str] | None = None) -> int:
    """Train every arm, evaluate every trained detector, and write the table."""
    args = parse_args(argv)
    overrides = list(args.override)
    if args.device is not None:
        overrides.append(f"device={args.device}")
    if args.smoke:
        overrides += smoke_overrides(args)
    cfg = read_config(_namespace_with_overrides(args, overrides))

    if args.smoke:
        built = build_smoke_dataset(Path(cfg.paths.data_root))
        print(f"smoke tree: {built['root']} ({built['splits']})")

    context = start_run(cfg, "stage6")
    logger = context.logger
    run_dir = context.run_dir
    device = str(resolve_device(cfg.device, logger))
    seed_everything(int(cfg.seed))
    if cfg.stage6.determinism:
        enable_determinism(logger)

    membership = membership_check(cfg, logger)
    write_json(run_dir / "membership.json", membership)
    gt = build_ground_truth(cfg, logger)
    if args.limit:
        gt = slice_ground_truth(gt, 0, int(args.limit))
        logger.info("a subset row: the first %d test frames only", args.limit)

    arms = plan_arms(cfg, Path(cfg.outputs.runs_root), logger, checkpoints=args.checkpoints)
    trials = plan_trials(cfg, arms)
    write_json(
        run_dir / "arms.json",
        {
            "arms": [arm.as_dict(cfg.project_root) for arm in arms],
            "trials": [trial.as_dict() for trial in trials],
            "models": list(cfg.stage6.models),
            "seeds": list(cfg.stage6.seeds),
            "checkpoint": str(cfg.stage6.checkpoint),
            "smoke": bool(args.smoke),
            "subset": bool(args.limit or args.smoke),
        },
    )
    logger.info(
        "%d arm(s) x %d detector(s) x %d seed(s) = %d training run(s)",
        len(arms),
        len(cfg.stage6.models),
        len(cfg.stage6.seeds),
        len(trials),
    )

    entries: list[dict[str, Any]] = []
    frames: list[Any] = []
    frame_records: list[dict[str, Any]] = []
    started = time.perf_counter()

    for index, trial in enumerate(trials, start=1):
        logger.info("=" * 78)
        logger.info("run %d/%d: %s", index, len(trials), trial.label)
        logger.info("=" * 78)
        train_dir = run_dir / "train" / trial.slug
        eval_dir = run_dir / "eval" / trial.slug
        training = _load_json(train_dir / "training.json")
        row = _load_json(eval_dir / "row.json")
        if not args.force and training and row:
            logger.info("%s: already finished in this run directory, reusing it", trial.label)
        else:
            if args.force or not training:
                frames_dir = run_dir / "frames" / trial.slug
                manifest = materialise_arm(
                    trial.arm, cfg, frames_dir, device, logger, limit=args.limit
                )
                frame_records.append(manifest)
                write_json(run_dir / "frames.json", frame_records)
                training = train_trial(
                    trial,
                    cfg,
                    frames_dir / "data.yaml",
                    train_dir,
                    device,
                    logger,
                    init=f"{trial.model.name}.yaml" if args.smoke else None,
                    epochs=args.epochs,
                )
                if not (cfg.stage6.keep_frames or args.keep_frames):
                    shutil.rmtree(frames_dir, ignore_errors=True)
            weights = _checkpoint_path(training, train_dir, str(cfg.stage6.checkpoint))
            if weights is None:
                raise RuntimeError(
                    f"{trial.label}: the training run recorded no {cfg.stage6.checkpoint} "
                    f"checkpoint under {train_dir}, so there is nothing to evaluate"
                )
            result, row = evaluate_trial(
                trial,
                cfg,
                gt,
                weights,
                device,
                eval_dir,
                logger,
                training=training,
                subset=bool(args.limit or args.smoke),
            )
            row["results_csv"] = record_path(eval_dir / "results.csv", cfg.project_root)
            row["results_strata_csv"] = record_path(
                eval_dir / "results_strata.csv", cfg.project_root
            )
            write_frame_csv(protocol_frame(result, row), eval_dir / "results.csv")
            write_frame_csv(strata_frame([result]), eval_dir / "results_strata.csv")
            write_json(eval_dir / "row.json", row)
        entries.append(row)
        frames.append(_row_frame(row))

    notes = _notes(cfg, args, membership)
    paths = write_table_outputs(run_dir, entries, frames, notes=notes)
    summary = {
        "stage": "stage6",
        "protocol": "B",
        "arms": [arm.label for arm in arms],
        "trials": len(trials),
        "rows": len(entries),
        "checkpoint": str(cfg.stage6.checkpoint),
        "subset": bool(args.limit or args.smoke),
        "smoke": bool(args.smoke),
        "seconds": round(time.perf_counter() - started, 1),
        "membership": {split: entry["frames"] for split, entry in membership["splits"].items()},
        "table": {key: value for key, value in paths.items() if key != "table_rows"},
        "table_rows": paths["table_rows"],
        "results": [
            {
                "arm": entry.get("preprocessing"),
                "model": entry.get("model"),
                "seed": entry.get("detector_seed"),
                "map50": entry.get("map50"),
                "map50_95": entry.get("map50_95"),
                "epochs": (entry.get("training") or {}).get("epochs_run"),
            }
            for entry in entries
        ],
    }
    write_json(run_dir / "stage6.json", summary)
    finish_run(context, summary)
    print(paths["table_md"])
    return 0


def _namespace_with_overrides(args: argparse.Namespace, overrides: list[str]) -> argparse.Namespace:
    """A copy of the arguments carrying the effective override list."""
    clone = argparse.Namespace(**vars(args))
    clone.override = overrides
    return clone


def _checkpoint_path(training: dict[str, Any], train_dir: Path, which: str) -> Path | None:
    """The trained checkpoint to evaluate, from the training record or from disk."""
    recorded = (training.get("weights") or {}).get(which)
    if recorded:
        resolved = resolve_recorded_path(str(recorded), ROOT)
        if Path(resolved).is_file():
            return Path(resolved)
    candidate = Path(train_dir) / "weights" / f"{which}.pt"
    return candidate if candidate.is_file() else None


def _notes(cfg: Any, args: argparse.Namespace, membership: dict[str, Any]) -> list[str]:
    """What a reader has to know before quoting a line of the table."""
    notes = [
        f"Every arm was evaluated on the same {membership['splits']['test']['frames']}-frame "
        "test split protocol A reports, by the same scoring code.",
        f"Checkpoint evaluated: {cfg.stage6.checkpoint} (the best validation mAP@0.5:0.95 "
        "epoch, or the epoch training stopped at).",
    ]
    if args.limit or args.smoke:
        notes.append(
            "THIS RUN IS A SUBSET OR A SMOKE RUN. Its rows are marked subset in results.csv, "
            "in their row.json and in this table. No number here is a result."
        )
    if args.smoke:
        notes.append(
            "The detector was initialised from a model yaml rather than the published COCO "
            "checkpoint, and the frames are synthetic: this run proves the plumbing, nothing "
            "about restoration."
        )
    return notes


def _row_frame(row: dict[str, Any]) -> Any:
    """A row's ``results.csv`` as a frame, so a resumed session concatenates the same table."""
    import pandas as pd

    recorded = row.get("results_csv")
    if recorded:
        candidate = resolve_recorded_path(str(recorded), ROOT)
        if Path(candidate).is_file():
            return pd.read_csv(candidate)
    return pd.DataFrame()


if __name__ == "__main__":  # pragma: no cover - entry point
    raise SystemExit(main())
