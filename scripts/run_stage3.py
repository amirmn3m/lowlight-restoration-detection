#!/usr/bin/env python
"""Measure the frozen detector on ExDark frames restored by a Stage 2 checkpoint.

One command produces one row: a checkpoint goes in, and the row that comes out is
the detector's mAP on the frames that checkpoint restored, scored by the Stage 1
protocol and written in the baseline table's own columns. Point it at several
checkpoints and it produces the whole grid, one row per checkpoint per detector.

The expensive half - restoring 2,563 frames and detecting on them - is cached per
chunk next to the checkpoint that produced it, so a session that ends early
resumes at the chunk it was in. The cheap half - scoring, the figures and the
table - is recomputed every time, which is why a run over a full cache takes
seconds.

Examples
--------
    # one checkpoint, one row, the primary detector
    python scripts/run_stage3.py --checkpoints outputs/runs/20261212-214356_stage2-ae

    # the whole grid: every finished Stage 2 run under outputs/runs
    python scripts/run_stage3.py

    # both detectors, from the best-by-validation checkpoints
    python scripts/run_stage3.py --checkpoint best --models yolo26s yolo11s

    # a smoke test: the first 12 test images, no cache, no cross-check
    python scripts/run_stage3.py --checkpoints outputs/runs/<stamp>_stage2-ae \\
        --limit 12 --no-cache --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.constants import check_coco_names  # noqa: E402
from src.external import EXTERNAL_FAMILIES, build_external, weights_cache_dir  # noqa: E402
from src.evaluate import _load_model, build_ground_truth, results_frame  # noqa: E402
from src.logging_utils import write_frame_csv, write_json, write_text  # noqa: E402
from src.paths import is_inside, record_path  # noqa: E402
from src.preflight import APPROVED_RECIPE_FINGERPRINT  # noqa: E402
from src.preprocess import describe as describe_preprocess  # noqa: E402
from src.runtime import resolve_device, seed_everything  # noqa: E402
from src.stage3 import (  # noqa: E402
    GEOMETRY_COLUMNS,
    STAGE3_SUBDIR,
    UnmeasurableArmsError,
    aggregate_table,
    baseline_cache_dir,
    cache_fingerprint,
    ground_truth_sha256,
    collect_baseline_records,
    compare_baseline_rows,
    discover_restoration_runs,
    load_arms,
    load_restoration,
    published_checkpoint,
    blend_label,
    measure_row,
    per_image_index,
    result_frame,
    with_geometry,
    reproduce_baseline_row,
    slice_ground_truth,
    table_markdown,
    write_row_outputs,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage3.yaml"))
    parser.add_argument(
        "--external",
        nargs="+",
        default=[],
        choices=list(EXTERNAL_FAMILIES),
        help=(
            "also measure these published external arms (zero_dce, retinexformer). Their "
            "weights are fetched and hash-verified, their licence is recorded on every row, "
            "and amp is forced off for them whatever the config says."
        ),
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        default=None,
        metavar="RUN_DIR",
        help="Stage 2 run directories to measure (default: every finished run under outputs/runs)",
    )
    parser.add_argument(
        "--any-recipe",
        action="store_true",
        help=(
            "measure every finished Stage 2 run whatever recipe it was trained with. Off by "
            "default: a run of another recipe is skipped and named, because the withdrawn "
            "amp-on runs must not enter a table beside the re-measured ones."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        choices=("last", "best"),
        default=None,
        help="which checkpoint of each run to measure (default: stage3.checkpoint)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="NAME",
        help="detectors to run (default: the primary one from configs/stage1.yaml)",
    )
    parser.add_argument(
        "--blend",
        action="store_true",
        help=(
            "also measure the alpha-blend dose response: one row per value in "
            "stage3.blend_alphas, the detector on alpha*restored + (1-alpha)*raw. "
            "alpha 1.0 is the plain row and is measured once, not twice."
        ),
    )
    parser.add_argument("--device", default=None, help="cuda, cuda:0 or cpu")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="measure only the first N test images; a smoke test, marked as a subset",
    )
    parser.add_argument(
        "--chunk-images",
        type=int,
        default=None,
        help="images per cached chunk (default: stage3.chunk_images)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="where chunks and row outputs go (default: <stage2 run>/stage3)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="keep nothing next to the checkpoints; every row is recomputed from image one",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="ignore cached chunks and rows and recompute them",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-measure a row even when its row.json is already there",
    )
    parser.add_argument(
        "--no-cross-check",
        action="store_true",
        help="skip re-scoring the row's detections with Ultralytics' metric",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help=(
            "do not put the control rows (none, gamma, clahe) at the top of the table. They are "
            "re-measured by this run at the working size; a Stage 1 run is only a comparison target"
        ),
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="run only the baseline per-image pass (the records Stage 4 pairs on) and "
             "stop: chunked and resumable, no Stage 2 checkpoint needed. Use it to "
             "produce or repair outputs/cache/stage3-baseline without measuring rows.",
    )
    parser.add_argument(
        "--no-baseline-per-image",
        action="store_true",
        help=(
            "skip measuring the none/gamma/clahe variants per image; Stage 4 then has no "
            "descriptive image-level rows against those baselines, while the seed-level "
            "headline is unaffected"
        ),
    )
    parser.add_argument(
        "--exact-baseline-check",
        action="store_true",
        help=(
            "require the recomputed baseline rows to match Stage 1 to 1e-9 instead of "
            "within the documented tolerance; for a proof on one machine, not for a run"
        ),
    )
    parser.add_argument(
        "--allow-baseline-mismatch",
        action="store_true",
        help=(
            "downgrade a baseline reproduction that does not match Stage 1 to a warning "
            "instead of stopping the run"
        ),
    )
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help=(
            "read a Stage 2 checkpoint with weights_only=False. Only for this project's own "
            "checkpoints written before the RNG state was stored in plain form (before "
            "2026-12-15): a checkpoint is a pickle, so this runs whatever the file contains"
        ),
    )
    return parser.parse_args(argv)


def _row_dir(
    args: argparse.Namespace,
    run_dir: Path,
    detector: str,
    which: str,
    fallback: Path,
    alpha: float = 1.0,
    arm: str | None = None,
) -> Path:
    """Where one row's cache, figures and JSON live.

    Every axis a row varies on has to be in this path, or two rows share one directory and the
    second overwrites the first. A blended row gets its own directory for exactly that reason
    (two alphas are two pixel paths with two fingerprints). A published arm needs its own too:
    every external family's ``run_dir`` is the same weights cache, so a path built from
    ``run_dir.name`` alone resolved zero_dce and retinexformer to one directory - the second
    arm's fingerprint deleted the first arm's chunks, both rows wrote the same ``row.json`` and
    ``results.csv``, and the run's own results.csv carried the second arm twice with the first
    arm's numbers missing. Stage 3's in-memory table looked right, so the file that lied was the
    one the paper reads.
    """
    suffix = "" if float(alpha) == 1.0 else f"__alpha{float(alpha):g}"
    if args.no_cache:
        return fallback / "rows" / f"{arm or run_dir.name}__{detector}__{which}{suffix}"
    # A published arm's run_dir is the weights cache, which is ~/.cache and dies with the
    # session. Its rows go under outputs/cache/stage3-external instead, so the Drive copy
    # carries them and per_image.json does not point at a path the next session cannot see.
    # Resolved and compared as paths, not as strings: on Windows one directory has many
    # spellings (a different case, forward slashes), and a prefix compare answered False
    # for the weights cache, which put an external arm's chunks in ~/.cache instead of
    # the run's own outputs/cache where the Drive copy carries them.
    if is_inside(run_dir, weights_cache_dir()):
        base = args.cache_dir or (
            fallback / "cache" / "stage3-external" / str(arm or run_dir.name)
        )
    else:
        base = args.cache_dir or (run_dir / STAGE3_SUBDIR)
    return base / f"{detector}__{which}{suffix}"


def baseline_reproduction_csv(entry: dict[str, Any]) -> str:
    """The per-variant CSV's file name, from the entry's own recorded fields.

    Built from the same two fields the JSON entry records - the detector and the variant's
    short name - so a reader can find the CSV from the entry. The CSV used to be named with
    the short variant while the entry labelled it with the long one ("gamma" against
    "gamma(0.6)"), and joining the two by label lost both non-none baselines without saying so.
    """
    return f"baseline_reproduction_{entry['detector']}_{entry['variant']}.csv"


def reproduction_baseline_rows(entries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The baseline lines of the headline table: this run's own re-measurement at working size.

    Built from the entries the per-image baseline pass already wrote, in the layout
    ``results.csv`` uses, so the table's baseline lines and the CSV agree by construction.
    The geometry the row was measured at travels with it, which is what lets
    :func:`src.stage3.aggregate_table` refuse a table that mixes sizes.
    """
    rows: list[dict[str, Any]] = []
    for entry in entries.values():
        if not entry.get("images"):
            continue
        rows.append(
            {
                "model": entry.get("detector"),
                "role": entry.get("role", "baseline"),
                "preprocessing": entry.get("preprocessing"),
                "level": "overall",
                "class": "ALL",
                # The column names `aggregate_table` reads, which are `results.csv`'s:
                # ap50, not map50. The entry this comes from uses the row.json names.
                "ap50": entry.get("map50"),
                "ap50_low": (entry.get("map50_ci") or [None, None])[0],
                "ap50_high": (entry.get("map50_ci") or [None, None])[1],
                "ap50_95": entry.get("map50_95"),
                "ap50_95_low": (entry.get("map50_95_ci") or [None, None])[0],
                "ap50_95_high": (entry.get("map50_95_ci") or [None, None])[1],
                "images": int(entry.get("images") or 0),
                "working_size": entry.get("working_size"),
                "frames_downscaled": entry.get("frames_downscaled"),
                "source": entry.get("cache"),
            }
        )
    return rows


def _cached_row(path: Path, fingerprint: dict, images: int) -> dict | None:
    """The row already measured there, when it still describes this measurement."""
    if not path.is_file():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if row.get("cache_fingerprint") != fingerprint:
        return None
    if int(row.get("images", -1)) != images:
        return None
    return row


def compare_baseline_reproduction(result: Any, stored: Any, *, exact: bool = False) -> dict:
    """Compare one freshly measured baseline row against the Stage 1 row, field by field.

    The recomputed side is built by :func:`src.evaluate.results_frame`, the same
    function that writes ``results.csv``, so the comparison sees the per-class rows
    the Stage 1 file carries and not only the overall line.
    """
    return compare_baseline_rows(results_frame([result]), stored, exact=exact)


def _stored_baseline_frame(cfg: Any, model_name: str, label: str):
    """The Stage 1 frame for one detector and variant, or ``None`` when none holds it.

    Read straight from ``results.csv`` rather than from the table's overall rows,
    because the reproduction is checked per class as well as overall.
    """
    found: list[tuple[float, Any]] = []
    for path in sorted(Path(cfg.outputs.runs_root).glob("*baseline*/results.csv")):
        try:
            frame = pd.read_csv(path)
        except (OSError, ValueError):
            continue
        if not {"model", "preprocessing", "level"} <= set(frame.columns):
            continue
        selected = frame[(frame["model"] == model_name) & (frame["preprocessing"] == label)]
        if not selected.empty:
            found.append((path.stat().st_mtime, selected))
    if not found:
        return None
    found.sort(key=lambda item: item[0])
    return found[-1][1]


def main(argv: list[str] | None = None) -> int:
    """Measure every requested row, then write the table."""
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "stage3")
    logger = context.logger
    device = str(resolve_device(args.device or cfg.device, logger))
    seed_everything(cfg.seed)
    which = args.checkpoint or cfg.stage3.checkpoint
    chunk_images = int(args.chunk_images or cfg.stage3.chunk_images)
    resume = not args.no_resume
    alphas = list(cfg.stage3.blend_alphas) if args.blend else [1.0]
    if args.blend and not alphas:
        logger.error("--blend was asked for but stage3.blend_alphas is empty")
        return 2

    # The detectors: the primary one unless asked otherwise. Loading them once and
    # reusing them keeps the weights identical across every row in the run.
    wanted = [spec for spec in cfg.baseline.models if not args.models or spec.name in set(args.models)]
    if not wanted:
        logger.error(
            "none of the requested detectors %s is configured; available: %s",
            args.models,
            [spec.name for spec in cfg.baseline.models],
        )
        finish_run(context, {"error": "unknown detector"}, ok=False)
        return 2
    if args.models is None:
        wanted = [cfg.baseline.models[0]]
    detectors = {}
    for spec in wanted:
        model = _load_model(spec.weights)
        check_coco_names(model.names)
        detectors[spec.name] = model

    gt = build_ground_truth(cfg, logger)
    subset = False
    if args.limit is not None:
        if args.limit < 1:
            logger.error("--limit must be at least 1, got %d", args.limit)
            finish_run(context, {"error": "bad --limit"}, ok=False)
            return 2
        gt = slice_ground_truth(gt, 0, args.limit)
        subset = True
        logger.warning(
            "--limit %d: this run measures the first %d test images, not the split. "
            "Its rows are a smoke test and are marked as a subset.",
            args.limit,
            len(gt.image_paths),
        )

    if args.baseline_only:
        # No Stage 2 run is needed to measure the raw, gamma and CLAHE frames, and
        # requiring one would make the pass impossible to run in a session that has not
        # trained yet.
        runs: list[Path] = []
        logger.info("--baseline-only: measuring the baseline per-image records and stopping")
    else:
        runs = args.checkpoints or discover_restoration_runs(
            cfg.outputs.runs_root,
            # Only runs of the approved recipe: the restore cell can bring back the withdrawn
            # amp-on runs, and measuring one of those would put it in the same table as the
            # re-measured ones with nothing saying so.
            recipe=None if args.any_recipe else APPROVED_RECIPE_FINGERPRINT,
            logger=logger,
        )
    if not runs and not args.baseline_only:
        logger.error(
            "no Stage 2 run directories found under %s. Train a model first "
            "(python scripts/train_restoration.py --family ae --seed 0).",
            cfg.outputs.runs_root,
        )
        finish_run(context, {"error": "no Stage 2 runs"}, ok=False)
        return 2

    # One list of arms: the trained families, then any published external ones. An external
    # arm is measured in fp32 whatever the config says, because its weights were not trained
    # here and the fp16 pass is a property of this project's trainer, not of the model.
    arms: list[tuple[Any, Any, bool]] = []
    try:
        # Every run that was asked for is loaded or the pass stops here: a run that cannot be
        # loaded used to be skipped with a warning, and the table then carried two families
        # where the grid asks for three with nothing in it saying which one was missing.
        loaded = load_arms(
            runs,
            which,
            device,
            logger,
            trusted=args.trust_checkpoint,
            # Passed explicitly so a test can stub the loading of one arm without the arm
            # policy having to be stubbed too.
            loader=load_restoration,
        )
    except UnmeasurableArmsError as exc:
        logger.error("%s", exc)
        finish_run(context, {"error": str(exc)}, ok=False)
        return 2
    for model, restoration in loaded:
        arms.append((model, restoration, bool(cfg.stage3.amp)))
    for family in list(getattr(args, "external", None) or []):
        model = build_external(family, device=device)
        restoration = published_checkpoint(family)
        logger.info(
            "external arm %s: published weights sha256 %s, licence %s, amp forced OFF",
            family,
            restoration.weights_sha256[:12],
            restoration.licence,
        )
        arms.append((model, restoration, False))
    if not arms and not args.baseline_only:
        logger.error(
            "nothing to measure: no Stage 2 run was loaded and no --external family was "
            "requested"
        )
        finish_run(context, {"error": "no arms"}, ok=False)
        return 2

    rows: list[dict] = []
    row_csvs: list[Path] = []
    strata_csvs: list[Path] = []
    for model, restoration, amp in arms:
        run_dir = Path(restoration.run_dir)
        for spec in wanted:
          for alpha in alphas:
            label = blend_label(restoration.family, restoration.seed, alpha)
            row_dir = _row_dir(
                args,
                Path(run_dir),
                spec.name,
                which,
                context.run_dir,
                alpha,
                # The arm's identity, not the directory it happens to live in: two published
                # families share one weights cache.
                arm=str(getattr(restoration, "family", None) or run_dir.name),
            )
            if resume and not args.force:
                cached = _cached_row(
                    row_dir / "row.json",
                    cache_fingerprint(
                        cfg, spec, restoration, chunk_images, int(cfg.stage3.max_restore_pixels),
                        gt_sha256=ground_truth_sha256(gt), alpha=alpha,
                        # measure_row always measures the quality axis, and puts that axis in
                        # the fingerprint it writes into row.json. A resume check that left it
                        # out computed "none" and never matched the row it was checking, so
                        # every resumed run re-measured rows it already had.
                        quality="brisque",
                    ),
                    len(gt.image_paths),
                )
                if cached is not None:
                    logger.info("row %s on %s: reusing %s", label, spec.name, row_dir / "row.json")
                    rows.append(cached)
                    row_csvs.append(row_dir / "results.csv")
                    strata_csvs.append(row_dir / "results_strata.csv")
                    continue
            logger.info("=== %s on %s, %d images ===", label, spec.name, len(gt.image_paths))
            result, row = measure_row(
                cfg=cfg,
                gt=gt,
                detector=detectors[spec.name],
                detector_spec=spec,
                restoration=restoration,
                model=model,
                device=device,
                logger=logger,
                row_dir=row_dir,
                chunk_images=chunk_images,
                cache_dir=None if args.no_cache else row_dir,
                resume=resume,
                amp=bool(amp),
                cross_check=bool(cfg.stage3.metric_cross_check) and not args.no_cross_check,
                subset=subset,
                max_pixels=int(cfg.stage3.max_restore_pixels),
                alpha=alpha,
            )
            written = write_row_outputs(result, row, row_dir)
            logger.info(
                "%s on %s: mAP@0.5 %.4f [%.4f, %.4f], mAP@0.5:0.95 %.4f, "
                "%s of %d frames changed, row written to %s",
                label,
                spec.name,
                row["map50"],
                row["map50_ci"][0],
                row["map50_ci"][1],
                row["map50_95"],
                row["blend_changed_frames"],
                row["images"],
                written["row_json"],
            )
            rows.append(row)
            row_csvs.append(Path(written["results_csv"]))
            strata_csvs.append(Path(written["results_strata_csv"]))
        del model

    if not rows and not args.baseline_only:
        logger.error("nothing was measured: every Stage 2 run was skipped")
        finish_run(context, {"error": "no rows"}, ok=False)
        return 1


    # ------------------------------------------------------------------
    # the baseline variants, measured frame by frame
    # ------------------------------------------------------------------
    # Stage 4 needs one pair per image for the raw frame and for gamma and CLAHE as
    # well as for the restored ones, and Stage 1 kept aggregate rows only. So those
    # three variants are measured again here through the same per-image path, cached,
    # and then compared field by field against the Stage 1 row: if the recomputation
    # moves a single number, this run stops rather than shipping a second baseline.
    baseline_reproduction: dict[str, Any] = {}
    if not args.no_baseline_per_image:
        for spec in wanted:
            for preprocess in cfg.evaluation.preprocessing:
                label = describe_preprocess(preprocess)
                records, speed, counts = collect_baseline_records(
                    detectors[spec.name],
                    cfg,
                    gt,
                    spec,
                    preprocess,
                    device,
                    logger,
                    chunk_images=chunk_images,
                    resume=resume,
                )
                result = reproduce_baseline_row(
                    records,
                    speed,
                    spec,
                    preprocess,
                    detectors[spec.name],
                    cfg,
                    gt,
                    logger,
                    context.run_dir,
                )
                entry: dict[str, Any] = {
                    "detector": spec.name,
                    # The instrument, by digest: the same two fields a restored row carries.
                    "detector_weights": spec.weights,
                    "detector_weights_sha256": result.weights_sha256,
                    "detector_weights_digest_source": result.weights_digest_source,
                    "preprocessing": label,
                    # The variant's short name, which is what the per-variant CSV is called:
                    # the CSV used this and the entry used the long label, so a reader
                    # joining the two by variant silently lost both non-none baselines.
                    "variant": preprocess.name,
                    "images": len(records),
                    "chunks": counts,
                    # The geometry this baseline was measured at, recorded for the same
                    # reason a restored row records it: a baseline at native size next to a
                    # restoration at 640 compares two things, not one.
                    "working_size": int(getattr(cfg.stage3, "working_size", 0)),
                    "network_input_imgsz": int(cfg.baseline.imgsz),
                    "frames_downscaled": int(counts.get("frames_downscaled", 0)),
                    # The other half of the count, as a restored row reports it: frames already
                    # at or below the working size and left untouched. Without it Stage 4's
                    # geometry summary reported zero for every baseline row.
                    "frames_kept_at_size": int(len(records))
                    - int(counts.get("frames_downscaled", 0)),
                    "largest_source_area_px": int(counts.get("largest_source_area_px", 0)),
                    "cache": record_path(
                        baseline_cache_dir(cfg, spec, preprocess), cfg.project_root
                    ),
                    "map50": float(result.map50),
                    "map50_ci": [float(result.map50_low), float(result.map50_high)],
                    "map50_95": float(result.map50_95),
                    # The interval beside it, so the table's baseline line can print one for
                    # both metrics instead of a dash where the run measured a real interval.
                    "map50_95_ci": [float(result.map50_95_low), float(result.map50_95_high)],
                }
                stored = _stored_baseline_frame(cfg, spec.name, label)
                if stored is None:
                    entry["comparison"] = {
                        "matched": None,
                        "note": "no Stage 1 run under outputs/runs holds this row, so there was nothing to compare against",
                    }
                    logger.warning(
                        "no Stage 1 row for %s on %s to compare the reproduction against",
                        label,
                        spec.name,
                    )
                elif subset:
                    entry["comparison"] = {
                        "matched": None,
                        "note": "--limit measured a subset, so the numbers are not the split's and were not compared",
                    }
                else:
                    # The frame the Stage 1 row is compared against is the one this
                    # measurement would write, per-class rows and all: `results_frame`
                    # is the same function `write_results` uses, so the two layouts
                    # cannot drift apart. This line used to read `frame`, a name that
                    # does not exist in this scope, so every run that had a Stage 1 row
                    # to compare against died here with a NameError.
                    comparison = compare_baseline_reproduction(
                        result, stored, exact=bool(args.exact_baseline_check)
                    )
                    entry["comparison"] = comparison
                    largest_column, largest_value = next(
                        iter(comparison["largest"].items()), ("", 0.0)
                    )
                    if comparison["within_tolerance"]:
                        logger.info(
                            "baseline row %s on %s agrees with Stage 1 %s: %d value(s) compared, "
                            "largest difference %.4f on %s%s",
                            label,
                            spec.name,
                            "exactly" if comparison["matched"] else "within tolerance",
                            comparison["compared"],
                            largest_value,
                            largest_column,
                            "" if comparison["matched"] else
                            " (the stack is not bit-identical to the one that measured Stage 1)",
                        )
                    else:
                        detail = "; ".join(
                            f"{item['level']}/{item['class']} {item['column']}: Stage 1 "
                            f"{item['stored']:.6f}, recomputed {item['recomputed']:.6f}, "
                            f"difference {item['difference']:.6f} (limit {item['limit']})"
                            for item in comparison["failures"][:5]
                        ) or f"rows missing from one side: {comparison['missing'][:4]}"
                        # The likeliest cause is now geometry, not labels: this row was measured
                        # at stage3.working_size and the Stage 1 row was measured at native size,
                        # so the frames themselves differ. Saying "check the labels" would send a
                        # reader after the wrong thing for an hour.
                        working = int(getattr(cfg.stage3, "working_size", 0))
                        geometry_note = (
                            f" Check geometry first: this row was measured with frames downscaled "
                            f"to a long side of at most {working} px "
                            f"({entry.get('frames_downscaled', 0)} frame(s) resized), while the "
                            "Stage 1 row it is compared with was measured at native frame size. The "
                            "two rows are then not the same pictures at the same scale, and the "
                            "difference between them is a difference of geometry as well as of "
                            "preprocessing. Compare against a row measured at the same working "
                            "size, or pass --allow-baseline-mismatch knowing which difference you "
                            "are accepting. If the sizes do agree, check that this session holds "
                            "the same labels and the same detector weights as the Stage 1 run."
                            if working
                            else ""
                        )
                        message = (
                            f"the recomputed {label} row on {spec.name} is outside the tolerance of the "
                            f"Stage 1 row ({len(comparison['failures'])} of {comparison['compared']} values). "
                            f"{detail}.{geometry_note}"
                        )
                        if args.allow_baseline_mismatch:
                            logger.warning("%s", message)
                        else:
                            logger.error("%s", message)
                            write_json(context.run_dir / "baseline_reproduction.json", baseline_reproduction)
                            finish_run(context, {"error": "baseline reproduction mismatch"}, ok=False)
                            return 1
                # The baseline row carries the geometry it was measured at into the CSV that
                # Stage 4 reads, so the guard can compare it with a restored row's. Stamped
                # here, after `entry` exists: it was one line above the dict that defines it,
                # which raised on the first baseline row of every run.
                frame = with_geometry(result_frame(result), entry)
                baseline_reproduction[f"{spec.name}|{label}"] = entry
                write_frame_csv(
                    frame, context.run_dir / baseline_reproduction_csv(entry)
                )
        write_json(context.run_dir / "baseline_reproduction.json", baseline_reproduction)
        # One row per baseline arm, in the summary layout Stage 4 reads, and carrying the
        # geometry it was measured at: the field list below used to be nine keys wide with none
        # of the geometry columns, so Stage 4 read this file as a table of rows measured at 0 px
        # and refused the run for mixing geometries the file never had.
        write_frame_csv(
            pd.DataFrame(
            [
                {
                    "detector": entry["detector"],
                    "preprocessing": entry["preprocessing"],
                    "map50": entry["map50"],
                    "map50_low": entry["map50_ci"][0],
                    "map50_high": entry["map50_ci"][1],
                    # The second metric, for the same reason: the seed-level fallback reads this
                    # column, and a file without it gave that path a NaN instead of a number.
                    "map50_95": entry["map50_95"],
                    "images": entry["images"],
                    "matches_stage1": (entry.get("comparison") or {}).get("matched"),
                    "within_tolerance": (entry.get("comparison") or {}).get("within_tolerance"),
                    "max_difference": (entry.get("comparison") or {}).get("max_difference"),
                    # The same numbers the row's own CSV carries, from the same entry.
                    **{column: entry.get(column) for column in GEOMETRY_COLUMNS},
                }
                for entry in baseline_reproduction.values()
            ]
            ),
            context.run_dir / "baseline_reproduction.csv",
        )

    if args.baseline_only:
        missing = [key for key in baseline_reproduction if not baseline_reproduction[key]["images"]]
        logger.info(
            "baseline per-image pass finished: %d row(s) in %s",
            len(baseline_reproduction),
            ", ".join(sorted(baseline_reproduction)) or "none",
        )
        for key, entry in sorted(baseline_reproduction.items()):
            logger.info("  %s: %d images, cache %s", key, entry["images"], entry["cache"])
        finish_run(
            context,
            {
                "stage": "stage3",
                "baseline_only": True,
                "rows": baseline_reproduction,
                "incomplete": missing,
            },
            ok=not missing,
        )
        return 0 if not missing else 1

    # The baseline lines are this run's own re-measurement at `stage3.working_size`, which
    # is what the statistics pair against. They used to be read from the Stage 1 run, whose
    # rows were measured at native frame size: the table then printed a baseline above the
    # restored rows that differs from them in geometry as well as in treatment, under a note
    # saying the two had the same width and height. Stage 1 is the record of what the frozen
    # detector does on ExDark, not the comparison baseline.
    baseline_rows = [] if args.no_baseline else reproduction_baseline_rows(baseline_reproduction)
    if not baseline_rows and not args.no_baseline:
        logger.warning(
            "no baseline row was re-measured in this run, so the table has no comparison "
            "baseline and says so. The Stage 1 rows are not a substitute: they were measured "
            "at native frame size. Re-run without --no-baseline-per-image, or pass "
            "--baseline-only to measure them."
        )
    try:
        table = aggregate_table(rows, baseline_rows)
    except ValueError as mismatch:
        logger.error("%s", mismatch)
        finish_run(context, {"error": "mixed frame geometry in the table"}, ok=False)
        return 1

    # The row files are already in the baseline table's columns, so the run's
    # results.csv is their concatenation and needs no second formatter.
    combined = pd.concat([pd.read_csv(path) for path in row_csvs if path.is_file()], ignore_index=True)
    results_csv = context.run_dir / "results.csv"
    write_frame_csv(combined, results_csv)
    strata_present = [pd.read_csv(path) for path in strata_csvs if path.is_file()]
    strata_csv = context.run_dir / "results_strata.csv"
    if strata_present:
        write_frame_csv(pd.concat(strata_present, ignore_index=True), strata_csv)

    entries: list[dict[str, Any]] = []
    for position, row in enumerate(rows):
        cache = row_csvs[position].parent
        entries.append(
            {
                "detector": row["model"],
                "preprocessing": row["preprocessing"],
                "family": row.get("family"),
                "seed": row.get("seed"),
                "images": int(row.get("images", 0)),
                "cache": record_path(cache, cfg.project_root),
                "kind": "restoration",
            }
        )
    for entry in baseline_reproduction.values():
        entries.append(
            {
                "detector": entry["detector"],
                "preprocessing": entry["preprocessing"],
                "family": None,
                "seed": None,
                "images": int(entry["images"]),
                "cache": entry["cache"],
                "kind": "baseline",
            }
        )
    if entries:
        write_json(context.run_dir / "per_image.json", per_image_index(entries))

    write_text(context.run_dir / "stage3_table.md", table_markdown(table))
    write_json(context.run_dir / "stage3.json", table)
    write_frame_csv(
        pd.DataFrame(
            [
            {
                "detector": entry["model"],
                "family": entry["family"],
                "seeds": ",".join(str(seed) for seed in entry["seeds"]),
                "map50_mean": entry["map50"]["mean"],
                "map50_std": entry["map50"]["std"],
                "map50_95_mean": entry["map50_95"]["mean"],
                "map50_95_std": entry["map50_95"]["std"],
                "restore_ms": entry["restore_ms"]["mean"],
                "images": entry["images"],
                "subset": entry["subset"],
            }
            for entry in table["families"]
            ]
        ),
        context.run_dir / "stage3_table.csv",
    )

    logger.info("=" * 78)
    for line in table_markdown(table).splitlines():
        if line.startswith("|") or line.startswith("#"):
            logger.info("%s", line)
    logger.info("=" * 78)
    logger.info("table and figures written to %s", context.run_dir)
    finish_run(
        context,
        {
            "rows": len(rows),
            "detectors": sorted({row["model"] for row in rows}),
            "families": sorted({row["family"] for row in rows}),
            "subset": subset,
            "baseline_reproduction": {
                key: {
                    "map50": entry["map50"],
                    "matches_stage1": (entry.get("comparison") or {}).get("matched"),
                }
                for key, entry in baseline_reproduction.items()
            },
            "per_image_rows": len(entries),
            # Annotations the split holds but no row uses as written: an out-of-range class
            # id is dropped from the ground truth and a repeated box is counted twice. In
            # the summary so it cannot stay in a log nobody reads.
            "label_anomalies": gt.anomalies,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
