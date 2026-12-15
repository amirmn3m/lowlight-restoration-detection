#!/usr/bin/env python
"""Score trained Stage 2 models on the LOL test split. Once per model.

This is the only script that reads ``eval15``. Training never opens it: the
trainer takes its 440/45 split from ``configs/lol_split_440_45.json``, and this
step runs afterwards, on saved checkpoints, and writes the test table.

The output is a per-family, per-seed table with the mean and spread across seeds,
written as CSV, Markdown and JSON into the run directory of the evaluation:

```
outputs/runs/20261213-090000_stage2-test/
  test_table.csv      one row per trained model
  test_table.md       the same, with the per-family mean and spread
  test_results.json   everything, including the dark frame's own numbers
```

Examples
--------
    # score every completed Stage 2 run under outputs/runs
    python scripts/evaluate_stage2.py

    # score one family's runs, from the primary checkpoint (the last epoch of the
    # fixed budget, which is the number the tables report)
    python scripts/evaluate_stage2.py --family ae

    # the same, from the best-by-validation checkpoint instead, and only for a
    # question about what validation selection would have picked: not the primary result
    python scripts/evaluate_stage2.py --family ae --checkpoint best

    # a specific run
    python scripts/evaluate_stage2.py --runs outputs/runs/20261212-214356_stage2-ae
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.evaluate_restoration import aggregate, evaluate_checkpoint  # noqa: E402
from src.logging_utils import write_json, write_text  # noqa: E402
from src.runs import finished_runs, report_partials  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage2.yaml"))
    parser.add_argument(
        "--runs",
        nargs="+",
        type=Path,
        default=None,
        help="run directories to score (default: every Stage 2 run under outputs/runs)",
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
    parser.add_argument(
        "--family",
        nargs="+",
        default=None,
        help="keep only these families",
    )
    parser.add_argument(
        "--checkpoint",
        choices=("last", "best"),
        default="last",
        help="last = the primary checkpoint (end of the fixed budget); best = best by validation",
    )
    parser.add_argument("--device", default=None, help="cuda, cuda:0 or cpu")
    parser.add_argument("--no-lpips", action="store_true", help="skip LPIPS (PSNR and SSIM only)")
    return parser.parse_args(argv)


def _discover(runs_root: Path) -> list[Path]:
    """Every directory under the runs root that is a *finished* Stage 2 run.

    A directory with checkpoints but no ``results.json`` was interrupted. It is
    never scored (there is no result to score) and, because its timestamped name
    sorts newer than the run that finished, it would otherwise win every "newest
    run" comparison. The rule lives in :mod:`src.runs`; this is where it is
    applied, and the partial directories are named out loud rather than skipped in
    silence.
    """
    finished = [path for path in finished_runs(runs_root) if (path / "config.yaml").is_file()]
    report_partials(runs_root, pattern="*stage2-*")
    return finished


def _fmt(value: float | None, digits: int) -> str:
    if value is None:
        return "-"
    if value != value:
        return "-"
    return f"{value:.{digits}f}"


def _newest_per_model(candidates: list[Path], logger: logging.Logger) -> list[Path]:
    """One run directory per family and seed: the newest one.

    A session that was cut short leaves its run directory behind and the session
    that resumes it writes a second one for the same model, so both can be on
    disk at once. Scoring both would list the same model twice and give its
    family double weight in the mean. Run directory names begin with a
    timestamp, so the last one found for a family and seed is the newest.
    """
    newest: dict[tuple[object, object], Path] = {}
    keys: dict[Path, tuple[object, object]] = {}
    for run_dir in candidates:
        try:
            summary = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        key = (summary.get("family"), summary.get("seed"))
        keys[run_dir] = key
        newest[key] = run_dir
    kept = set(newest.values())
    for run_dir in candidates:
        if run_dir in kept or run_dir not in keys:
            continue
        logger.info(
            "not scoring %s: %s is a newer run of the same family and seed",
            run_dir.name,
            newest[keys[run_dir]].name,
        )
    return [run_dir for run_dir in candidates if run_dir in kept]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = read_config(args)

    candidates = args.runs or _discover(cfg.outputs.runs_root)
    if not candidates:
        print(
            "error: no Stage 2 run directories found. Train a model first "
            "(python scripts/train_restoration.py --family ae --seed 0).",
            file=sys.stderr,
        )
        return 2

    context = start_run(cfg, "stage2-test")
    logger = context.logger
    if not args.runs:
        candidates = _newest_per_model(candidates, logger)
    scores = []
    for run_dir in candidates:
        if not (run_dir / "results.json").is_file():
            logger.warning("skipping %s: no results.json", run_dir)
            continue
        summary = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        family = summary.get("family")
        if args.family and family not in args.family:
            continue
        logger.info("scoring %s (%s seed %s)", run_dir.name, family, summary.get("seed"))
        try:
            score = evaluate_checkpoint(
                run_dir,
                which=args.checkpoint,
                device=args.device,
                use_lpips=False if args.no_lpips else None,
                trusted=args.trust_checkpoint,
            )
            scores.append(score)
            for note in score.notes:
                logger.warning("%s: %s", run_dir.name, note)
        except FileNotFoundError as exc:
            # A run whose data has been moved or deleted (a dry run's temporary
            # tree, or a Drive folder that was not restored) cannot be scored.
            logger.warning("skipping %s: %s", run_dir.name, exc)

    if not scores:
        logger.error(
            "nothing to score: every candidate run was skipped. Check that the data each run "
            "used is still where its config.yaml says it is."
        )
        finish_run(context, {"error": "no runs scored"}, ok=False)
        return 1

    table = aggregate(scores)
    write_json(context.run_dir / "test_results.json", table)
    write_text(context.run_dir / "test_table.csv", _csv(table))
    write_text(context.run_dir / "test_table.md", _markdown(table, args.checkpoint))
    finish_run(context, table)

    logger.info("=" * 78)
    for line in _markdown(table, args.checkpoint).splitlines():
        logger.info("%s", line)
    logger.info("=" * 78)
    logger.info("test table written to %s", context.run_dir)
    return 0


def _csv(table: dict) -> str:
    header = (
        "family,seed,checkpoint,epoch,weights,images,psnr,ssim,lpips,"
        "input_psnr,input_ssim,input_lpips,complete,run_dir"
    )
    lines = [header]
    for row in table["runs"]:
        lines.append(
            ",".join(
                [
                    str(row["family"]),
                    str(row["seed"]),
                    str(row["checkpoint"]),
                    str(row["checkpoint_epoch"]),
                    str(row["reported_weights"]),
                    str(row["images"]),
                    _fmt(row["psnr"], 4),
                    _fmt(row["ssim"], 5),
                    _fmt(row["lpips"], 5),
                    _fmt(row["input_psnr"], 4),
                    _fmt(row["input_ssim"], 5),
                    _fmt(row["input_lpips"], 5),
                    str(row["budget_completed"]),
                    row["run_dir"],
                ]
            )
        )
    return "\n".join(lines) + "\n"


def _markdown(table: dict, which: str) -> str:
    lines = [
        "# Stage 2 - test split",
        "",
        f"`{table['test_split']}` scored once per trained model, from the `{which}` checkpoint. "
        "This is the only place the test split is read; training used the 440/45 split.",
        "",
        "| family | seeds | PSNR (dB) | SSIM | LPIPS | dark frame PSNR (dB) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for family, summary in table["families"].items():
        seeds = ", ".join(str(seed) for seed in summary["seeds"])
        psnr_cell = _mean_std(summary["psnr"], 3)
        ssim_cell = _mean_std(summary["ssim"], 4)
        lpips_cell = _mean_std(summary["lpips"], 4)
        lines.append(
            f"| {family} | {seeds} | {psnr_cell} | {ssim_cell} | {lpips_cell} | "
            f"{_fmt(summary['input_psnr']['mean'], 3)} |"
        )
    lines += [
        "",
        "Mean over seeds, with the sample standard deviation after the ± where there is more "
        "than one seed. LPIPS is a distance, so lower is better; PSNR and SSIM are higher-is-better.",
        "",
        "| family | seed | recipe | epoch | weights | PSNR (dB) | SSIM | LPIPS | complete |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for note in table.get("notes", []):
        lines.insert(3, f"**Warning:** {note}")
    for row in table["runs"]:
        lines.append(
            f"| {row['family']} | {row['seed']} | {row.get('recipe') or '-'} | {row['checkpoint_epoch']} | "
            f"{row['reported_weights']} | {_fmt(row['psnr'], 3)} | {_fmt(row['ssim'], 4)} | "
            f"{_fmt(row['lpips'], 4)} | {row['budget_completed']} |"
        )
    return "\n".join(lines) + "\n"


def _mean_std(entry: dict, digits: int) -> str:
    mean = entry.get("mean")
    std = entry.get("std")
    if mean is None:
        return "-"
    if std is None:
        return _fmt(mean, digits)
    return f"{_fmt(mean, digits)} ± {_fmt(std, digits)}"


if __name__ == "__main__":
    raise SystemExit(main())
