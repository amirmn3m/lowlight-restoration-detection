#!/usr/bin/env python
"""The smallest difference this design could detect: the minimum detectable effect.

A null result is only defensible if the experiment could have found something. This
script answers the question a supervisor asks next - "so what size of difference would
you have seen?" - from the study's own per-image differences, at the alpha the project
judges against and a power level stated as an argument rather than assumed quietly.

How it is computed, and from what
    * The paired design gives one difference per test frame: the restored frame's per-image
      AP@0.5 (or AP@0.5:0.95) minus the unenhanced baseline's, on the same frame. Those
      differences are read from the Stage 3 run's own cached chunks, the same records
      ``scripts/run_stats.py`` tests, so the variance is the study's, not a guess.
    * **Analytic MDE**: ``(z(1 - alpha/2) + z(power)) * sd / sqrt(n)`` on those differences.
      This is the paired-test approximation, and it is the number to quote when the paper
      wants one sentence.
    * **Wilcoxon MDE**: a bootstrap of the signed-rank test ``stats.md`` prints for its
      descriptive image-level rows. The observed differences are resampled with replacement,
      a constant shift is added, and the shift at which the test rejects is found by
      bisection. It sizes the per-image estimand: the headline comparison runs at the seed
      level, where three training runs cannot produce a p-value at all, so an MDE over frames
      does not transfer to it. The draw matrix is fixed
      before the search, so the simulated power is monotone in the shift and the bisection
      is valid. This one accounts for the zeros a restorer leaves behind and for the shape
      of the difference distribution; the analytic figure assumes only its variance.
    * Both are reported, because they answer the same question with different assumptions
      and a reader is entitled to see that they agree.

The two assumptions, stated rather than buried
    * **Power is not set anywhere in this repository.** ``configs/stage4.yaml`` sets
      ``alpha`` and nothing sets a power level, so the script takes ``--power`` (default
      0.80, the conventional value) and writes the number it used into every row and into
      the report. The paper has to state it; this script cannot decide it.
    * **The effect is modelled as a constant shift** of the per-image differences, which is
      what a paired design estimates. A restorer that helps a few frames and hurts the rest
      is not a shift, and the MDE says nothing about it - the failure-case table is what
      describes that shape.

A row that cannot be computed says so instead of reporting a number: a pair whose value is
not finite refuses the row, exactly as ``src/stats.py`` refuses it, because averaging over
whichever frames happened to work would describe a sample nobody chose.

Examples:
    python scripts/make_mde.py
    python scripts/make_mde.py --stage3-run outputs/runs/<stamp>_stage3 --metric map50_95
    python scripts/make_mde.py --power 0.9
    python scripts/make_mde.py --sd 0.21        # no per-image records yet: the assumption path
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.constants import EXDARK_TO_COCO_ID  # noqa: E402
from src.logging_utils import write_json, write_text  # noqa: E402
from src.stage3 import read_cached_records, recorded_cache, require_same_frames  # noqa: E402
from src.stats import per_image_scores, wilcoxon_signed_rank  # noqa: E402

#: The two per-image metrics the report carries, and the name each is printed under.
METRICS = (("map50", "mAP@0.5"), ("map50_95", "mAP@0.5:0.95"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage4.yaml"))
    parser.add_argument(
        "--stage3-run",
        type=Path,
        default=None,
        help="the Stage 3 run to read (default: the newest with per_image.json)",
    )
    parser.add_argument(
        "--baseline",
        default="none",
        help="the arm every restoration row is differenced against (default: none, the raw frame)",
    )
    parser.add_argument(
        "--detector", action="append", default=None, help="only this detector (repeatable)"
    )
    parser.add_argument(
        "--metric",
        action="append",
        default=None,
        choices=[name for name, _ in METRICS],
        help="only this metric (repeatable; default: both)",
    )
    parser.add_argument(
        "--power",
        type=float,
        default=0.80,
        help=(
            "statistical power the MDE is quoted at (default 0.80). Nothing in this "
            "repository sets a power level, so the value used is written into every row"
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="two-sided level (default: stage4.alpha, the level the report judges against)",
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=200,
        help=(
            "resamples behind the simulated power at each candidate shift (default 200). "
            "The signed-rank test on 2,563 frames costs about 3 ms a call, so one arm and "
            "one metric takes roughly 200 x 20 calls: a couple of minutes for the whole grid"
        ),
    )
    parser.add_argument(
        "--search-steps",
        type=int,
        default=20,
        help="bisection steps in the simulated search (default 24)",
    )
    parser.add_argument(
        "--sd",
        type=float,
        default=None,
        help=(
            "standard deviation of the per-image differences to use when no per-image "
            "records exist. The result is labelled as an assumption and is not a result of "
            "the study; it exists so the design can be sized before the grid runs"
        ),
    )
    parser.add_argument(
        "--pairs", type=int, default=None, help="pairs to assume with --sd (default: 2563)"
    )
    parser.add_argument("--seed", type=int, default=None, help="resampling seed (default: config seed)")
    return parser.parse_args(argv)


def normal_cdf(value: float) -> float:
    """The standard normal CDF, through ``math.erfc`` so no table is needed."""
    return 0.5 * math.erfc(-value / math.sqrt(2.0))


def normal_quantile(probability: float) -> float:
    """The standard normal quantile, by bisection on :func:`normal_cdf`.

    Bisection rather than a rational approximation: it is exact to well below any
    precision this number is reported at, and it cannot be wrong in a way that is hard
    to see.
    """
    if not 0.0 < probability < 1.0:
        raise ValueError(f"a probability must be inside (0, 1), got {probability}")
    low, high = -40.0, 40.0
    for _ in range(200):
        middle = (low + high) / 2.0
        if normal_cdf(middle) < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def analytic_mde(
    sd: float, pairs: int, *, alpha: float = 0.05, power: float = 0.80
) -> float:
    """The paired-test minimum detectable effect: ``(z(1-a/2) + z(power)) * sd / sqrt(n)``.

    Args:
        sd: Standard deviation of the per-pair differences.
        pairs: Number of pairs.
        alpha: Two-sided level.
        power: Target power.

    Returns:
        The smallest mean difference that would be detected with that power, in the units
        of the differences (mAP points).
    """
    if pairs < 2:
        raise ValueError(f"an MDE needs at least two pairs, got {pairs}")
    if sd < 0.0:
        raise ValueError(f"a standard deviation cannot be negative, got {sd}")
    return (normal_quantile(1.0 - alpha / 2.0) + normal_quantile(power)) * sd / math.sqrt(pairs)


def simulated_mde(
    differences: Sequence[float],
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    replicates: int = 400,
    steps: int = 24,
    seed: int = 0,
    upper: float | None = None,
) -> dict[str, Any]:
    """The signed-rank minimum detectable effect, by bootstrap and bisection.

    Args:
        differences: The observed per-image differences, one per pair.
        alpha: Two-sided level the test is judged at.
        power: Target power.
        replicates: Resamples behind the power estimate at each candidate shift.
        steps: Bisection steps.
        seed: Resampling seed.
        upper: Optional upper bound for the search; defaults to four analytic MDEs.

    Returns:
        ``{"mde", "power_at_mde", "power_at_zero", "replicates", "steps", "seed"}``.

    The draw matrix is made once and reused for every candidate shift, so the estimated
    power is monotone in the shift (the same frames are shifted, only by more) and the
    bisection is searching a monotone function rather than a noisy one. A fresh draw at
    every shift would make the estimate wiggle and the bisection land on noise.

    The observed differences are **centred** before the shift is added, so what the search
    varies is the size of the effect, not the effect the study happened to measure. Without
    that, an arm that already lost 0.2 mAP would report an MDE of nearly zero - the test
    rejects at a zero shift because the data already contain the effect - and the number
    would describe the result rather than the design's resolution. ``power_at_zero`` is
    returned as the check on that: on centred differences it should land near alpha.
    """
    values = np.asarray(list(differences), dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise ValueError("a simulated MDE needs at least two finite differences")
    values = values - float(values.mean())
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, values.size, size=(int(replicates), values.size))

    def achieved(shift: float) -> float:
        hits = 0
        for row in draws:
            outcome = wilcoxon_signed_rank(values[row] + shift)
            if float(outcome["p_value"]) < alpha:
                hits += 1
        return hits / float(replicates)

    ceiling = upper if upper is not None else 4.0 * analytic_mde(
        float(values.std(ddof=1)), values.size, alpha=alpha, power=power
    )
    ceiling = max(ceiling, 1e-9)
    # Widen if four analytic MDEs are not enough, so the search never reports a bound it
    # never reached.
    for _ in range(20):
        if achieved(ceiling) >= power:
            break
        ceiling *= 2.0
    low, high = 0.0, ceiling
    for _ in range(int(steps)):
        middle = (low + high) / 2.0
        if achieved(middle) >= power:
            high = middle
        else:
            low = middle
    return {
        "mde": float(high),
        "resolution": float(ceiling / (2.0 ** int(steps))),
        "power_at_mde": float(achieved(high)),
        "power_at_zero": float(achieved(0.0)),
        "replicates": int(replicates),
        "steps": int(steps),
        "seed": int(seed),
        "search_ceiling": float(ceiling),
    }


def newest_stage3_run(runs_root: Path) -> Path | None:
    """The newest Stage 3 run directory that carries a per-image index."""
    candidates = [
        path
        for path in sorted(Path(runs_root).glob("*_stage3"))
        if (path / "per_image.json").is_file()
    ]
    return candidates[-1] if candidates else None


def arm_differences(
    run_dir: Path,
    *,
    detector: str,
    baseline: str,
    metrics: Sequence[str],
    root: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Per-image differences between each restoration row and the baseline, one detector.

    Args:
        run_dir: The Stage 3 run directory.
        detector: Which detector's rows to pair.
        baseline: The baseline arm to difference against, usually ``none``.
        metrics: The per-image metrics to compute, in one pass over the same records.
        root: Project root the index's recorded cache paths are relative to. Read from the
            configuration, not from the working directory: this script is run from wherever
            the person happens to be, and a cache opened as a plain path is found only from
            the project root.

    Returns:
        ``(arms, notes)``. Each arm holds its label, its differences per metric and its
        counts. A row whose records are missing, or whose frames do not match the
        baseline's, is reported in ``notes`` and left out rather than paired on a subset.

    The records are read once and scored once per metric: a second pass over the same
    chunks would cost the same as the first and could only disagree with it.
    """
    index = json.loads((Path(run_dir) / "per_image.json").read_text(encoding="utf-8"))
    entries = [entry for entry in index.get("rows") or [] if str(entry.get("detector")) == detector]
    reference = [
        entry
        for entry in entries
        if entry.get("kind") == "baseline" and str(entry.get("preprocessing")) == baseline
    ]
    treatments = [entry for entry in entries if entry.get("kind") == "restoration"]
    notes: list[str] = []
    if not reference:
        notes.append(
            f"{detector}: no per-image row for the `{baseline}` baseline, so nothing can be "
            "differenced against it. Re-run Stage 3 without --no-baseline-per-image."
        )
        return [], notes
    if not treatments:
        notes.append(f"{detector}: no restoration rows in this run")
        return [], notes

    classes = list(EXDARK_TO_COCO_ID.values())
    baseline_label = str(reference[0]["preprocessing"])
    try:
        baseline_records = read_cached_records(recorded_cache(reference[0], root))
    except FileNotFoundError as exc:
        notes.append(
            f"{detector}/{baseline_label}: {exc}, so the baseline has no per-image data and "
            "nothing can be differenced against it"
        )
        return [], notes
    baseline_scores = per_image_scores(baseline_records, classes=classes)

    arms: list[dict[str, Any]] = []
    for entry in treatments:
        label = str(entry["preprocessing"])
        try:
            records = read_cached_records(recorded_cache(entry, root))
        except FileNotFoundError as exc:
            notes.append(
                f"{detector}/{label}: {exc}, so this row has no per-image data to size the "
                "design on"
            )
            continue
        try:
            # The project's own guard, on one pair at a time: a row measured on other
            # frames is not a paired sample of this one, and the reason it is not is
            # printed rather than averaged over.
            require_same_frames({baseline_label: baseline_records, label: records})
        except ValueError as exc:
            notes.append(f"{detector}/{label}: {exc}")
            continue
        arm_scores = per_image_scores(records, classes=classes)
        differences: dict[str, np.ndarray] = {}
        zeros: dict[str, int] = {}
        non_finite: dict[str, int] = {}
        for metric in metrics:
            values = np.asarray(arm_scores[metric], dtype=np.float64) - np.asarray(
                baseline_scores[metric], dtype=np.float64
            )
            differences[metric] = values
            finite = np.isfinite(values)
            zeros[metric] = int(np.sum(finite & (values == 0.0)))
            non_finite[metric] = int((~finite).sum())
        arms.append(
            {
                "detector": detector,
                "arm": label,
                "baseline": baseline_label,
                "pairs": int(next(iter(differences.values())).size),
                "differences": differences,
                "zeros": zeros,
                "non_finite": non_finite,
            }
        )
        # One arm's records at a time: a real chunk holds every prediction of every frame,
        # and holding all of them at once is the difference between this running on a
        # laptop and not.
        del records, arm_scores
    return arms, notes


def mde_row(
    arm: dict[str, Any],
    metric: str,
    *,
    alpha: float,
    power: float,
    replicates: int,
    steps: int,
    seed: int,
) -> dict[str, Any]:
    """One table row: the analytic and the simulated MDE for one arm and metric."""
    row = {
        "detector": arm["detector"],
        "arm": arm["arm"],
        "baseline": arm["baseline"],
        "metric": metric,
        "pairs": arm["pairs"],
        "non_finite": int(arm["non_finite"][metric]),
        "zeros": int(arm["zeros"][metric]),
        "alpha": alpha,
        "power": power,
        "status": "ok",
    }
    if arm["non_finite"][metric]:
        row["status"] = "not evaluable: non-finite per-image values"
        row["reason"] = (
            f"{arm['non_finite'][metric]} of {arm['pairs']} paired values are not finite, and the "
            "report refuses a comparison on those frames, so there is no variance to size "
            "the design on"
        )
        return row
    differences = np.asarray(arm["differences"][metric], dtype=np.float64)
    sd = float(differences.std(ddof=1))
    observed = float(differences.mean())
    row["sd"] = sd
    row["observed_difference"] = observed
    row["mean_of_absolute_difference"] = float(np.abs(differences).mean())
    row["analytic"] = analytic_mde(sd, differences.size, alpha=alpha, power=power)
    if sd <= 1e-12:
        row["status"] = "not evaluable: no variance in the differences"
        row["reason"] = "every paired difference is the same value, so there is nothing to size"
        return row
    simulated = simulated_mde(
        differences,
        alpha=alpha,
        power=power,
        replicates=replicates,
        steps=steps,
        seed=seed,
    )
    row["simulated"] = simulated["mde"]
    row["resolution"] = simulated["resolution"]
    row["at_search_resolution"] = bool(simulated["mde"] <= simulated["resolution"])
    row["power_at_simulated"] = simulated["power_at_mde"]
    row["power_at_zero"] = simulated["power_at_zero"]
    row["simulation"] = {
        "replicates": simulated["replicates"],
        "steps": simulated["steps"],
        "seed": simulated["seed"],
    }
    row["observed_over_mde"] = (
        abs(observed) / simulated["mde"] if simulated["mde"] > 0 else None
    )
    return row


def _frame_count(rows: Sequence[dict[str, Any]]) -> str:
    """How many paired frames these rows were computed on, as a phrase.

    The sentence this fills used to say "these 2,563 frames" whatever had been measured, which is
    the size of the full test split and not of this table: a row measured on a subset, or on a
    split that changed, carried a count that came from nothing in the file.
    """
    counts = sorted({int(row["pairs"]) for row in rows if row.get("pairs")})
    if not counts:
        return "the frames it was computed on"
    return "these " + " / ".join(f"{count:,}" for count in counts) + " frames"


def mde_markdown(
    rows: Sequence[dict[str, Any]],
    *,
    alpha: float,
    power: float,
    run_dir: Path | None,
    basis: str,
    notes: Sequence[str],
) -> str:
    """The report: what was measured, what the number means, and what it cannot say."""
    lines: list[str] = []
    lines.append("# The minimum detectable effect")
    lines.append("")
    lines.append(
        f"Two-sided alpha **{alpha:g}**, power **{power:g}**, paired by frame. The effect is "
        "the mean per-image difference between a restored frame and the unenhanced baseline "
        "on the same frame, so it is in mAP points on the per-image estimand - not the change "
        "in the dataset's mAP."
    )
    lines.append("")
    lines.append(
        "This sizes a test over frames, which is the descriptive image-level row in `stats.md`. "
        "The headline there compares training runs, and with three of them no significance test "
        "is claimed, so the number below does not size that comparison."
    )
    lines.append("")
    if basis != "measured":
        lines.append(
            "> **This table is not a result of the study.** "
            + (
                "It was computed from a standard deviation supplied on the command line, "
                "because no Stage 3 per-image records were available. It sizes the design; "
                "it says nothing about what was measured. Re-run it against the Stage 3 run "
                "once the grid has produced one."
                if basis == "assumed sd"
                else "It has no per-image data behind it."
            )
        )
        lines.append("")
    if run_dir is not None:
        lines.append(f"Read from `{run_dir}`.")
        lines.append("")
    lines.append(
        "| detector | arm | metric | pairs | zeros | sd | observed | MDE (analytic) | "
        r"MDE (signed-rank) | \|observed\| / MDE |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in rows:
        if row["status"] != "ok":
            lines.append(
                f"| {row['detector']} | {row['arm']} | {row['metric']} | {row['pairs']} | "
                f"{row['zeros']} | - | - | - | - | {row['status']} |"
            )
            continue
        ratio = row.get("observed_over_mde")
        lines.append(
            f"| {row['detector']} | {row['arm']} | {row['metric']} | {row['pairs']} | "
            f"{row['zeros']} | {row['sd']:.4f} | {row['observed_difference']:+.4f} | "
            f"{row['analytic']:.4f} | {row['simulated']:.4f} | "
            f"{'-' if ratio is None else f'{ratio:.2f}'} |"
        )
    lines.append("")
    usable = [row for row in rows if row["status"] == "ok"]
    if usable:
        smallest = min(row["simulated"] for row in usable)
        largest = max(row["simulated"] for row in usable)
        pairs = sorted({row["pairs"] for row in usable})
        lines.append("## What this licenses")
        lines.append("")
        lines.append(
            f"With {', '.join(str(value) for value in pairs)} paired frames, this design "
            f"detects a difference of about **{smallest:.4f} mAP points or larger** at "
            f"{power:.0%} power ({largest:.4f} on the widest-variance arm). A difference "
            "smaller than that is below the resolution of the experiment as built: the "
            "honest sentence for a null result is that the design would have seen an effect "
            "of that size, not that there is no effect."
        )
        lines.append("")
        lines.append(
            "The analytic column is the paired-test approximation and depends only on the "
            "variance of the differences; the signed-rank column is a bootstrap of the test "
            "the report actually runs, so it also reflects the zeros a restorer leaves behind "
            "and the shape of the difference distribution. Quote the signed-rank figure when "
            "the sentence is about this report's test, and the analytic one when it is about "
            "the design."
        )
        lines.append("")
    lines.append("## Assumptions, and what they cost")
    lines.append("")
    lines.append(
        "* **Power.** No power level is set anywhere in this repository: "
        "`configs/stage4.yaml` sets `alpha` and nothing sets a power target. The value used "
        f"here is {power:g}, the conventional default, and the paper has to state it as a "
        "choice."
    )
    lines.append(
        "* **A constant shift.** The effect is modelled as the same shift added to every "
        "frame's difference. A restorer that helps a few frames and wrecks the rest is not a "
        "shift, and this number does not describe it; `scripts/find_failure_cases.py` is the "
        "table for that shape."
    )
    lines.append(
        "* **The variance is the study's own.** The standard deviation is estimated from the "
        "same frames the effect is measured on, so the MDE is itself an estimate with "
        f"sampling error. It is a design statement about {_frame_count(rows)}, not a guarantee "
        "about a different split."
    )
    lines.append("")
    for note in notes:
        lines.append(f"* {note}")
    if notes:
        lines.append("")
    return "\n".join(lines)


#: Columns that carry a measurement. A row whose status is not ``ok`` measured nothing to put
#: in them: ``mde_markdown`` prints a dash there, and a CSV cell of ``0.0`` reads as a measured
#: zero, which is what a plot built from this file drew for a row that had no MDE at all.
MEASUREMENT_COLUMNS = ("sd", "observed_difference", "analytic", "simulated", "observed_over_mde")


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """The table as a CSV, one row per arm and metric."""
    import csv

    columns = [
        "detector",
        "arm",
        "baseline",
        "metric",
        "pairs",
        "zeros",
        "non_finite",
        "sd",
        "observed_difference",
        "analytic",
        "simulated",
        "observed_over_mde",
        "alpha",
        "power",
        "status",
        "reason",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            record = {key: row.get(key, "") for key in columns}
            if str(row.get("status", "ok")) != "ok":
                for key in MEASUREMENT_COLUMNS:
                    record[key] = ""
            writer.writerow(record)


def main(argv: list[str] | None = None) -> int:
    """Measure the design's resolution, write the table, and return an exit code."""
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "mde")
    logger = context.logger
    alpha = float(args.alpha if args.alpha is not None else cfg.stage4.alpha)
    power = float(args.power)
    seed = int(args.seed if args.seed is not None else cfg.seed)
    if not 0.5 < power < 1.0:
        logger.error("power must be inside (0.5, 1), got %s", power)
        finish_run(context, {"error": "power out of range"}, ok=False)
        return 2
    metrics = args.metric or [name for name, _ in METRICS]
    logger.info("alpha %.3f, power %.2f, seed %d, metrics %s", alpha, power, seed, ", ".join(metrics))

    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    basis = "measured"
    run_dir: Path | None = None

    if args.sd is not None:
        basis = "assumed sd"
        pairs = int(args.pairs or 2563)
        logger.warning(
            "no per-image data is being read: the MDE is computed from the assumed sd %.4f on "
            "%d pairs, which sizes the design and is not a result",
            args.sd,
            pairs,
        )
        for metric, prose in METRICS:
            if metric not in metrics:
                continue
            rows.append(
                {
                    "detector": "assumed",
                    "arm": "assumed",
                    "baseline": args.baseline,
                    "metric": metric,
                    "pairs": pairs,
                    "zeros": 0,
                    "non_finite": 0,
                    "alpha": alpha,
                    "power": power,
                    "status": "ok",
                    "sd": float(args.sd),
                    "observed_difference": None,
                    "analytic": analytic_mde(float(args.sd), pairs, alpha=alpha, power=power),
                }
            )
        notes.append(
            "The signed-rank column is empty on the assumption path: a bootstrap of the "
            "signed-rank test needs the shape of the differences, not only their variance."
        )
    else:
        run_dir = args.stage3_run or newest_stage3_run(Path(cfg.outputs.runs_root))
        if run_dir is None or not Path(run_dir).is_dir():
            logger.error(
                "no Stage 3 run with per_image.json under %s, so there are no per-image "
                "differences to size the design on. Run the grid, then this script; or pass "
                "--sd to size the design before the grid has run.",
                cfg.outputs.runs_root,
            )
            finish_run(context, {"error": "no per-image records"}, ok=False)
            return 2
        run_dir = Path(run_dir)
        index = json.loads((run_dir / "per_image.json").read_text(encoding="utf-8"))
        detectors = sorted({str(entry.get("detector")) for entry in index.get("rows") or []})
        if args.detector:
            detectors = [name for name in detectors if name in set(args.detector)]
        if not detectors:
            logger.error("no detector in %s matches the request", run_dir)
            finish_run(context, {"error": "no detector"}, ok=False)
            return 2
        for detector in detectors:
            arms, arm_notes = arm_differences(
                run_dir,
                detector=detector,
                baseline=args.baseline,
                metrics=metrics,
                root=cfg.project_root,
            )
            notes.extend(arm_notes)
            for arm in arms:
                for metric in metrics:
                    row = mde_row(
                        arm,
                        metric,
                        alpha=alpha,
                        power=power,
                        replicates=int(args.replicates),
                        steps=int(args.search_steps),
                        seed=seed,
                    )
                    rows.append(row)
                    if row["status"] == "ok":
                        logger.info(
                            "%s | %s | %s: sd %.4f, observed %+.4f, MDE %.4f (analytic %.4f)",
                            detector,
                            row["arm"],
                            metric,
                            row["sd"],
                            row["observed_difference"],
                            row["simulated"],
                            row["analytic"],
                        )
                    else:
                        logger.warning(
                            "%s | %s | %s: %s", detector, row["arm"], metric, row["status"]
                        )

    if not rows:
        logger.error(
            "nothing to compute: no arm produced a usable set of paired differences. The "
            "report above names what was missing."
        )
        write_text(context.run_dir / "mde.md", mde_markdown([], alpha=alpha, power=power,
                                                            run_dir=run_dir, basis=basis,
                                                            notes=notes))
        finish_run(context, {"rows": 0, "notes": notes}, ok=False)
        return 1

    payload = {
        "stage": "mde",
        "basis": basis,
        "stage3_run": str(run_dir) if run_dir is not None else None,
        "alpha": alpha,
        "power": power,
        "seed": seed,
        "power_is_set_anywhere_in_the_repo": False,
        "estimand": (
            "the mean per-image difference in AP between a restored frame and the unenhanced "
            "baseline on the same frame"
        ),
        "rows": [
            {key: value for key, value in row.items() if key != "differences"} for row in rows
        ],
        "notes": notes,
    }
    write_json(context.run_dir / "mde.json", payload)
    _write_csv(context.run_dir / "mde.csv", rows)
    write_text(
        context.run_dir / "mde.md",
        mde_markdown(rows, alpha=alpha, power=power, run_dir=run_dir, basis=basis, notes=notes),
    )
    finish_run(
        context,
        {
            "rows": len(rows),
            "basis": basis,
            "alpha": alpha,
            "power": power,
            "stage3_run": str(run_dir) if run_dir is not None else None,
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
