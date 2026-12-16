"""Stage 4/5: the statistics that turn the detection rows into claims.

Stage 3 measures a row per frame and per detector. This script answers the question the
thesis is built on: is any of those differences real, is it large, and does image quality
transfer to detection at all?

It reads a Stage 3 run directory, which now holds the per-image detections behind every
row (`per_image.json`), and produces:

* a paired comparison of each restoration family against each baseline, per image where
  the per-image records exist and per seed where they do not, with the Wilcoxon
  signed-rank test the proposal names,
* a percentile bootstrap interval on each difference,
* Holm-Bonferroni across the whole family-by-baseline grid, because nine tests at once
  will produce a "significant" result by chance about a third of the time,
* effect sizes, so a small p-value is not mistaken for a large difference,
* the proposal's decision rule, which needs the interval to exclude zero, the Holm
  correction to survive, and the difference to beat the between-seed variance,
* the transfer coefficient (delta-AP per unit delta-BRISQUE improvement, oriented so
  larger is better) at image level, where the
  claim is made: one point per image, quality paired to detection by image id, read from
  the `quality.json` each Stage 3 row writes. A row without one is named, not dropped
  silently,
* the same coefficient at seed level, which has three points per family and describes
  almost nothing - it is reported because the proposal asks for it, and labelled as such,
* Spearman's coefficient between image quality and detection over those same points.

The output says in words which verdict each comparison earned, including the ones that
decided nothing. A table that only printed p-values would let a reader believe a
three-seed comparison had settled something.

    python scripts/run_stats.py --stage3-run outputs/runs/<stamp>_stage3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.config import Config  # noqa: E402
from src.constants import EXDARK_TO_COCO_ID  # noqa: E402
from src.logging_utils import (
    read_json_or_none,
    write_frame_csv,
    write_json,
    write_text,
)  # noqa: E402
from src.paths import resolve_recorded_path  # noqa: E402
from src.preprocess import describe as describe_preprocess  # noqa: E402
from src.stage3 import (  # noqa: E402
    load_per_image_index,
    newest_stage3_run,
    read_cached_records,
    recorded_cache,
    require_same_frames,
    require_same_geometry,
)
from src.stats import (  # noqa: E402
    ALPHA,
    DESCRIPTIVE,
    HEADLINE,
    PairedTest,
    as_descriptive,
    compare_grid,
    correct_across_tables,
    dataset_level_difference,
    image_level_transfer,
    per_image_scores,
    seed_level_compare,
    spearman,
    transfer_coefficient,
)

#: Metric columns the report carries, and what they are called in prose.
METRICS = (("map50", "mAP@0.5"), ("map50_95", "mAP@0.5:0.95"))

#: Fewest training runs a headline row needs before its interval is printed. A percentile
#: bootstrap over three points takes only a handful of distinct resampled means, so its coverage
#: is nothing like the 95% its column header names: measured on this repository's own functions
#: with three runs and 120 images per arm, every arm drawn from the same distribution, 300
#: resamples and 120 replicates, a three-point interval excluded zero in 55.8% of runs, against a
#: nominal 5%. Five is where a percentile bootstrap over runs starts to behave, and below it the
#: row prints the count and no interval rather than a number that has not earned its label.
MIN_RUNS_FOR_INTERVAL = 5


#: Nothing here names a baseline by its rendered label. The labels embed the variant's
#: parameters ("clahe(clip=2.0, tile=8)"), so a tuple of them is a second copy of the config
#: that goes stale the moment a clip limit changes, and the comparisons then disappear without
#: an error. A detector's baselines come from its own rows, or from the variants the config
#: declares; see :func:`baseline_labels`.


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
        help="the Stage 3 run directory to analyse (default: the newest with per_image.json)",
    )
    parser.add_argument(
        "--detector",
        action="append",
        default=None,
        help="only this detector (repeatable; default: every detector in the run)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="bootstrap resamples (default: stage4.iterations)",
    )
    parser.add_argument(
        "--allow-missing-caches",
        action="store_true",
        help=(
            "analyse the rows whose per-image records are present even though others are "
            "missing. Off by default: a resumed session that lost a row's cache used to drop "
            "that row from every table with one warning line, which is how both published arms "
            "could disappear from a report that still looked complete."
        ),
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help=(
            "ignore the per-image records, so the report has no descriptive image-level rows; "
            "the seed-level headline is unaffected"
        ),
    )
    parser.add_argument(
        "--no-dataset-level",
        action="store_true",
        help=(
            "skip the dataset-level interval for the headline drop. It resamples images and "
            "recomputes mAP on every resample for both arms, so it costs about two row "
            "bootstraps per comparison; on by default because it is the interval the "
            "headline sentence needs."
        ),
    )
    return parser.parse_args(argv)


def load_rows(run_dir: Path) -> pd.DataFrame:
    """The Stage 3 run's **overall** rows, in the baseline table's columns.

    ``results.csv`` holds one line per class and then one overall line per row, in that
    order, and every number in this script is a dataset-level number: a per-class AP read
    as if it were the row's mAP is one class wearing the dataset's name. The filter is
    here, once, rather than at each of the four places that select a row - which is where
    it was missing, so ``frame.iloc[0]`` was the bicycle line.

    A file with no ``level`` column predates that column and is returned whole; a file with
    the column but no overall line returns empty, and the caller reports having nothing to
    compare rather than silently analysing class rows.
    """
    path = Path(run_dir) / "results.csv"
    if not path.is_file():
        raise RuntimeError(f"{path} is missing, so there are no measured rows to analyse")
    frame = pd.read_csv(path)
    if "level" not in frame.columns:
        return frame
    return frame[frame["level"] == "overall"]


def load_row_records(run_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """``{(detector, label): row}`` from the run's ``stage3.json``, or the ``row.json`` beside
    each row's cache.

    The fields the seed-level analysis needs - ``seed``, ``family``, ``restoration_run``,
    ``checkpoint`` and the row's own ``map50`` - exist only in the row dicts.
    ``results.csv`` carries the numbers in the baseline table's column layout
    (:data:`src.evaluate.RESULT_COLUMNS`), which has none of them and calls the metrics
    ``ap50``/``ap50_95``. Reading them off the CSV is how ``one_seed`` came to be true on
    every run and the seed-level coefficient came to have no points to fit: both read a
    column that is not there.
    """
    found: dict[tuple[str, str], dict[str, Any]] = {}
    stage3 = Path(run_dir) / "stage3.json"
    payload = read_json_or_none(stage3) if stage3.is_file() else None
    for row in ((payload or {}).get("rows") or []):
        if not isinstance(row, dict):
            continue
        key = (str(row.get("model")), str(row.get("preprocessing")))
        found[key] = row
    return found


def load_baseline_rows(run_dir: Path) -> pd.DataFrame:
    """The recomputed baseline rows, when the run measured them.

    The file is written from the same row layout as ``results.csv``, so its detector column is
    ``model``. The analysis below asks for ``detector``, the name the older nine-field summary
    used, so the column is carried under both names here rather than at every call site.
    """
    path = Path(run_dir) / "baseline_reproduction.csv"
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if "detector" not in frame.columns and "model" in frame.columns:
        frame["detector"] = frame["model"]
    return frame


def _label_alpha(label: str) -> float | None:
    """The alpha a row's label carries, or ``None`` when the label carries none."""
    if "alpha=" not in label:
        return None
    tail = label.split("alpha=", 1)[1].rstrip(")")
    try:
        return float(tail)
    except ValueError:
        return None


def families_from(entries: list[dict[str, Any]]) -> dict[str, list[str]]:
    """``{family: [label per seed]}`` from the per-image index."""
    families: dict[str, list[str]] = {}
    for entry in entries:
        if entry.get("kind") != "restoration":
            continue
        label = str(entry["preprocessing"])
        # A blended row is a point on a dose-response curve, not a seed of the family: folding
        # `ae(seed=0,alpha=0.5)` into the family mean would average four alphas into the
        # headline and treat their spread as between-seed variance, which could let a family
        # reach "supported" on an alpha spread. Stage 3 kept the two apart; this does too.
        # The alpha is read out of the label rather than matched as text: the old guard tested
        # for the substring ",alpha=1", which blend_label can never produce (alpha 1.0 keeps
        # the plain name), so that clause was dead and the guard read stronger than it was.
        if _label_alpha(label) not in (None, 1.0):
            continue
        families.setdefault(str(entry["family"]), []).append(label)
    return {family: sorted(labels) for family, labels in sorted(families.items())}


def stage2_metrics(
    row: dict[str, Any], checkpoint: str = "last", root: Path | None = None
) -> dict[str, float]:
    """The image metrics a Stage 2 run recorded, as restored and as input.

    Args:
        row: One row of the Stage 3 ``results.csv``, which names its restoration run.
        checkpoint: ``last`` or ``best``, matching the Stage 3 measurement.
        root: Project root the row's ``restoration_run`` is relative to. The row records
            it relative to the project root, so the same run directory is found by a
            session that cloned the project somewhere else; an older row holds an
            absolute path and is honoured as it is.

    Returns:
        ``{psnr, lpips, input_psnr, input_lpips}`` with NaN for anything the run did not
        record. LPIPS is NaN when the run could not compute it, which the transfer
        coefficient then refuses rather than treating as zero.
    """
    empty = {"psnr": float("nan"), "lpips": float("nan"), "input_psnr": float("nan"), "input_lpips": float("nan")}
    run = row.get("restoration_run")
    if not run:
        return empty
    path = resolve_recorded_path(run, root if root is not None else Path.cwd())
    if not path.is_absolute():
        # Recorded on another machine: C:\... read here, or /content/... read on Windows.
        return empty
    path = path / "results.json"
    if not path.is_file():
        return empty
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty
    metrics = payload.get("metrics") or payload
    key = "primary" if checkpoint == "last" else "best_by_validation"
    restored = metrics.get(key) or {}
    baseline = metrics.get("input_baseline") or {}
    def number(value: Any) -> float:
        # A metric the run could not compute is written as null now, because a bare NaN is not
        # JSON; reading it back is the same "not a number" this function has always reported.
        if value is None:
            return float("nan")
        return float(value)

    return {
        "psnr": number(restored.get("psnr")),
        "lpips": number(restored.get("lpips")),
        "input_psnr": number(baseline.get("psnr")),
        "input_lpips": number(baseline.get("lpips")),
    }


def seeds_behind(
    detector: str,
    families: Mapping[str, Sequence[str]],
    entries: Sequence[Mapping[str, Any]],
    row_records: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, int]:
    """How many distinct seeds stand behind each family, from the records that carry one.

    The per-image index records the seed ``run_stage3`` measured, and the row dicts carry it
    too; ``results.csv`` does not, and reading the count off that file made every family look
    like a single seed on every run - so the report's one-seed paragraph and the refusal of the
    seed-level coefficient were true by accident and would have stayed true after a three-seed
    grid.

    Args:
        detector: The detector whose rows are being counted.
        families: ``{family: [label per seed]}``.
        entries: The per-image index rows (they carry ``seed``).
        row_records: ``{(detector, label): row}``; the fallback when an entry has no seed.

    Returns:
        ``{family: number of distinct seeds}``. A seed that cannot be read at all is counted
        as one, which withholds the coefficient rather than claiming a number of seeds.
    """
    counts: dict[str, int] = {}
    for family, labels in families.items():
        seeds: set[str] = set()
        for label in labels:
            entry = next(
                (item for item in entries if str(item.get("preprocessing")) == label), {}
            )
            seed = entry.get("seed")
            if seed is None:
                seed = (row_records.get((detector, label)) or {}).get("seed")
            seeds.add(str(seed))
        counts[str(family)] = len(seeds)
    return counts


def seed_level_points(
    detector: str,
    families: Mapping[str, Sequence[str]],
    row_records: Mapping[tuple[str, str], Mapping[str, Any]],
    baseline_map50: float | None,
    root: Path,
) -> tuple[list[float], list[float], list[dict[str, Any]], list[str]]:
    """One point per family per seed: delta-mAP@0.5 against the raw frame, and delta-quality.

    The two quantities the proposal's coefficient is a slope through. Both come from the row
    dict, which is the only place that carries ``map50`` and the path to the Stage 2 run whose
    LPIPS the point needs; ``results.csv`` has neither, which is why this loop used to return
    no points at all.

    The quality axis is the **improvement** in LPIPS, ``input - restored``, so a larger value
    is a frame closer to the reference and a positive slope means better quality went with
    better detection. Same orientation as the image-level BRISQUE axis.

    Args:
        detector: The detector whose rows are being fitted.
        families: ``{family: [label per seed]}``.
        row_records: ``{(detector, label): row}``, from ``stage3.json`` or ``row.json``.
        baseline_map50: The raw frame's mAP@0.5, or ``None`` when the run has no ``none`` row.
        root: Project root a row's ``restoration_run`` is relative to. A row measured on
            another machine names its run relative to *that* project, so the same run
            directory is found after the project is cloned somewhere else.

    Returns:
        ``(delta_map, delta_quality, points, notes)``. A row that cannot contribute is named
        in ``notes`` rather than dropped in silence.
    """
    delta_map: list[float] = []
    delta_quality: list[float] = []
    points: list[dict[str, Any]] = []
    notes: list[str] = []
    for family, labels in families.items():
        for label in labels:
            row = row_records.get((detector, label))
            if row is None or row.get("map50") is None:
                notes.append(
                    f"{detector}, {label}: no row record in stage3.json or row.json, so this row "
                    "cannot enter the seed-level coefficient."
                )
                continue
            metrics = stage2_metrics(row, str(row.get("checkpoint", "last")), root)
            if (
                baseline_map50 is None
                or not np.isfinite(metrics["lpips"])
                or not np.isfinite(metrics["input_lpips"])
            ):
                recorded_run = row.get("restoration_run")
                elsewhere = bool(recorded_run) and not resolve_recorded_path(
                    recorded_run, root
                ).is_absolute()
                notes.append(
                    f"{detector}, {label}: the point is withheld because "
                    + (
                        "the run holds no raw-frame row to measure delta-mAP against."
                        if baseline_map50 is None
                        else (
                            f"the row names its restoration run as {recorded_run}, an absolute "
                            "path from another machine, so its LPIPS cannot be read here. Restore "
                            "outputs/runs, or re-run Stage 3 here."
                            if elsewhere
                            else "its Stage 2 run records no LPIPS for the restored or the input "
                            "frame, and a missing LPIPS is not a zero."
                        )
                    )
                )
                continue
            delta_map.append(float(row["map50"]) - baseline_map50)
            delta_quality.append(float(metrics["input_lpips"]) - float(metrics["lpips"]))
            points.append(
                {
                    "family": family,
                    "seed": row.get("seed"),
                    "delta_map50": delta_map[-1],
                    "delta_lpips_improvement": delta_quality[-1],
                }
            )
    return delta_map, delta_quality, points, notes


def baseline_labels(rows: pd.DataFrame, detector: str, cfg: Config) -> list[str]:
    """The baseline labels this detector's comparisons can name.

    The run's own baseline rows first, because those are the arms it measured, and the variants
    the configuration declares otherwise. Never a literal list of labels: they carry the
    variant's parameters ("clahe(clip=2.0, tile=8)"), so a copy of them here goes stale the
    moment a clip limit changes and the comparisons then vanish with no error.
    """
    if not rows.empty:
        measured = sorted(
            {
                str(entry["preprocessing"])
                for entry in rows.to_dict("records")
                if str(entry.get("detector")) == detector
            }
        )
        if measured:
            return measured
    return [describe_preprocess(spec) for spec in cfg.evaluation.preprocessing]


def comparison_rows(
    per_image: Mapping[str, Any],
    *,
    metric: str,
    families: Mapping[str, Sequence[str]],
    baselines: Sequence[str],
    row_means: Mapping[str, list[float]],
    iterations: int,
    confidence: float,
    seed: int,
    alpha: float,
    min_pairs: int,
    known_baselines: Sequence[str] = (),
) -> tuple[list[PairedTest], bool]:
    """The headline rows first, then the descriptive rows, for one metric on one detector.

    The headline is the seed-level comparison: one point per training run, which is the unit the
    treatment was assigned to. When every row of this metric has per-image scores, the headline's
    points are the rows' mean per-image scores, so its mean difference is the same quantity the
    descriptive row reports and only the unit changes - which is the whole point, because the
    interval then carries the spread between runs instead of the spread between frames.

    Args:
        per_image: ``{label: {metric: scores}}`` for the rows whose chunks are in this session.
        metric: The metric column to compare.
        families: ``{family: [labels]}``.
        baselines: The baseline labels to compare against.
        row_means: ``{label: [value]}`` from the run's own rows, used when the per-image scores
            are not available for every label.
        iterations: Bootstrap resamples.
        confidence: Interval coverage.
        seed: Bootstrap seed.
        alpha: Two-sided level.
        min_pairs: Fewest pairs a signed-rank test needs.
        known_baselines: The labels this run's baseline rows carry, used only when the per-image
            index records none. Passed in rather than named here: the labels embed the variant's
            parameters, so a list of them in this module is a second copy of the configuration.

    Returns:
        The rows in report order - headline then descriptive - and whether the per-image scores
        were complete, because the report says which of the two the headline was built from.
    """
    labels = list(baselines) + [label for seeds in families.values() for label in seeds]
    complete = bool(baselines) and all(label in per_image for label in labels)
    descriptive: list[PairedTest] = []
    if complete:
        means: dict[str, list[float]] = {
            label: [
                float(np.nanmean(np.asarray(per_image[label][metric], dtype=np.float64)))
            ]
            for label in labels
        }
        descriptive = [
            as_descriptive(test)
            for test in compare_grid(
                {label: per_image[label][metric] for label in per_image},
                families=families,
                baselines=baselines,
                unit="image",
                iterations=iterations,
                confidence=confidence,
                seed=seed,
                alpha=alpha,
                min_pairs=min_pairs,
            )
        ]
    else:
        means = {label: list(values) for label, values in row_means.items()}
    headline = seed_level_compare(
        means,
        families=families,
        baselines=baselines
        or [label for label in means if label in set(known_baselines)],
        iterations=iterations,
        confidence=confidence,
        seed=seed,
        alpha=alpha,
    )
    return headline + descriptive, complete


def comparison_table(tests: list[PairedTest], metric: str, detector: str) -> pd.DataFrame:
    """One row per comparison, with the numbers and the verdict in words."""
    rows = []
    for test in tests:
        rows.append(
            {
                "detector": detector,
                "metric": metric,
                "comparison": test.label,
                "level": test.role,
                "unit": test.unit,
                "n": test.n,
                "effective_n": test.effective_n,
                "dropped_zeros": test.dropped_zeros,
                "dropped_non_finite": test.dropped_non_finite,
                "holm_tests": test.holm_tests,
                "mean_difference": test.mean_difference,
                "ci_low": test.interval.low,
                "ci_high": test.interval.high,
                "p_value": test.p_value,
                "p_holm": test.p_adjusted,
                "rank_biserial": test.rank_biserial,
                "rank_biserial_low": (
                    test.rank_biserial_interval.low
                    if test.rank_biserial_interval is not None
                    else float("nan")
                ),
                "rank_biserial_high": (
                    test.rank_biserial_interval.high
                    if test.rank_biserial_interval is not None
                    else float("nan")
                ),
                "cohens_dz": test.dz,
                "cohens_dz_low": (
                    test.dz_interval.low if test.dz_interval is not None else float("nan")
                ),
                "cohens_dz_high": (
                    test.dz_interval.high if test.dz_interval is not None else float("nan")
                ),
                "seed_variance": (test.seed_rule or {}).get("between_seed_variance"),
                "verdict": test.verdict,
                "why": "; ".join(test.reasons),
            }
        )
    return pd.DataFrame(rows)


def markdown_report(
    run_dir: Path,
    tables: dict[str, pd.DataFrame],
    coefficients: list[dict[str, Any]],
    correlations: list[dict[str, Any]],
    notes: list[str],
    iterations: int,
    confidence: float,
    dataset_level: list[dict[str, Any]] | tuple = (),
    image_level: list[dict[str, Any]] | tuple = (),
    frames_checked: bool = True,
    geometry: dict[str, Any] | None = None,
    one_seed: bool = False,
    seeds_per_family: dict[str, int] | None = None,
) -> str:
    """The report a reader can put in front of a supervisor.

    ``frames_checked`` says whether this run compared per-image records, which is the only case
    in which the frame set was verified. It defaults to ``True`` because every other caller
    builds the report from records it has already checked; ``scripts/run_stats.py`` passes what
    it actually did.
    """
    lines: list[str] = []
    lines.append("# Stage 4/5: what the detection table can support")
    lines.append("")
    # Whether the pairing was checked is a property of the run, not of the report's prose: the
    # frame-set check runs only when the per-image records were read, and a run that skipped
    # them (`--no-images`, or a run whose records are not in this session) compares row-level
    # numbers whose frames nothing verified. The opening sentence used to claim the pairing
    # either way.
    paired = bool(frames_checked)
    lines.append(
        (
            "Every comparison below is paired: the same images go through both frames, so the "
            "difference is the frame and not the difficulty of the sample. The interval is a "
            f"percentile bootstrap over the paired units with {iterations} resamples at "
            f"{confidence:.0%}."
        )
        if paired
        else (
            "**This report has no image-level rows, so nothing below checked that the rows were "
            "measured on the same frames.** It compares the rows' own metric values, one per "
            "training run, which is the seed-level comparison only; the frame-set and "
            "per-image checks run when the per-image records are read, and this run did not "
            "read them (`--no-images`, or the caches are not in this session). Treat every "
            "number here as a comparison of two recorded summaries, not of two measurements on "
            "the same images."
        )
    )
    lines.append("")
    if (geometry or {}).get("subset"):
        # The Stage 3 table says this in its own notes, but this report is the one with the
        # verdicts, and it is read on its own. A two-frame smoke comparison that reaches here
        # otherwise looks exactly like a result.
        lines.append(
            "**These rows are a subset run.** At least one row was measured on the first images "
            "of the split rather than all of it, so every number below describes those images "
            "and is a smoke test, not a result. Check the images column of the table this report "
            "was built from against the split size."
        )
        lines.append("")
    lines.append(
        "**The headline is the seed-level comparison, and its unit is the training run.** Each "
        "row marked `headline` compares a family with a baseline at one point per seed: the mean "
        "per-seed paired difference. The experimental unit is "
        "the training run, because that is what the treatment was assigned to - a seed is one "
        "draw of a family, and every image of an arm is that one run's output. With three runs no "
        "significance test is claimed: the smallest two-sided p three pairs can produce is 0.25, "
        "so the row reports the difference and the spread across runs, and its verdict says that "
        "no test is claimed. **Below five runs a headline row prints no "
        "interval at all**, and the cell says how many runs it has. A percentile bootstrap over "
        "three points takes only a handful of distinct resampled means, so its coverage is "
        "nothing like the 95% the column header names: measured on this repository's own "
        "functions, with every arm drawn from the same distribution, a three-point interval "
        "excluded zero in 55.8% of runs against a nominal 5%. A number that has not earned its "
        "label is not printed with a sentence beside it, so the cell names the run count and the "
        "notes say what would earn it back: five or more training runs. The rank-biserial and "
        "Cohen's dz intervals in the same row are bootstraps over the same points and are "
        "withheld on the same rule."
    )
    lines.append("")
    lines.append(
        "**The image-level rows are descriptive, not a second test.** Each row marked "
        "`descriptive` runs the Wilcoxon signed-rank test the proposal names over the test "
        "images, on the family's **mean over its seeds** at each image, and those images are "
        "**not independent replicates**: averaging the seeds shrinks the image-to-image spread "
        "by roughly the number of seeds, so the spread in this row is neither one run's nor the "
        "spread a second training run would show, and a p-value computed over the images counts "
        "the seeds as thousands of pieces of evidence. It is printed because it describes the "
        "split; it is not corrected for multiplicity, and no claim in this report rests on it."
    )
    lines.append("")
    lines.append(
        "The proposal's decision rule has three conditions - the interval excludes zero, the "
        f"Holm-adjusted p-value is below {ALPHA}, and the difference is larger than the "
        "between-seed standard deviation - and one of them is a p-value, so the rule cannot be "
        "applied to three training runs. No row in this report is reported as supported: the "
        "headline states the difference and its interval, and a row that a condition would have "
        "refused says which condition it failed, because \"not significant\" is not an answer on "
        "its own."
    )
    lines.append("")
    if geometry:
        size = int(geometry.get("working_size") or 0)
        if size:
            lines.append(
                f"**Frame geometry.** Every row in this report was measured on frames whose "
                f"long side is at most **{size} px**. A frame above that was downscaled before "
                f"it was preprocessed or restored, never cropped and never upscaled, and the "
                f"ground-truth boxes were scaled by the same factor so the predictions and the "
                f"labels stay in one coordinate frame. "
                + (
                    f"{geometry['frames_downscaled']} frame(s) were downscaled and "
                    f"{geometry.get('frames_kept_at_size', 0)} were already at or below it, the "
                    f"largest source frame being {geometry['largest_source_area_px']:,} px."
                    if geometry.get("frames_downscaled")
                    else (
                        "No frame exceeded it, so nothing was resampled before preprocessing; "
                        f"the largest source frame measured "
                        f"{int(geometry.get('largest_source_area_px') or 0):,} px."
                    )
                )
                + " A row measured at a different size would differ in geometry as well as in "
                "treatment, so the report refuses to mix them."
            )
            if geometry.get("network_input_imgsz"):
                lines.append("")
                lines.append(
                    f"**What the network is actually shown.** The working size above is the "
                    f"resolution the frame was preprocessed or restored at, not the network's "
                    f"input. The detector letterboxes every frame to a square "
                    f"**{geometry['network_input_imgsz']}x{geometry['network_input_imgsz']}** "
                    f"canvas (aspect preserved by padding, scaleup on, ultralytics "
                    f"`rect=False`), so for a 4:3 frame the network sees "
                    f"{geometry['network_input_imgsz']}x"
                    f"{int(geometry['network_input_imgsz'] * 3 / 4)} of content inside that "
                    f"square, in every arm. Our {size} and a paper's 640 are therefore not the "
                    f"same statement unless the paper used the same letterbox."
                )
        else:
            lines.append(
                "**Frame geometry.** Every row in this report was measured at native frame "
                "size; no frame was resized, cropped or upscaled."
            )
        lines.append("")
    if one_seed:
        counts = seeds_per_family or {}
        detail = ", ".join(f"{family} {count}" for family, count in sorted(counts.items()))
        frames = int((geometry or {}).get("frames") or 0)
        measured_frames = f"these {frames:,} frames" if frames else "the frames these rows measured"
        lines.append(
            "**Every row in this report measures one checkpoint per family.** The distinct "
            f"seeds behind each family are: {detail or 'one each'}. These are measurements of "
            f"particular checkpoints on {measured_frames}, not tests of a family: a second "
            "training run of the same family could move any number here, and this design "
            "cannot estimate by how much. The between-seed standard deviation, the seed-level "
            "transfer coefficient and every verdict that depends on the third condition of the "
            "decision rule are therefore reported as **not evaluable**, with the reason, rather "
            "than as numbers. The image-level transfer coefficient is still reported, because "
            "it is paired per image and needs no seeds."
        )
        lines.append("")
    for metric, table in tables.items():
        if table.empty:
            continue
        lines.append(f"## {metric}")
        lines.append("")
        header = (
            "| comparison | level (unit of analysis) | pairs | used | difference | 95% interval | "
            "p (descriptive only) | rank-biserial [95%] | Cohen's dz [95%] | verdict |"
        )
        lines.append(header)
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in table.to_dict("records"):
            p_text = "not run" if pd.isna(row["p_value"]) else f"{row['p_value']:.4g}"
            # The effect size gets its interval in the same cell: a point estimate beside a
            # p-value reads as exact, and it is a sample statistic like the mean above it.
            withheld = (
                row.get("level", HEADLINE) == HEADLINE
                and int(row.get("n") or 0) < MIN_RUNS_FOR_INTERVAL
            )
            if pd.isna(row["rank_biserial"]):
                effect = "n/a"
            elif pd.isna(row.get("rank_biserial_low")) or pd.isna(row.get("rank_biserial_high")):
                # The column header promises a 95% interval. A row whose interval could not be
                # estimated - fewer than MIN_PAIRS usable resamples - used to print the bare
                # point under that header, which reads as an exact effect size, the one thing
                # the interval exists to prevent. The cell says so instead.
                effect = f"{row['rank_biserial']:+.2f} (no interval)"
            elif withheld:
                effect = f"{row['rank_biserial']:+.2f} (no interval)"
            else:
                effect = (
                    f"{row['rank_biserial']:+.2f} "
                    f"[{row['rank_biserial_low']:+.2f}, {row['rank_biserial_high']:+.2f}]"
                )
            # Cohen's dz is the other effect size the row carries, and the same rule applies:
            # a bare point under a header that promises an interval reads as exact.
            if pd.isna(row.get("cohens_dz")):
                dz_text = "n/a"
            elif pd.isna(row.get("cohens_dz_low")) or pd.isna(row.get("cohens_dz_high")):
                dz_text = f"{row['cohens_dz']:+.2f} (no interval)"
            elif withheld:
                dz_text = f"{row['cohens_dz']:+.2f} (no interval)"
            else:
                dz_text = (
                    f"{row['cohens_dz']:+.2f} "
                    f"[{row['cohens_dz_low']:+.2f}, {row['cohens_dz_high']:+.2f}]"
                )
            used = "-" if pd.isna(row["effective_n"]) else str(int(row["effective_n"]))
            if row["dropped_zeros"]:
                used += f" ({int(row['dropped_zeros'])} zero)"
            # The unit of analysis is spelled in the row, not left to the column header: a
            # reader who quotes one line has to be able to see whether its n is training runs or
            # images, and whether the p beside it is a test or a description.
            level_text = (
                "headline (seed: the training run)"
                if row.get("level", HEADLINE) == HEADLINE
                else "descriptive (image, not independent)"
            )
            # A refused row has no estimate. Printing "+nan" would put a number in a cell
            # where the honest answer is that there is none, and the verdict column already
            # says why.
            if pd.isna(row["mean_difference"]) or pd.isna(row["ci_low"]) or pd.isna(row["ci_high"]):
                difference_text, interval_text = "-", "-"
            elif int(row.get("n") or 0) <= 1:
                # A bootstrap over one paired unit returns that unit, so the interval is the
                # point itself. Printing [+x, +x] under a 95% header reads as a tight interval
                # when it is no interval at all, and on a single-seed run every headline row
                # is in exactly this state.
                difference_text = f"{row['mean_difference']:+.4f}"
                interval_text = "single pair: no interval"
            elif row.get("level", HEADLINE) == HEADLINE and int(row.get("n") or 0) < MIN_RUNS_FOR_INTERVAL:
                # A percentile bootstrap over a handful of runs is not the 95% interval the
                # header names; see MIN_RUNS_FOR_INTERVAL for the measurement. The count goes in
                # the cell and the notes say what would earn it back.
                difference_text = f"{row['mean_difference']:+.4f}"
                interval_text = f"{int(row['n'])} runs: no interval"
            else:
                difference_text = f"{row['mean_difference']:+.4f}"
                interval_text = f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]"
            lines.append(
                f"| {row['comparison']} | {level_text} | {row['n']} | {used} | "
                f"{difference_text} | {interval_text} | {p_text} | {effect} | {dz_text} | "
                f"{row['verdict']} |"
            )
        lines.append("")
        # The correction has to be checkable against the table it corrects. `holm_tests` is the
        # size of the whole correction, stamped on every test, so the max over a table is the
        # global count and not the table's own share: printing it as "this table contributes"
        # had four tables each claiming the same 36 tests. The table's own share is counted
        # here, and the global span is named beside it.
        corrected_over = int(
            pd.to_numeric(table["holm_tests"], errors="coerce").fillna(0).astype(int).max()
        )
        contributed = (
            int(pd.to_numeric(table["p_value"], errors="coerce").notna().sum())
            if "p_value" in table.columns
            else 0
        )
        descriptive_rows = (
            int((table["level"] == DESCRIPTIVE).sum()) if "level" in table.columns else 0
        )
        if corrected_over:
            lines.append(
                f"This table contributes **{contributed}** test"
                f"{'' if contributed == 1 else 's'} to a single Holm correction over "
                f"**{corrected_over}** reported test"
                f"{'' if corrected_over == 1 else 's'} in all; every adjusted p-value in this "
                "table was adjusted across that whole set, not within this table."
            )
        elif descriptive_rows:
            lines.append(
                "No row in this table enters a Holm correction: the headline row claims no "
                f"significance test, and the {descriptive_rows} image-level row"
                f"{'' if descriptive_rows == 1 else 's'} "
                f"{'is' if descriptive_rows == 1 else 'are'} descriptive, so "
                f"{'its p-value is' if descriptive_rows == 1 else 'their p-values are'} printed "
                "uncorrected and no claim rests on "
                f"{'it' if descriptive_rows == 1 else 'them'}."
            )
        else:
            lines.append(
                "No test in this table contributed to the Holm correction: none of them "
                "produced a p-value."
            )
        lines.append("")
        for row in table.to_dict("records"):
            if row["why"]:
                lines.append(f"- **{row['comparison']}**: {row['why']}.")
        lines.append("")
    # Once, after every table, not once per table: the same paragraph was printed under each
    # metric and a two-metric report carried it twice, word for word.
    if tables:
        lines.append(
            "**used** is the effective n: the pairs the signed-rank test actually used. It "
            "drops pairs whose difference is exactly zero, and a restorer that leaves a "
            "frame unchanged produces those, so this can be smaller than the split. A headline "
            "row prints a dash, because no test is run there and there is no effective n to "
            "report. An interval is a bootstrap over the paired units - the training runs for a "
            "headline row, the images for a descriptive one - and a headline row with fewer "
            f"than {MIN_RUNS_FOR_INTERVAL} runs prints none, with the run count in the cell. For "
            "a descriptive row the interval is for the **mean per-image difference**, which is "
            "the per-image estimand; it is not an interval for the change in the dataset's mAP, "
            "which is a different quantity."
        )
        lines.append("")
    lines.append("## The headline drop, dataset level")
    lines.append("")
    if dataset_level:
        lines.append(
            "A different quantity from the tables above, and the one a headline sentence "
            "needs: the change in the dataset's own mAP, with an interval from resampling "
            "images and recomputing mAP on every resample. The same images are drawn for "
            "both arms, so the comparison stays paired. The per-image tables answer how much "
            "an average image moves; this answers how much the number in the table moves, "
            "and the two intervals are not interchangeable."
        )
        lines.append("")
        lines.append(
            "| detector | comparison | reference mAP | restored mAP | change | "
            "95% interval | interval excludes zero |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for item in dataset_level:
            interval = item["interval"]
            lines.append(
                f"| {item['detector']} | {item['comparison']} | {item['reference']:.4f} | "
                f"{item['treatment']:.4f} | {item['difference']:+.4f} | "
                f"[{interval.low:+.4f}, {interval.high:+.4f}] | "
                f"{'yes' if interval.excludes_zero() else 'no'} |"
            )
        lines.append("")
        lines.append(
            "An interval that excludes zero is not a decision: this section carries no p-value "
            "and no verdict, and no claim of the form 'supported' is made about the change in the "
            "dataset's mAP. It is a different estimand from the rows above, and its interval is "
            "read on its own."
        )
        lines.append("")
        lines.append(
            "**These intervals are uncorrected, and they are not hypothesis tests.** They "
            "describe how much the dataset-level number moves under resampling; they carry no "
            "p-value, they are not in the Holm family above, and no claim of the form "
            "'supported' rests on them. The correction covers the paired tests, whose estimand "
            "is the mean per-image difference - a different quantity from the change in the "
            "dataset's mAP. A sentence about the headline drop therefore quotes the interval "
            "here and the p-value there, and must not present either as the other."
        )
    else:
        lines.append(
            "Not computed: this run held no per-image records to resample, so the headline "
            "drop has no dataset-level interval. The per-image tables above are not a "
            "substitute for it."
        )
    lines.append("")
    lines.append("## The quality axis, image level")
    lines.append("")
    if image_level:
        lines.append(
            "The transfer coefficient at the level the claim is made: one point per image, the "
            "change in the detection score against the change in image quality, paired **by "
            "image id** so a reordered file cannot pair one frame's quality with another "
            "frame's detection. BRISQUE is the primary axis and is scored on luma, so a "
            "restorer's colour cast does not enter it - a stated limitation, not a footnote. "
            "The `lpips-delta` rows are the secondary axis and are **an amount of change, not a "
            "quality score**: LPIPS between the raw and the restored frame says how far the "
            "restorer moved the picture, and a large value is neither good nor bad on its own."
        )
        lines.append("")
        lines.append(
            "**How to read the sign.** The BRISQUE axis is the **improvement**, `raw - "
            "restored`, and BRISQUE is lower-is-better, so a larger value on this axis means a "
            "better frame. A positive slope therefore means better quality went with better "
            "detection, and a slope at or below zero means it did not. The `lpips-delta` axis "
            "has no such direction: it is a distance from the raw frame, not a quality score, "
            "so its sign carries no reading about transfer at all and the two axes are not "
            "compared with each other."
        )
        lines.append("")
        lines.append(
            "| detector | comparison | axis | orientation | images | "
            "slope (per-image AP per unit of the axis) | 95% interval | r |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        refusals: list[str] = []
        for item in image_level:
            if item["slope"] is None:
                lines.append(
                    f"| {item['detector']} | {item['comparison']} | "
                    f"{item.get('quality_axis', 'brisque')} | "
                    f"{item.get('quality_direction', 'higher-is-better')} | "
                    f"{item.get('n_paired', 0)} | not reported | - | - |"
                )
                # Collected and printed under the table: a paragraph between two table rows
                # ends the table, and every row after it would render as prose.
                refusals.append(
                    f"- **{item['comparison']}** ({item['detector']}): {item['note']}."
                )
                continue
            # A dict, because this row is transfer_coefficient's record, which serialises its
            # interval with `to_dict()`. Reading `.low` here raised AttributeError, and it was
            # only reachable once the row had at least 30 paired images - so every fixture and
            # every test took the slope-is-None branch, Stage 4 wrote its CSV and its JSON and
            # then died before stats.md, and the run directory read as interrupted.
            interval = item["interval"]
            r = "n/a" if item.get("r") is None else f"{item['r']:+.2f}"
            lines.append(
                f"| {item['detector']} | {item['comparison']} | {item.get('quality_axis', 'brisque')} | "
                f"{item.get('quality_direction', 'higher-is-better')} | "
                f"{item['n_paired']} | {item['slope']:+.5f} | "
                f"[{interval['low']:+.5f}, {interval['high']:+.5f}] | {r} |"
            )
        lines.append("")
        if refusals:
            lines.append(
                "A slope with no number is named here with its own reason, rather than left as a "
                "dash a reader has to interpret:"
            )
            lines.append("")
            lines.extend(refusals)
            lines.append("")
        lines.append(
            "The two axes are printed side by side and their signs are **not** compared as "
            "evidence. They do not share an orientation - one is a signed quality improvement, "
            "the other an unsigned amount of change - so a restorer that improved frames "
            "produces a positive slope on the first and a slope of either sign on the second, "
            "and a restorer that destroyed frames produces a negative slope on the first. A "
            "comparison of the two signs would therefore track the direction of the effect "
            "rather than the presence of transfer, which is why this report does not make one. "
            "The `lpips-delta` slope is a description of how much the frames moved; it is not a "
            "second opinion on the BRISQUE slope."
        )
        lines.append("")
    else:
        lines.append(
            "Not computed: no row carried a `quality.json`, so there is no per-image BRISQUE to "
            "regress detection against. Stage 3 writes one per row when it measures quality; a "
            "run made before that has none, and the coefficient is not estimated from fewer "
            "points without saying so."
        )
    lines.append("")
    lines.append("## The transfer coefficient")
    lines.append("")
    lines.append(
        "The proposal defines it as the change in mAP per unit change in LPIPS, and exactly "
        "as the slope of delta-mAP on delta-LPIPS. LPIPS needs a reference image; ExDark has "
        "none and LOL has no boxes, so the only level where both quantities exist is one "
        "point per family per seed, and that is the level reported here. The axis is the "
        "**improvement** in LPIPS, `input - restored` (the raw frame's distance from the "
        "reference minus the restored frame's), so a larger value is a frame closer to the "
        "reference: a positive slope means better quality went with better detection, and a "
        "slope at or below zero means it did not. The same convention as the image-level "
        "BRISQUE axis, so one sentence reads both."
    )
    lines.append("")
    if coefficients:
        lines.append(
            "| detector | slope (mAP per unit of LPIPS improvement) | 95% interval | r | points |"
        )
        lines.append("| --- | --- | --- | --- | --- |")
        for item in coefficients:
            if item.get("slope") is None:
                lines.append(f"| {item['detector']} | not reported | - | - | {item['n']} |")
                continue
            interval = item["interval"]
            r = "n/a" if item.get("r") is None else f"{item['r']:+.2f}"
            lines.append(
                f"| {item['detector']} | {item['slope']:+.4f} | "
                f"[{interval['low']:+.4f}, {interval['high']:+.4f}] | {r} | {item['n']} |"
            )
        lines.append("")
        for item in coefficients:
            if item.get("slope") is None:
                note = str(item["note"]).rstrip()
                lines.append(f"- **{item['detector']}**: {note if note.endswith('.') else note + '.'}")
    else:
        lines.append("No coefficient was computed: no family had both a Stage 3 row and a Stage 2 LPIPS.")
    lines.append("")
    lines.append("## Image quality against detection")
    lines.append("")
    if correlations:
        lines.append("| detector | metric | Spearman rho | p | points | method |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for item in correlations:
            rho = "not reported" if item["rho"] is None else f"{item['rho']:+.3f}"
            p_text = "-" if item["p_value"] is None else f"{item['p_value']:.4g}"
            lines.append(
                f"| {item['detector']} | {item['metric']} | {rho} | {p_text} | {item['n']} | {item['method']} |"
            )
        lines.append("")
        lines.append(
            "This is the family-by-seed level for the same reason as the transfer coefficient: "
            "an image-level correlation needs a per-image LPIPS, which needs a reference image "
            "for every ExDark frame, and there are none."
        )
    else:
        lines.append("No correlation was computed.")
    lines.append("")
    lines.append("## What this cannot say")
    lines.append("")
    for note in notes:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Analyse one Stage 3 run and write the report."""
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "stage4")
    logger = context.logger
    iterations = int(args.iterations or cfg.stage4.iterations)
    confidence = float(cfg.stage4.confidence)
    # Documented in configs/stage4.yaml and never read until now: the correction level and the
    # minimum pair count are the run's own settings, not module constants.
    alpha = float(cfg.stage4.alpha)
    min_pairs = int(cfg.stage4.min_pairs)

    run_dir = args.stage3_run or newest_stage3_run(cfg.outputs.runs_root)
    if run_dir is None or not Path(run_dir).is_dir():
        logger.error(
            "no Stage 3 run with per_image.json under %s. Run scripts/run_stage3.py first; "
            "without the per-image records the only paired unit left is the seed.",
            cfg.outputs.runs_root,
        )
        finish_run(context, {"error": "no Stage 3 run"}, ok=False)
        return 2
    run_dir = Path(run_dir)
    logger.info("analysing %s", run_dir)

    index = load_per_image_index(run_dir)
    entries: list[dict[str, Any]] = list(index.get("rows") or [])
    rows = load_rows(run_dir)
    baseline_rows = load_baseline_rows(run_dir)
    # Whether the run behind these rows measured a prefix of the split. stage3.json carries it
    # at the top level; the results.csv frame the geometry guard reads does not.
    subset_run = bool(
        (read_json_or_none(Path(run_dir) / "stage3.json") or {}).get("subset")
    )
    row_records = load_row_records(run_dir)
    for entry in entries:
        key = (str(entry["detector"]), str(entry["preprocessing"]))
        if key in row_records:
            continue
        try:
            # Resolved against the project root like every other reader of the index, so the
            # sidecar is found from any directory and not only from the project root.
            cache = recorded_cache(entry, cfg.project_root)
        except FileNotFoundError:
            # A row whose chunks are on another machine has no row.json here either. The
            # per-image pass below reports the row as a missing cache, with the reason.
            continue
        stored = read_json_or_none(cache / "row.json")
        if isinstance(stored, dict) and stored:
            row_records[key] = stored

    # Every row in the paired comparison must have been measured on frames of the same size,
    # or the difference between a restored row and a baseline is a difference of geometry too.
    geometry: dict[str, Any] = {}
    try:
        # `rows` is a DataFrame, and iterating a DataFrame yields its column labels: this was
        # `list(rows)`, so the geometry guard was handed strings and raised AttributeError on
        # the first row of every run. The records are what the guard reads.
        measured = list(rows.to_dict("records")) + list(baseline_rows.to_dict("records"))
        geometry = {
            "working_size": require_same_geometry(measured),
            "frames_downscaled": int(
                max((int(row.get("frames_downscaled") or 0) for row in measured), default=0)
            ),
            "largest_source_area_px": int(
                max((int(row.get("largest_source_area_px") or 0) for row in measured), default=0)
            ),
            "frames_kept_at_size": int(
                max((int(row.get("frames_kept_at_size") or 0) for row in measured), default=0)
            ),
            "network_input_imgsz": int(
                max((int(row.get("network_input_imgsz") or 0) for row in measured), default=0)
            ),
            # Whether any row was measured on a prefix of the split. The Stage 3 table says so
            # in its notes; this report has to say it too, or a smoke comparison reads as a
            # result in the one document that carries verdicts.
            "subset": subset_run,
            # The frames the rows actually measured, so the report cannot quote a split size
            # the rows do not have (it said 2,563 after the exclusion list made it 2,557).
            "frames": int(max((int(row.get("images") or 0) for row in measured), default=0)),
        }
    except ValueError as exc:
        logger.error("%s", exc)
        finish_run(context, {"error": "mixed geometry", "detail": str(exc)}, ok=False)
        return 2

    detectors = sorted({str(entry["detector"]) for entry in entries})
    if args.detector:
        detectors = [name for name in detectors if name in set(args.detector)]
    if not detectors:
        logger.error("no detector in %s matches the request", run_dir)
        finish_run(context, {"error": "no detector"}, ok=False)
        return 2

    tables: dict[str, pd.DataFrame] = {}
    pending: list[tuple[str, str, str, list[Any]]] = []
    dataset_rows: list[dict[str, Any]] = []
    image_level: list[dict[str, Any]] = []
    #: Rows whose cached chunks are not in this session. A failure, not a warning.
    missing_caches: list[str] = []
    coefficients: list[dict[str, Any]] = []
    # Set inside the detector loop; initialised here so the report call below cannot depend on
    # the loop having run, and so a run with no rows still renders.
    one_seed = False
    seeds_per_family: dict[str, int] = {}
    correlations: list[dict[str, Any]] = []
    notes: list[str] = []
    summary: dict[str, Any] = {}

    for detector in detectors:
        mine = [entry for entry in entries if str(entry["detector"]) == detector]
        baselines = sorted(
            str(entry["preprocessing"]) for entry in mine if entry.get("kind") == "baseline"
        )
        # What the comparisons may name as a baseline when the index records none of its own.
        known_baselines = baseline_labels(baseline_rows, detector, cfg)
        families = families_from(mine)
        if not families:
            logger.warning("%s: no restoration rows in this run, so there is nothing to compare", detector)
            continue
        if not baselines:
            logger.warning(
                "%s: no per-image baseline rows, so this detector has no image-level description "
                "and the headline compares the rows' own numbers against the baseline labels the "
                "run does hold. Re-run Stage 3 without --no-baseline-per-image.",
                detector,
            )

        # Per-image scores for every frame that has cached records.
        per_image: dict[str, dict[str, np.ndarray]] = {}
        records_by_label: dict[str, Any] = {}
        quality_by_label: dict[str, dict[str, Any]] = {}
        change_by_label: dict[str, dict[str, Any]] = {}
        usable = args.no_images is False
        if usable:
            for entry in mine:
                cache = resolve_recorded_path(entry["cache"], cfg.project_root)
                if not cache.is_absolute():
                    # An absolute path from another machine (C:\... in a run measured on
                    # Windows, /content/... in one measured on Colab) is not absolute here,
                    # and joining it under this project would name a directory that cannot
                    # exist. Say which it is rather than report the chunks as simply gone.
                    missing_caches.append(str(entry["preprocessing"]))
                    logger.error(
                        "%s: per_image.json records this row's cache as %s, an absolute path "
                        "from another machine, so it is not on this one. Restore outputs/cache "
                        "here, or re-run Stage 3 for this row",
                        entry["preprocessing"],
                        entry["cache"],
                    )
                    continue
                try:
                    records = read_cached_records(cache)
                except FileNotFoundError:
                    # Not a warning: a row whose cache is gone is a row that will silently
                    # vanish from every table, and a resumed session used to lose both published
                    # arms this way while the report still looked complete.
                    missing_caches.append(str(entry["preprocessing"]))
                    logger.error(
                        "%s: no cached chunks in %s. This row cannot enter any comparison; "
                        "restore outputs/cache or re-run Stage 3 for it",
                        entry["preprocessing"],
                        cache,
                    )
                    continue
                records_by_label[str(entry["preprocessing"])] = records
                per_image[str(entry["preprocessing"])] = per_image_scores(
                    records, classes=list(EXDARK_TO_COCO_ID.values())
                )
                quality_path = cache / "quality.json"
                if quality_path.is_file():
                    stored = json.loads(quality_path.read_text(encoding="utf-8"))
                    quality_by_label[str(entry["preprocessing"])] = dict(
                        stored.get("rows") or {}
                    )
                    change_by_label[str(entry["preprocessing"])] = {
                        str(key): {"change_lpips": float(value)}
                        for key, value in (stored.get("change") or {}).items()
                    }
                    logger.info(
                        "%s: %d per-image quality score(s) from %s",
                        entry["preprocessing"],
                        len(quality_by_label[str(entry["preprocessing"])]),
                        quality_path,
                    )
                else:
                    logger.warning(
                        "%s: no quality.json in %s, so this row cannot enter the image-level "
                        "coefficient",
                        entry["preprocessing"],
                        entry["cache"],
                    )
                logger.info(
                    "%s: %d per-image scores from %s", entry["preprocessing"], len(records), cache
                )

        if missing_caches and not args.allow_missing_caches:
            logger.error(
                "no per-image records for %s, so the comparisons for this detector would be "
                "built on whichever rows happened to be cached. Restore outputs/cache (the "
                "notebook's section 7 restores the baseline rows; Stage 3 re-measures the rest), "
                "or pass --allow-missing-caches to analyse what is here.",
                ", ".join(sorted(set(missing_caches))),
            )
            finish_run(
                context,
                {"error": "missing caches", "rows": sorted(set(missing_caches))},
                ok=False,
            )
            return 2

        if records_by_label:
            # Every row, restored and baseline, must be the same frames. A mismatch is
            # a failure, not a warning: a paired test on different images is not a test.
            shared = require_same_frames(records_by_label)
            logger.info("frame set check: %d rows, identical %d frames", len(records_by_label), len(shared))

        # The headline drop with an interval for its own estimand: resample images, recompute
        # the dataset's mAP on each resample for both arms, and take the difference. This is
        # the interval a sentence about "the change in mAP" needs; the per-image tables below
        # answer a different question.
        if records_by_label and baselines and not args.no_dataset_level:
            for family, labels in families.items():
                for label in labels:
                    if label not in records_by_label:
                        continue
                    for baseline in baselines:
                        if baseline not in records_by_label:
                            continue
                        try:
                            measured = dataset_level_difference(
                                records_by_label[label],
                                records_by_label[baseline],
                                classes=list(EXDARK_TO_COCO_ID.values()),
                                iterations=iterations,
                                confidence=confidence,
                                seed=int(cfg.seed),
                                metric="ap50",
                            )
                        except ValueError as exc:
                            notes.append(
                                f"{detector}, {label} vs {baseline}: the dataset-level interval "
                                f"was refused ({exc})."
                            )
                            continue
                        measured.update(
                            {"detector": detector, "comparison": f"{label} vs {baseline}"}
                        )
                        dataset_rows.append(measured)
                        logger.info(
                            "%s vs %s, dataset level: mAP@0.5 %.4f against %.4f, change %+.4f "
                            "with interval %s",
                            label,
                            baseline,
                            measured["treatment"],
                            measured["reference"],
                            measured["difference"],
                            measured["interval"],
                        )

        # The transfer coefficient at the level the paper claims: one point per image, with the
        # quality axis paired to the detection score by image id.
        if records_by_label and quality_by_label and baselines:
            for family, labels in families.items():
                for label in labels:
                    if label not in quality_by_label or label not in records_by_label:
                        continue
                    ids = [str(record.image_id) for record in records_by_label[label]]
                    for baseline in baselines:
                        if baseline not in records_by_label:
                            continue
                        try:
                            measured = image_level_transfer(
                                quality_by_label[label],
                                ids,
                                per_image[label]["map50"],
                                per_image[baseline]["map50"],
                                iterations=iterations,
                                confidence=confidence,
                                seed=int(cfg.seed),
                                label=f"{label} vs {baseline}",
                            )
                        except ValueError as exc:
                            notes.append(
                                f"{detector}, {label} vs {baseline}: the image-level transfer "
                                f"coefficient was refused ({exc})."
                            )
                            continue
                        measured.update(
                            {"detector": detector, "comparison": f"{label} vs {baseline}"}
                        )
                        # The secondary axis: how much the frame changed, which is a
                        # different quantity from how good it is. It exists so the sign of
                        # the slope can be checked against a second reading.
                        secondary = None
                        if change_by_label.get(label):
                            try:
                                secondary = image_level_transfer(
                                    change_by_label[label],
                                    ids,
                                    per_image[label]["map50"],
                                    per_image[baseline]["map50"],
                                    iterations=iterations,
                                    confidence=confidence,
                                    seed=int(cfg.seed),
                                    label=f"{label} vs {baseline} (lpips-delta)",
                                    x_of=lambda entry: entry["change_lpips"],
                                    axis="lpips-delta",
                                    quality_direction="no-quality-direction",
                                )
                            except ValueError as exc:
                                notes.append(
                                    f"{detector}, {label} vs {baseline}: the lpips-delta "
                                    f"coefficient was refused ({exc})."
                                )
                        if secondary is not None:
                            secondary.update(
                                {
                                    "detector": detector,
                                    "comparison": f"{label} vs {baseline}",
                                }
                            )
                            image_level.append(secondary)
                        image_level.append(measured)
                        if measured["slope"] is None:
                            logger.warning(
                                "%s vs %s, image level: coefficient not reported (%s)",
                                label,
                                baseline,
                                measured["note"],
                            )
                        else:
                            logger.info(
                                "%s vs %s, image level: %+.5f per BRISQUE unit over %d images, "
                                "interval %s",
                                label,
                                baseline,
                                measured["slope"],
                                measured["n_paired"],
                                measured["interval"],
                            )

        for metric, prose in METRICS:
            # The rows for one metric: the headline (seed-level) comparison first, then the
            # image-level description. Both are printed, because they answer different questions:
            # whether a family differs across training runs, and how the frames of this split moved.
            row_means: dict[str, list[float]] = {}
            for entry in mine:
                label = str(entry["preprocessing"])
                # The row dict, not results.csv: that file holds the class lines first and
                # names the metric `ap50`, so reading it here raised KeyError on the branch
                # that exists to work without per-image records.
                record = row_records.get((detector, label)) or {}
                value = record.get(metric)
                if value is None or not np.isfinite(float(value)):
                    logger.warning(
                        "%s: the row record for %s carries no %s, so it is left out of the "
                        "seed-level comparison",
                        detector,
                        label,
                        metric,
                    )
                    continue
                row_means[label] = [float(value)]
            for entry in baseline_rows.to_dict("records") if not baseline_rows.empty else []:
                if str(entry["detector"]) != detector:
                    continue
                value = entry.get(metric)
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    # A row without this metric is refused, not carried as a NaN: the
                    # comparison would then be against a number with a hole in it.
                    logger.warning(
                        "%s: the baseline row %s carries no %s, so it is left out of the "
                        "seed-level comparison",
                        detector,
                        entry.get("preprocessing"),
                        metric,
                    )
                    continue
                row_means[str(entry["preprocessing"])] = [float(value)]

            tests, complete = comparison_rows(
                per_image,
                metric=metric,
                families=families,
                baselines=baselines,
                row_means=row_means,
                iterations=iterations,
                confidence=confidence,
                seed=int(cfg.seed),
                alpha=alpha,
                min_pairs=min_pairs,
                known_baselines=known_baselines,
            )
            if complete:
                notes.append(
                    f"{detector}, {prose}: the image-level rows are descriptive only. One training "
                    "run produced every image of an arm, so the test split's frames are not "
                    "independent replicates of the family, and their p-values describe the split "
                    "rather than the treatment."
                )
            else:
                # Name what is missing. The image-level branch is all-or-nothing, so one arm
                # without cached records leaves the report with no descriptive rows for this
                # metric, and the note used to say only that the records were absent.
                absent = [label for label in baselines if label not in per_image] + [
                    label for seeds in families.values() for label in seeds
                    if label not in per_image
                ]
                if usable and absent:
                    notes.append(
                        f"{detector}, {prose}: no per-image records for "
                        f"{', '.join(sorted(set(absent)))}, so this metric has no descriptive "
                        "image-level rows. The headline is unaffected - it is computed at the "
                        "seed level - but its points are the rows' own metric values rather than "
                        "the means of their per-image scores, and the two differ by the difference "
                        "between a mean of per-image AP and the dataset's mAP. Restore the cached "
                        "chunks or re-run Stage 3 for those rows."
                    )
            # The tables are built after the loop, once one Holm correction has been applied
            # across all of them; see correct_across_tables.
            pending.append((f"{detector} {prose}", prose, detector, tests))

        # The transfer coefficient: delta-mAP from ExDark, delta-LPIPS from LOL, one point
        # per family per seed.
        baseline_none = None
        if not baseline_rows.empty:
            match = baseline_rows[
                (baseline_rows["detector"] == detector) & (baseline_rows["preprocessing"] == "none")
            ]
            if not match.empty:
                baseline_none = float(match.iloc[0]["map50"])
        if baseline_none is None:
            notes.append(
                f"{detector}: this run holds no raw-frame row to measure delta-mAP against, so "
                "the seed-level coefficient is withheld rather than measured against whichever "
                "row happened to come first."
            )
        delta_map, delta_lpips, points, point_notes = seed_level_points(
            detector, families, row_records, baseline_none, cfg.project_root
        )
        notes.extend(point_notes)
        # A coefficient fitted across families at one seed each is a cross-family slope, not a
        # between-seed estimate: the points differ by architecture, not by training draw. With
        # one seed per family there is nothing here to call a seed-level coefficient, and three
        # points is exactly enough for the old code to print one anyway.
        # Counted from the records that carry a seed, never from results.csv: that file has no
        # seed column, so every family read as one seed and the report's one-seed paragraph was
        # true by accident.
        seeds_per_family = seeds_behind(detector, families, mine, row_records)
        one_seed = bool(seeds_per_family) and max(seeds_per_family.values()) < 2
        if one_seed:
            coefficient = {
                "label": "transfer coefficient",
                "level": "one point per family per seed",
                "slope": None,
                "interval": None,
                "r": None,
                "n": len(delta_map),
                "detector": detector,
                "note": (
                    "not evaluable on a one-seed grid: these "
                    f"{len(delta_map)} point(s) differ by family, not by training draw, so a "
                    "slope through them is a cross-family slope and not the between-seed "
                    "coefficient the proposal defines. Three seeds per family make it "
                    "estimable; one does not, however many families there are."
                ),
            }
        else:
            coefficient = transfer_coefficient(
                delta_map,
                delta_lpips,
                iterations=iterations,
                confidence=confidence,
                seed=int(cfg.seed),
                min_points=int(cfg.stage4.transfer_min_points),
            )
            coefficient["detector"] = detector
            coefficient["level"] = "one point per family per seed"
        coefficients.append(coefficient)
        if coefficient["slope"] is None:
            logger.warning("%s: transfer coefficient not reported (%s)", detector, coefficient["note"])
        else:
            logger.info(
                "%s: transfer coefficient %+.4f per LPIPS, interval %s over %d points",
                detector,
                coefficient["slope"],
                coefficient["interval"],
                coefficient["n"],
            )
        if points and one_seed:
            # One point per family at one seed each: a rank correlation over those points is a
            # correlation across architectures, and at n=3 no p-value is attainable anyway.
            correlations.append(
                {
                    "detector": detector,
                    "metric": "delta-mAP@0.5 against delta-LPIPS",
                    "rho": None,
                    "p_value": None,
                    "n": len(points),
                    "method": (
                        "not evaluable on a one-seed grid: these points differ by family, not by "
                        "training draw, and at n=3 the smallest attainable two-sided p is 0.333"
                    ),
                }
            )
        elif points:
            correlation = spearman(delta_lpips, delta_map)
            correlation.update({"detector": detector, "metric": "delta-mAP@0.5 against delta-LPIPS"})
            correlations.append(correlation)

        summary[detector] = {
            "families": families,
            "baselines": baselines,
            "transfer_coefficient": coefficient,
            "points": points,
        }

    # The tables are built from the tests collected above, before the guard that refuses an
    # empty run: `tables` was only assigned at the end of this function, so the guard fired on
    # every run, Stage 4 exited 1, and stats.csv, stats.json and stats.md were never written.
    for key, prose, detector, tests in pending:
        tables[key] = comparison_table(tests, prose, detector)
    if not tables:
        logger.error("nothing to compare: the run holds no usable rows")
        finish_run(context, {"error": "nothing to compare"}, ok=False)
        return 1

    notes.append(
        "The unit of analysis is the training run, not the image. The headline rows carry one "
        "point per seed, so their n is the number of training runs behind the comparison and no "
        "significance test is claimed there: three runs cannot produce a p-value below 0.25, and "
        "the mean difference with its interval is the result."
    )
    notes.append(
        "The image-level rows are descriptive. The images of one arm were all produced by one "
        "training run, so they are not independent replicates of the family: image-to-image "
        "spread is not the spread a second training run would show, and a p-value over them "
        "counts one run as thousands of pieces of evidence. Their p-values are printed "
        "uncorrected, because a corrected p reads as a test result and no claim rests on one."
    )
    notes.append(
        "ExDark's test split is 2,563 images and LOL's is 15 pairs: a per-image interval on ExDark "
        "is tight, and no per-image claim about LOL is made anywhere, because LOL has no boxes."
    )
    notes.append(
        "A supported difference is a difference on this test split under this protocol. It is not "
        "a claim about other datasets, other detectors or other lighting conditions."
    )

    # One correction over every test the report prints, not one per table, and applied before
    # anything is written: stats.json used to be written from the uncorrected tables, with the
    # correction note appended to `notes` afterwards, so the JSON and the report disagreed about
    # the p-values and about how many tests the correction covered. Only headline rows can enter
    # it: a descriptive row is not a hypothesis test, so adjusting its p would present it as one.
    corrected = correct_across_tables(
        {
            key: [test for test in tests if test.role == HEADLINE]
            for key, _prose, _det, tests in pending
        },
        alpha=alpha,
    )
    for key, prose, detector, tests in pending:
        tables[key] = comparison_table(tests, prose, detector)
        for test in tests:
            logger.info("%s | %s", test.label, test.sentence())
    if corrected:
        logger.info("Holm-Bonferroni applied once across all %d reported test(s)", corrected)
        notes.append(
            f"Holm-Bonferroni covers all {corrected} reported test(s) at once, not one table at "
            "a time: the same delta is judged against the same correction wherever it appears."
        )
    else:
        notes.append(
            "No multiplicity correction is applied and none is claimed: the headline comparison "
            "carries no p-value, so there is no family of hypothesis tests to correct, and the "
            "image-level p-values are descriptive and uncorrected."
        )

    combined = pd.concat(tables.values(), ignore_index=True) if tables else pd.DataFrame()
    write_frame_csv(combined, context.run_dir / "stats.csv")
    write_json(
        context.run_dir / "stats.json",
        {
            "stage": "stage4",
            "stage3_run": str(run_dir),
            "iterations": iterations,
            "confidence": confidence,
            # The levels this run actually judged against, not the module defaults: the config
            # documents both, and a stats.json that reported a level the run did not use is the
            # same defect as a report that claims a correction it did not apply.
            "alpha": alpha,
            "min_pairs": min_pairs,
            "holm_tests_corrected": int(corrected),
            # What each row's n counts. The rows carry `level` beside `unit`; this says it once
            # for a reader of the JSON who is not holding the report.
            "unit_of_analysis": {
                "headline": "training run (one point per seed)",
                "descriptive": "image (not an independent replicate)",
                "significance_test_claimed": False,
            },
            "comparisons": combined.to_dict("records"),
            # The geometry the report's own paragraph states, so a reader checking "was
            # anything resampled, and at what size?" has a field to check it against instead
            # of a sentence and no number. The paragraph and this block are the same dict.
            "geometry": geometry,
            # The image-level quality axis, the same list the report's "quality axis" table is
            # rendered from. It used to be handed only to the report, so every slope printed
            # there had no field to trace it to and the claim index reported it unmatched.
            "image_level": image_level,
            "transfer_coefficients": coefficients,
            "correlations": correlations,
            "notes": notes,
            "detectors": summary,
        },
    )

    report = markdown_report(
        run_dir,
        tables,
        coefficients,
        correlations,
        notes,
        iterations,
        confidence,
        dataset_level=dataset_rows,
        image_level=image_level,
        frames_checked=bool(records_by_label),
        geometry=geometry,
        one_seed=one_seed,
        seeds_per_family=seeds_per_family,
    )
    write_text(context.run_dir / "stats.md", report)
    logger.info("=" * 78)
    for line in report.splitlines():
        if line.startswith("|") or line.startswith("#"):
            logger.info("%s", line)
    logger.info("=" * 78)
    logger.info("report written to %s", context.run_dir)
    finish_run(
        context,
        {
            "stage3_run": str(run_dir),
            "comparisons": int(len(combined)),
            # The headline is a decision only in the sense that it reports an interval: no row
            # in this report can be supported, because the unit that matters has three runs.
            "headline_rows": int((combined["level"] == HEADLINE).sum()) if not combined.empty else 0,
            "descriptive_rows": (
                int((combined["level"] == DESCRIPTIVE).sum()) if not combined.empty else 0
            ),
            "detectors": detectors,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
