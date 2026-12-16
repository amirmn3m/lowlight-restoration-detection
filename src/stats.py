"""The statistics that turn detection rows into claims the thesis can defend.

Stage 3 produces one row per (detector, frame): mAP@0.5 and mAP@0.5:0.95 with a
bootstrap interval over images. A row on its own says what a frame scores. It does
not say whether the difference from the raw image is real, and with three families
compared at once a raw p-value cannot say it either.

This module holds the analysis the proposal promised, in the order it promised it
(section 5.6 and the transfer coefficient of section 5.5):

* a percentile bootstrap over the paired units for the interval on a difference,
* the Wilcoxon signed-rank test, which is the test the proposal names because
  detection scores are not normally distributed,
* Holm-Bonferroni over the family-by-baseline grid, because the three families are
  compared at the same time,
* effect sizes with their own interval, so a small p-value is never mistaken for a
  large difference and a point estimate is never quoted as if it were exact,
* the proposal's decision rule: a difference counts only when the interval excludes
  zero, it survives the Holm correction, and it is larger than the variance between
  seeds,
* the transfer coefficient, defined by the proposal as the slope of delta-mAP on
  delta-LPIPS, with its interval,
* Spearman's coefficient between an image metric and detection, which is how
  section 5.7 answers the second research question with a number.

Everything here refuses rather than guesses. A test with fewer than
:data:`MIN_PAIRS` pairs is reported as untestable, with the smallest p-value the
sample size could have produced, because a Wilcoxon test on three pairs cannot
return a p below 0.25 and printing one as if it decided something is the mistake
this module exists to prevent.

Only numpy is used: the project's ``requirements.txt`` does not carry scipy, and a
statistics module that silently needs it would fail on Amir's laptop but pass on
Colab.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Any, Sequence

import numpy as np

__all__ = [
    "MIN_PAIRS",
    "PER_IMAGE_METRICS",
    "Interval",
    "PairedTest",
    "bootstrap_interval",
    "correct_across_tables",
    "MIN_SPEARMAN_PAIRS",
    "percentile_interval",
    "cohens_dz",
    "as_descriptive",
    "compare_grid",
    "per_image_ap",
    "per_image_scores",
    "dataset_level_difference",
    "image_level_transfer",
    "decide",
    "holm_bonferroni",
    "minimum_attainable_p",
    "paired_differences",
    "paired_test",
    "per_image_ap",
    "rank_biserial",
    "seed_level_compare",
    "seed_variance_rule",
    "spearman",
    "transfer_coefficient",
    "wilcoxon_signed_rank",
]

#: Fewer paired units than this and a signed-rank test cannot reach alpha = 0.05.
#: Five pairs give a smallest attainable two-sided p of 0.0625, so even the floor is
#: above 0.05; the module says so instead of reporting a p-value nobody can use.
MIN_PAIRS = 6

#: Two-sided alpha the project uses everywhere.
ALPHA = 0.05

#: What a comparison's unit of analysis makes it. The experimental unit is the training run:
#: that is what the treatment was assigned to, and every image of an arm is one run's output.
#: A comparison over those images is descriptive, because the images are not independent
#: replicates of the family and a p-value over them counts one run as thousands of pieces of
#: evidence. The distinction is carried on the row so no reader has to know the design to see it.
HEADLINE = "headline"
DESCRIPTIVE = "descriptive"

#: The verdict an image-level row carries. It is not a decision and it never reads as one.
DESCRIPTIVE_VERDICT = "descriptive only: images are not independent replicates"

#: The verdict the headline carries at this design's three training runs. A signed-rank test on
#: three pairs cannot produce a two-sided p below 0.25, so no test is claimed and the interval is
#: the result.
NO_TEST_VERDICT = "no significance test claimed: too few training runs"

#: Fewest pairs a Spearman p-value is reported for. Below this the permutation distribution is
#: too coarse for the t approximation, and the smallest attainable two-sided p is above 0.05
#: anyway, so the correlation is reported with its n and no p.
MIN_SPEARMAN_PAIRS = 5


@dataclass(frozen=True)
class Interval:
    """A bootstrap interval for a mean, with everything needed to re-run it."""

    low: float
    high: float
    confidence: float = 0.95
    iterations: int = 1000
    seed: int = 0
    method: str = "percentile bootstrap"

    def excludes_zero(self) -> bool:
        """True when both ends sit on the same side of zero."""
        return (self.low > 0.0 and self.high > 0.0) or (self.low < 0.0 and self.high < 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "low": self.low,
            "high": self.high,
            "confidence": self.confidence,
            "iterations": self.iterations,
            "seed": self.seed,
            "method": self.method,
            "excludes_zero": self.excludes_zero(),
        }

    def __str__(self) -> str:
        return f"[{self.low:+.4f}, {self.high:+.4f}]"


@dataclass
class PairedTest:
    """One paired comparison, with its interval, test, effect size and verdict.

    Attributes:
        label: What was compared, e.g. ``ae(seed=0) vs none``.
        unit: What one pair is: ``image`` or ``seed``. A seed-level test with three
            seeds cannot decide anything, and the verdict says so.
        n: Number of pairs.
        mean_difference: Mean of the per-pair differences.
        median_difference: Median of the per-pair differences.
        interval: Bootstrap interval on the mean difference.
        statistic: The Wilcoxon signed-rank statistic.
        p_value: Its two-sided p-value, or ``None`` when the test was not run.
        method: ``exact``, ``normal approximation`` or ``not run``.
        rank_biserial: Matched-pairs rank-biserial correlation, in -1..1.
        dz: Cohen's dz, the paired effect size.
        seed_rule: The between-seed variance check, when seed means were supplied.
        verdict: One of :data:`VERDICTS`.
        reasons: The sentences that produced the verdict.
    """

    label: str
    unit: str
    n: int
    mean_difference: float
    median_difference: float
    interval: Interval
    #: :data:`HEADLINE` when this is the comparison the report's claim rests on, or
    #: :data:`DESCRIPTIVE` when it is an image-level description that cannot decide anything.
    #: The field exists because the numbers alone do not say which unit is the experimental one.
    role: str = HEADLINE
    statistic: float | None = None
    p_value: float | None = None
    method: str = "not run"
    rank_biserial: float | None = None
    dz: float | None = None
    #: Bootstrap interval for :attr:`rank_biserial`. A point effect size with no
    #: interval reads as exact, which is how ``+0.62`` from 440 images and ``+0.62``
    #: from 15 became the same claim in a table.
    rank_biserial_interval: Interval | None = None
    #: Bootstrap interval for :attr:`dz`, computed on the same resamples.
    dz_interval: Interval | None = None
    seed_rule: dict[str, Any] | None = None
    p_adjusted: float | None = None
    #: Pairs the test actually used: the signed-rank drops zero differences, so the n a
    #: reader sees beside a p-value is this, not the number of images in the split. A row
    #: that reports p without it is quoting a p from a sample it does not name.
    effective_n: int | None = None
    #: Pairs dropped because the difference was exactly zero, which is what the standard
    #: test requires and what a restorer that left a frame unchanged produces.
    dropped_zeros: int = 0
    #: Pairs dropped because a value was not finite. Silently filtering these is how a
    #: mean ends up computed over fewer images than the table claims; the NaN refusal
    #: refuses such a row instead, and this count is what it refuses on.
    dropped_non_finite: int = 0
    #: How many tests Holm was applied across when this one's p-value was adjusted, so
    #: the correction can be checked against the table rather than trusted.
    holm_tests: int | None = None
    verdict: str = "untested"
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "role": self.role,
            "unit": self.unit,
            "n": self.n,
            "mean_difference": self.mean_difference,
            "median_difference": self.median_difference,
            "interval": self.interval.to_dict(),
            "statistic": self.statistic,
            "p_value": self.p_value,
            "p_adjusted": self.p_adjusted,
            "effective_n": self.effective_n,
            "dropped_zeros": self.dropped_zeros,
            "dropped_non_finite": self.dropped_non_finite,
            "holm_tests": self.holm_tests,
            "method": self.method,
            "rank_biserial": self.rank_biserial,
            "rank_biserial_interval": (
                self.rank_biserial_interval.to_dict()
                if self.rank_biserial_interval is not None
                else None
            ),
            "cohens_dz": self.dz,
            "cohens_dz_interval": (
                self.dz_interval.to_dict() if self.dz_interval is not None else None
            ),
            "seed_rule": self.seed_rule,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
        }

    def sentence(self) -> str:
        """One line a reader can quote, with the verdict spelled out."""
        direction = "higher" if self.mean_difference > 0 else "lower"
        label = self.label
        if self.role == DESCRIPTIVE:
            # A log line is where a number gets quoted from, so the label travels with it.
            label = f"{label} [descriptive only: images are not independent replicates]"
        head = (
            f"{label}: {direction} by {abs(self.mean_difference):.4f} "
            f"(95% interval {self.interval}) over {self.n} {self.unit}"
            f"{'' if self.n == 1 else 's'}"
        )
        if self.p_value is None:
            return f"{head}; not tested ({self.reasons[0] if self.reasons else 'no test'})."
        tail = (
            f"Wilcoxon p = {self.p_value:.4g} on {self.effective_n} non-zero pair"
            f"{'' if self.effective_n == 1 else 's'}"
            + (f" ({self.dropped_zeros} zero, dropped)" if self.dropped_zeros else "")
        )
        if self.p_adjusted is not None:
            tail += f", Holm-adjusted p = {self.p_adjusted:.4g}"
        return f"{head}; {tail}; {self.verdict}."


#: The verdicts a comparison can end with. They are words on purpose: a reader of the
#: table should not have to know what a p-value threshold means to see that a row
#: decided nothing.
VERDICTS = (
    "difference supported",
    "not supported: interval includes zero",
    "not supported: does not survive Holm",
    "not supported: smaller than between-seed variance",
    "not evaluable: between-seed variance needs two seeds",
    "not evaluable: non-finite per-image values",
    "not evaluable: no variance in the differences",
    "untestable: too few pairs",
    NO_TEST_VERDICT,
    DESCRIPTIVE_VERDICT,
    "untested",
)


def percentile_interval(
    replicates: Sequence[float] | np.ndarray,
    *,
    confidence: float = 0.95,
    iterations: int = 0,
    seed: int = 0,
) -> Interval:
    """Percentile interval **of the replicates themselves**.

    The distinction from :func:`bootstrap_interval` is the point: that one resamples a sample
    of units to estimate the sampling distribution of its mean, which is right when the caller
    holds one number per image or per seed. A caller that has already *drawn* the bootstrap
    replicates - the dataset-level interval recomputes mAP on every resampled image set, so each
    replicate is one draw of the statistic - must not resample them again. Doing so reports
    percentiles of the mean of the replicates, whose width shrinks like 1/sqrt(replicates):
    about thirty times too narrow at 1,000 iterations, which makes every interval exclude zero.

    Args:
        replicates: One draw of the statistic per entry.
        confidence: Two-sided coverage.
        iterations: How many replicates were drawn, recorded for the report.
        seed: The seed they were drawn with, recorded for the report.

    Returns:
        The percentile interval. Degenerate input returns a zero-width interval at the value
        and says so in its note, as :func:`bootstrap_interval` does.
    """
    array = np.asarray(list(replicates), dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return Interval(0.0, 0.0, confidence, iterations, seed, "no replicates")
    if array.size == 1:
        return Interval(
            float(array[0]), float(array[0]), confidence, iterations, seed, "single replicate"
        )
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(array, [alpha, 1.0 - alpha])
    return Interval(float(low), float(high), confidence, iterations, seed)


def bootstrap_interval(
    values: Sequence[float] | np.ndarray,
    *,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap interval for the mean of ``values``.

    The unit of resampling is whatever the caller passes: per-image differences when
    the per-image records exist, seed-level differences when they do not. The
    proposal asks for 1,000 iterations over the test images, which is the default.

    Args:
        values: One number per unit.
        iterations: Resamples to draw.
        confidence: Two-sided coverage, 0.95 by default.
        seed: Seed for the resample, so a reported interval can be reproduced.

    Returns:
        The interval. Degenerate input (no values, or one value) returns a zero-width
        interval at the mean rather than an exception, and the caller's verdict says
        the interval includes zero.
    """
    array = np.asarray(list(values), dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return Interval(0.0, 0.0, confidence, iterations, seed, "no data")
    if array.size == 1 or iterations < 1:
        mean = float(array.mean())
        return Interval(mean, mean, confidence, iterations, seed, "single unit, no resampling")
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, array.size, size=(int(iterations), array.size))
    means = array[draws].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return Interval(float(low), float(high), confidence, int(iterations), int(seed))


def paired_differences(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """``a - b`` as an array, refusing inputs that are not paired."""
    left = np.asarray(list(a), dtype=np.float64).reshape(-1)
    right = np.asarray(list(b), dtype=np.float64).reshape(-1)
    if left.size != right.size:
        raise ValueError(f"paired inputs differ in length: {left.size} against {right.size}")
    if left.size == 0:
        raise ValueError("paired inputs are empty")
    return left - right


def minimum_attainable_p(n: int) -> float:
    """The smallest two-sided p an exact signed-rank test on ``n`` pairs can return.

    With every difference on the same side and no ties, the exact p is
    ``2 / 2**n``: 0.25 at three pairs, 0.0625 at five, 0.031 at six.
    """
    if n < 1:
        return 1.0
    # 2 / 2**n, written so it cannot overflow: 2.0 ** 2557 raises OverflowError, and a
    # comparison over a real split has thousands of pairs. ldexp(2, -n) is 1.0 at n=1, 0.25
    # at n=3, 2.2e-308 at n=1023 and 0.0 above, which is the same value the expression means.
    return min(1.0, math.ldexp(2.0, -n))


def wilcoxon_signed_rank(differences: Sequence[float]) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test on paired differences.

    Exact enumeration of sign patterns for up to 15 pairs with no ties, which is
    small enough to be exact and cheap; otherwise the normal approximation with
    tie correction and a continuity correction. Zero differences are dropped, as
    the standard test requires, and the count reported is the number that remained.

    Args:
        differences: One difference per pair.

    Returns:
        ``{statistic, p_value, method, n, dropped_zeros}``. When nothing is left
        after dropping zeros the p-value is 1.0 and the method says why.
    """
    values = np.asarray(list(differences), dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    nonzero = values[values != 0.0]
    dropped = int(values.size - nonzero.size)
    n = int(nonzero.size)
    if n == 0:
        return {"statistic": 0.0, "p_value": 1.0, "method": "no non-zero differences", "n": 0, "dropped_zeros": dropped}

    ranks = _average_ranks(np.abs(nonzero))
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    statistic = min(positive, negative)
    has_ties = len(set(np.abs(nonzero))) != n

    if n <= 15 and not has_ties:
        p_value = _exact_two_sided_p(ranks, statistic)
        method = "exact"
    else:
        mean = n * (n + 1) / 4.0
        variance = n * (n + 1) * (2 * n + 1) / 24.0
        if has_ties:
            _, counts = np.unique(np.abs(nonzero), return_counts=True)
            variance -= float(np.sum(counts ** 3 - counts)) / 48.0
        if variance <= 0:
            return {"statistic": statistic, "p_value": 1.0, "method": "degenerate ranks", "n": n, "dropped_zeros": dropped}
        z = (abs(statistic - mean) - 0.5) / math.sqrt(variance)
        p_value = math.erfc(abs(z) / math.sqrt(2.0))
        # The approximation is asymptotic and can return a p below the smallest value the
        # sample could produce: at six pairs with tied magnitudes it reaches 0.026 against an
        # exact floor of 0.031. Nothing this module reports may be stronger than the data
        # supports, so the floor is applied here as well as stated in the docstring. With ties
        # the true floor is a little above 2/2**n, so this is a floor and not a proof.
        p_value = max(p_value, minimum_attainable_p(n))
        method = "normal approximation" + (" with tie correction" if has_ties else "")
    return {
        "statistic": float(statistic),
        "p_value": float(min(1.0, p_value)),
        "method": method,
        "n": n,
        "dropped_zeros": dropped,
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged, which is what the signed-rank test needs."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    position = 0
    while position < values.size:
        end = position
        while end + 1 < values.size and sorted_values[end + 1] == sorted_values[position]:
            end += 1
        ranks[order[position : end + 1]] = (position + end) / 2.0 + 1.0
        position = end + 1
    return ranks


def _exact_two_sided_p(ranks: np.ndarray, statistic: float) -> float:
    """Exact p by counting sign patterns whose smaller rank sum is at most ``statistic``."""
    total = float(ranks.sum())
    counts = {0.0: 1}
    for rank in ranks:
        updated: dict[float, int] = {}
        for value, count in counts.items():
            for candidate in (value, value + float(rank)):
                updated[candidate] = updated.get(candidate, 0) + count
        counts = updated
    extreme = sum(count for value, count in counts.items() if min(value, total - value) <= statistic + 1e-9)
    patterns = 2 ** len(ranks)
    return min(1.0, extreme / patterns)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the order they were given.

    The correction the proposal names: sort the p-values, multiply the smallest by
    the number of tests, the next by one fewer, and so on, then enforce monotonicity
    so an adjusted value is never smaller than the one before it.

    Args:
        p_values: Raw two-sided p-values.

    Returns:
        Adjusted p-values, same order, each in 0..1.
    """
    values = [float(min(max(p, 0.0), 1.0)) for p in p_values]
    m = len(values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda index: values[index])
    adjusted = [0.0] * m
    running = 0.0
    for position, index in enumerate(order):
        candidate = min(1.0, values[index] * (m - position))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def rank_biserial(differences: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation, the effect size for a signed-rank test.

    ``(sum of positive ranks - sum of negative ranks) / total rank``, in -1..1, where
    0 means the two sides are balanced and +-1 means every pair moved one way.
    """
    values = np.asarray(list(differences), dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values) & (values != 0.0)]
    if values.size == 0:
        return 0.0
    ranks = _average_ranks(np.abs(values))
    positive = float(ranks[values > 0].sum())
    negative = float(ranks[values < 0].sum())
    total = positive + negative
    return 0.0 if total == 0 else (positive - negative) / total


def cohens_dz(differences: Sequence[float]) -> float | None:
    """Cohen's dz: mean difference over the standard deviation of the differences."""
    values = np.asarray(list(differences), dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return None
    spread = float(values.std(ddof=1))
    if spread == 0.0:
        return None
    return float(values.mean() / spread)


def effect_intervals(
    differences: Sequence[float],
    *,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Interval | None]:
    """Bootstrap intervals for the two effect sizes of a paired test.

    The point estimates :func:`rank_biserial` and :func:`cohens_dz` return are what a
    table prints beside a p-value, and on their own they say nothing about how well
    the sample pins them down: ``+0.62`` from 440 images and ``+0.62`` from 15 are the
    same characters. Both are resampled here the same way the interval on the mean is,
    over the paired differences, with the same percentile rule, so a row can quote an
    effect size and its interval from one computation.

    A resample whose differences are all identical has no rank-biserial (there is
    nothing to rank) and no dz (the spread is zero); those draws are dropped, and when
    fewer than :data:`MIN_PAIRS` usable draws remain the interval is ``None`` rather
    than a narrow-looking interval computed from a handful of resamples.

    Args:
        differences: One difference per pair.
        iterations: Bootstrap resamples.
        confidence: Interval coverage.
        seed: Bootstrap seed. Callers pass a seed of their own so this stream cannot
            shift the interval on the mean.

    Returns:
        ``{rank_biserial: Interval | None, dz: Interval | None}``.
    """
    values = np.asarray(list(differences), dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    empty: dict[str, Interval | None] = {"rank_biserial": None, "dz": None}
    if values.size < 2:
        return empty
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, values.size, size=(int(iterations), values.size))
    alpha = (1.0 - confidence) / 2.0

    def summarise(samples: list[float], label: str) -> Interval | None:
        if len(samples) < max(MIN_PAIRS, 1):
            return None
        array = np.asarray(samples, dtype=np.float64)
        low, high = np.quantile(array, [alpha, 1.0 - alpha])
        return Interval(
            float(low),
            float(high),
            confidence,
            int(iterations),
            int(seed),
            method=f"percentile bootstrap over pairs ({label}, {len(samples)} usable resamples)",
        )

    rank_samples = [rank_biserial(values[row]) for row in draws]
    dz_samples: list[float] = []
    for row in draws:
        value = cohens_dz(values[row])
        if value is not None and math.isfinite(value):
            dz_samples.append(value)
    return {
        "rank_biserial": summarise(rank_samples, "rank-biserial"),
        "dz": summarise(dz_samples, "Cohen's dz"),
    }


def seed_variance_rule(difference: float, seed_means: Sequence[float]) -> dict[str, Any]:
    """The proposal's third condition: the difference must beat the between-seed noise.

    Section 5.6 says a difference counts only if it is "larger than the variance
    between seeds". A difference and a variance are not in the same units, so the
    comparison applied is against the between-seed standard deviation, which is the
    spread that sentence means; the variance is reported beside it so a reader can see
    the number the sentence itself names. ``PAPER_NOTES`` states the same rule, and the
    returned ``note`` says which two numbers were compared.

    Args:
        difference: The mean difference being judged.
        seed_means: One mean difference per seed, at least two.

    Returns:
        ``{passed, difference, between_seed_variance, between_seed_sd, n_seeds}``.
        With fewer than two seeds the rule cannot be applied and ``passed`` is
        ``None``, which the verdict treats as unmet rather than met.
    """
    values = [float(value) for value in seed_means if value is not None and np.isfinite(value)]
    if len(values) < 2:
        return {
            "passed": None,
            "difference": float(difference),
            "between_seed_variance": None,
            "between_seed_sd": None,
            "n_seeds": len(values),
            "note": "fewer than two seeds: the between-seed variance cannot be estimated",
        }
    variance = float(np.var(values, ddof=1))
    sd = float(math.sqrt(variance))
    return {
        # The comparison is against the standard deviation, not the variance. A difference
        # and a spread are in the same units; a difference and a squared spread are not, so
        # the literal reading of "larger than the variance between seeds" accepted
        # differences far inside the seed-to-seed noise. Both numbers are still reported so
        # a reader can see the comparison they expect.
        "passed": bool(abs(difference) > sd),
        "difference": float(difference),
        "between_seed_variance": variance,
        "between_seed_sd": sd,
        "n_seeds": len(values),
        "note": (
            "|difference| compared against the between-seed standard deviation "
            f"{sd:.4f} (the variance is {variance:.4f}; a difference and a variance are not "
            "in the same units)"
        ),
    }


def paired_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    label: str,
    unit: str,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    seed_means: Sequence[float] | None = None,
    min_pairs: int = MIN_PAIRS,
) -> PairedTest:
    """Compare two paired samples: interval, signed-rank test, effect sizes, verdict.

    Args:
        a: The treatment values, one per pair.
        b: The reference values, one per pair, in the same order.
        label: What is being compared, for the report.
        unit: ``image`` or ``seed``.
        iterations: Bootstrap resamples for the interval.
        confidence: Interval coverage.
        seed: Bootstrap seed.
        seed_means: Per-seed mean differences, for the between-seed variance rule.
        min_pairs: Below this the test is not run at all.

    Returns:
        The test. ``verdict`` and ``reasons`` say what the numbers mean; nothing here
        reports a p-value from a sample too small to support one.
    """
    differences = paired_differences(a, b)
    n = int(differences.size)
    finite = np.isfinite(differences)
    if not finite.all():
        # A bootstrap over values that are not finite produces an interval that looks like
        # an interval. An image with no ground truth has no AP, and a row measured on those
        # images cannot be summarised by a mean, so nothing is reported for it.
        dropped = int((~finite).sum())
        refused = PairedTest(
            label=label,
            unit=unit,
            n=n,
            mean_difference=float("nan"),
            median_difference=float("nan"),
            interval=Interval(low=float("nan"), high=float("nan"), confidence=confidence,
                              iterations=iterations, seed=seed),
        )
        refused.dropped_non_finite = dropped
        refused.verdict = "not evaluable: non-finite per-image values"
        refused.reasons = [
            f"{dropped} of {n} paired values are not finite, so there is no mean to put an "
            "interval around; an image with no ground truth has no AP, and averaging over "
            "fewer images than the row claims would be a number with a footnote, not a result"
        ]
        return refused

    # A constant shift arrives as float noise rather than exact equality (0.1+0.05 repeated
    # differs in the last bits), so the test is a tolerance, not an equality. AP lives in
    # [0, 1] and is quantised by the number of recall thresholds, so 1e-12 is far below any
    # real difference and far above the noise a constant shift produces.
    spread = float(np.ptp(differences)) if n > 1 else 0.0
    if n >= min_pairs and spread <= 1e-12:
        # Every pair differs by the same amount. The signed-rank would return a small p from
        # n identical signs, which is not a weak result but no result: there is nothing to
        # rank. Refused before the test, so no p-value can be quoted from it.
        flat = PairedTest(
            label=label,
            unit=unit,
            n=n,
            mean_difference=float(differences.mean()),
            median_difference=float(np.median(differences)),
            interval=Interval(low=float(differences.mean()), high=float(differences.mean()),
                              confidence=confidence, iterations=iterations, seed=seed),
        )
        flat.verdict = "not evaluable: no variance in the differences"
        flat.dropped_zeros = int(np.sum(differences == 0.0))
        flat.effective_n = 0
        flat.reasons = [
            f"all {n} paired differences are the same value ({float(differences.mean()):+.4f}); "
            "a signed-rank test on zero variance has nothing to rank, so its p-value would "
            "describe the sample size rather than the difference"
        ]
        return flat

    interval = bootstrap_interval(differences, iterations=iterations, confidence=confidence, seed=seed)
    # The effect sizes are resampled on their own seed, two steps away from the one the
    # mean's interval used, so adding them cannot move a number an earlier report quoted.
    effects = effect_intervals(
        differences, iterations=iterations, confidence=confidence, seed=int(seed) + 2
    )
    test = PairedTest(
        label=label,
        unit=unit,
        n=n,
        mean_difference=float(differences.mean()),
        median_difference=float(np.median(differences)),
        interval=interval,
        rank_biserial=rank_biserial(differences),
        dz=cohens_dz(differences),
        rank_biserial_interval=effects["rank_biserial"],
        dz_interval=effects["dz"],
        seed_rule=seed_variance_rule(float(differences.mean()), seed_means) if seed_means else None,
    )
    if n < min_pairs:
        test.verdict = "untestable: too few pairs"
        test.reasons = [
            f"{n} pairs is below the {min_pairs} a signed-rank test needs, and the smallest "
            f"two-sided p {n} pairs can produce is {minimum_attainable_p(n):.3f}"
        ]
        return test
    outcome = wilcoxon_signed_rank(differences)
    test.statistic = outcome["statistic"]
    test.p_value = outcome["p_value"]
    test.method = outcome["method"]
    # The n beside the p-value is the one the test used. The signed-rank drops zeros, and
    # a restorer that leaves a frame unchanged produces exactly those, so on a restored
    # row this number can be smaller than the split and has to be printed.
    test.effective_n = int(outcome["n"])
    test.dropped_zeros = int(outcome["dropped_zeros"])
    test.dropped_non_finite = int(np.sum(~np.isfinite(differences)))
    return test


def decide(
    test: PairedTest,
    *,
    alpha: float = ALPHA,
    p_adjusted: float | None = None,
) -> PairedTest:
    """Apply the proposal's decision rule to a computed test and fill in the verdict.

    All three conditions have to hold: the interval excludes zero, the Holm-adjusted
    p-value is below alpha, and the difference is larger than the between-seed
    variance. The verdict names the first condition that failed, so a table can say
    why a difference was not reported rather than only that it was not. A condition
    that could not be applied - a family with one seed has no between-seed variance
    to compare against - is reported as not evaluable, never as met.

    Args:
        test: A test from :func:`paired_test`.
        alpha: Two-sided significance level.
        p_adjusted: The Holm-adjusted p-value for this test, when the caller has the
            whole grid.

    Returns:
        The same test, with ``p_adjusted``, ``verdict`` and ``reasons`` set.
    """
    if test.p_value is None:
        # A test refused for a reason of its own keeps that reason. Overwriting it with
        # "untested" would lose the only sentence that says why no number exists.
        if test.verdict != "untestable: too few pairs" and not test.verdict.startswith(
            "not evaluable: "
        ):
            test.verdict = "untested"
        return test
    test.p_adjusted = p_adjusted if p_adjusted is not None else test.p_value
    reasons: list[str] = []
    if not test.interval.excludes_zero():
        test.verdict = "not supported: interval includes zero"
        reasons.append(f"the 95% interval {test.interval} contains zero")
        test.reasons = reasons
        return test
    if test.p_adjusted >= alpha:
        test.verdict = "not supported: does not survive Holm"
        corrected_over = getattr(test, "holm_tests", None)
        span = (
            f"across the {corrected_over} test(s) the correction covered"
            if corrected_over
            else "with no correction size recorded"
        )
        reasons.append(
            f"the Holm-adjusted p-value {test.p_adjusted:.4g} is not below {alpha} {span}; "
            f"the comparison itself rests on {test.n} pairs"
        )
        test.reasons = reasons
        return test
    rule = test.seed_rule
    if rule is None:
        # No between-seed variance was supplied at all, so the third condition of
        # the decision rule was never applied. Calling that "supported" reports a
        # difference the rule did not accept, which is how a single-seed family
        # produced a supported verdict beside a preamble claiming all three
        # conditions were applied.
        test.verdict = "not evaluable: between-seed variance needs two seeds"
        reasons.append(
            "the between-seed variance was not supplied, so the proposal's third condition "
            "could not be applied"
        )
        test.reasons = reasons
        return test
    if rule.get("passed") is None:
        test.verdict = "not evaluable: between-seed variance needs two seeds"
        reasons.append(
            rule.get("note", "fewer than two seeds: the between-seed variance cannot be estimated")
        )
        test.reasons = reasons
        return test
    if rule.get("passed") is not True:
        test.verdict = "not supported: smaller than between-seed variance"
        if rule.get("between_seed_variance") is None:
            reasons.append(rule.get("note", "the between-seed variance is not available"))
        else:
            reasons.append(
                f"the difference {test.mean_difference:+.4f} is not larger than the between-seed "
                f"standard deviation {rule['between_seed_sd']:.4f} "
                f"(variance {rule['between_seed_variance']:.4f})"
            )
        test.reasons = reasons
        return test
    test.verdict = "difference supported"
    reasons.append(f"the 95% interval {test.interval} excludes zero")
    reasons.append(f"Holm-adjusted p = {test.p_adjusted:.4g}")
    if rule is not None:
        reasons.append(
            f"the difference {test.mean_difference:+.4f} exceeds the between-seed standard "
            f"deviation {rule['between_seed_sd']:.4f}"
        )
    test.reasons = reasons
    return test


def per_image_ap(
    records: Sequence[Any],
    *,
    classes: Sequence[int],
    thresholds: Sequence[float] = (0.5,),
    metric: str = "ap50",
) -> np.ndarray:
    """Per-image average precision, over the classes that image actually contains.

    A per-image mAP over all twelve ExDark classes would score an image with one car
    as zero on the other eleven, which measures the class distribution rather than the
    detection. This averages AP over the classes present in that image, so the number
    answers "how well did this image's objects come out" and pairs cleanly between a
    restored frame and the raw one.

    Args:
        records: One :class:`src.metrics.ImageRecord` per image.
        classes: Class ids to evaluate, in COCO space.
        thresholds: IoU thresholds; ``(0.5,)`` gives AP@0.5, the ten COCO thresholds
            give AP@0.5:0.95.
        metric: ``ap50`` (first threshold) or ``ap95`` (mean over thresholds). The
            two are only different when ``thresholds`` holds more than one entry,
            so ``ap95`` with a single threshold raises instead of quietly returning
            the ``ap50`` number under the other name.

    Returns:
        One float per record, in the same order. Images with no ground truth in the
        evaluated classes get ``nan`` rather than a zero, so an image nobody annotated is
        never averaged in as a failure. They are not dropped from a paired test:
        :func:`paired_test` refuses the whole row when any paired difference is not finite
        ("not evaluable: non-finite per-image values"), because a mean over whichever images
        happened to produce a number is a result for a sample nobody chose. One such frame
        in the split therefore costs the comparison for that metric, and the refusal says so.
    """
    from src.metrics import match_predictions, score_dataset

    if metric not in {"ap50", "ap95"}:
        raise ValueError(f"metric must be 'ap50' or 'ap95', got {metric!r}")
    if metric == "ap95" and len(thresholds) < 2:
        raise ValueError(
            "metric='ap95' needs the ten COCO thresholds; with "
            f"{len(thresholds)} threshold(s) it would return the ap50 number under the "
            "ap95 name, which is how the yolo11s table ended up repeating itself"
        )

    values = np.full(len(records), np.nan, dtype=np.float64)
    for position, record in enumerate(records):
        match = match_predictions([record], list(classes), list(thresholds))
        present = [cls for cls in match.classes if float(match.n_ground_truth.get(cls, 0.0)) > 0]
        if not present:
            continue
        scores = score_dataset(match)
        if metric == "ap50":
            values[position] = float(np.mean([scores[cls][0] for cls in present]))
        else:
            values[position] = float(np.mean([scores[cls][1] for cls in present]))
    return values


#: The per-image metrics the report carries, in the order it prints them.
PER_IMAGE_METRICS: tuple[str, ...] = ("map50", "map50_95")


def per_image_scores(
    records: Sequence[Any],
    *,
    classes: Sequence[int],
) -> dict[str, np.ndarray]:
    """Both reported per-image metrics, from one pass over the same records.

    Kept together on purpose: the mAP@0.5:0.95 column and the mAP@0.5 column were
    once computed by two calls that drifted apart, and the second silently reused
    the first's arguments, so the report showed identical rows for both metrics.
    One function, one place to be wrong, and a test that the two differ.
    """
    from src.metrics import COCO_IOU_THRESHOLDS

    return {
        "map50": per_image_ap(records, classes=classes, thresholds=(0.5,), metric="ap50"),
        "map50_95": per_image_ap(
            records, classes=classes, thresholds=COCO_IOU_THRESHOLDS, metric="ap95"
        ),
    }


def image_level_transfer(
    quality: Mapping[str, Mapping[str, float]],
    image_ids: Sequence[str],
    treatment: Sequence[float],
    reference: Sequence[float],
    *,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    min_points: int = 30,
    label: str = "image-level transfer coefficient",
    x_of: Callable[[Mapping[str, float]], float] | None = None,
    axis: str = "brisque",
    quality_direction: str = "higher-is-better",
) -> dict[str, Any]:
    """The transfer coefficient at the image level: slope of delta-AP on delta-BRISQUE
    improvement.

    **The x axis is oriented so that larger is better quality**, which is what makes the sign
    of the slope readable: ``raw - restored``, and BRISQUE is lower-is-better, so a larger
    value means a better frame. A positive slope then means better quality went with better
    detection, and a slope at or below zero means it did not. The earlier orientation
    (``restored - raw``) was the other way round, and the sentence that travelled with the
    coefficient read the sign backwards because of it.

    The proposal defines the coefficient as the slope of the regression of the change in the
    detection score on the change in the quality score. At one point per family per seed it
    has three points and describes almost nothing; per image it has 2,557, which is the level
    the sentence in the paper actually claims.

    **The pairing is by image identity, not by position.** ``quality`` is keyed by image id, so
    each pair is assembled by looking the id up and a reordered file cannot silently pair one
    frame's quality with another frame's detection. What the identity check catches is the
    other failure: a quality file from a different run, whose ids are not these records' ids.
    That raises rather than dropping the odd row, because a file that does not describe these
    images describes something else.

    Args:
        quality: ``{image id: {"raw": score, "restored": score}}``, from Stage 3's
            ``quality.json``.
        image_ids: The ids of the records, in the order ``treatment`` and ``reference`` are in.
        treatment: Per-image detection scores for the restored row.
        reference: Per-image detection scores for the baseline row, same order.
        iterations: Bootstrap resamples for the interval on the slope.
        confidence: Interval coverage.
        seed: Bootstrap seed.
        min_points: Fewest pairs a slope is reported for. Higher than the seed-level floor on
            purpose: a slope over a handful of images is the same problem at a smaller scale.
        label: Name used in the returned record.
        x_of: How to read the x value out of one entry of ``quality``. The default is the
            **improvement** in the paired score, ``raw - restored``, which is what BRISQUE
            gives and which is oriented so that larger is better.
            The secondary axis is an *amount of change*, not a pair of scores, and passes
            ``lambda entry: entry["change_lpips"]``; it has no quality direction at all, and
            ``quality_direction`` must say so.
        axis: Name of the quality axis in the returned record, so a table cannot print a
            LPIPS slope under a BRISQUE heading.
        quality_direction: Which way is better on this axis. ``higher-is-better`` for the
            improvement axes; anything else means the axis has no quality reading and its
            sign must not be interpreted as transfer.

    Returns:
        The :func:`transfer_coefficient` record, plus ``level``, ``n_paired`` and
        ``missing_quality``. When frames are missing their scores the slope is refused with a
        note that names how many, rather than fitted on whatever was left.

    Raises:
        ValueError: when the three sequences disagree in length, when an id repeats, or when
            the quality file holds ids these records do not have.
    """
    image_ids = [str(value) for value in image_ids]
    if len(image_ids) != len(treatment) or len(image_ids) != len(reference):
        raise ValueError(
            "image ids, treatment scores and reference scores must be the same length: "
            f"{len(image_ids)}, {len(treatment)}, {len(reference)}"
        )
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("the image ids repeat, so a pair would be counted more than once")
    unknown = sorted(set(quality) - set(image_ids))
    if unknown:
        raise ValueError(
            f"{len(unknown)} image id(s) in the quality file are not in these records, for "
            f"example {unknown[0]!r}: that file describes a different run's frames"
        )
    missing = [image_id for image_id in image_ids if image_id not in quality]
    if missing:
        return {
            "label": label,
            "level": "image",
            "slope": None,
            "interval": None,
            "r": None,
            "n": 0,
            "n_paired": 0,
            "missing_quality": len(missing),
            "note": (
                f"{len(missing)} of {len(image_ids)} image(s) have no quality score, for "
                "example " + ", ".join(missing[:3]) + "; a slope fitted on the rest would be "
                "a slope for a subset nobody chose"
            ),
        }

    # Improvement, not change: larger is a better frame. See the docstring.
    read_x = x_of or (lambda entry: float(entry["raw"]) - float(entry["restored"]))
    x = np.asarray([read_x(quality[image_id]) for image_id in image_ids], dtype=np.float64)
    y = np.asarray(list(treatment), dtype=np.float64) - np.asarray(list(reference), dtype=np.float64)
    coefficient = transfer_coefficient(
        y,
        x,
        iterations=iterations,
        confidence=confidence,
        seed=seed,
        min_points=min_points,
        label=label,
    )
    coefficient.update(
        {
            "level": "image",
            "n_paired": int(np.sum(np.isfinite(x) & np.isfinite(y))),
            "missing_quality": 0,
            "quality_axis": str(axis),
            "quality_direction": str(quality_direction),
            "paired_by": "image id",
        }
    )
    return coefficient


def correct_across_tables(
    tables: Mapping[str, Sequence[PairedTest]],
    *,
    alpha: float = ALPHA,
) -> int:
    """Apply **one** Holm correction across every test in the tables it is given.

    :func:`compare_grid` corrects within one grid, which is one metric for one detector. The
    report prints several tables side by side and a reader compares across them: a correction
    that covers nine tests while thirty-six are reported lets the same delta pass in one table
    and fail in another. This applies the correction over the whole set and rewrites each
    test's ``p_adjusted``, ``holm_tests`` and verdict, so every row states how many tests its
    p-value was corrected for.

    The caller decides the family. ``scripts/run_stats.py`` passes the headline tests only,
    because the descriptive image-level rows are relabelled by :func:`as_descriptive`, which
    drops the adjustment on purpose: a corrected p reads as a test result and those rows are
    not tests. On this design the family is empty - a headline row with three runs claims no
    p-value - so the report correctly prints that no row enters a correction at all.

    Args:
        tables: ``{table name: tests}``, in the order the report will print them.
        alpha: Two-sided level the adjusted p-values are judged against.

    Returns:
        How many tests the correction covered.
    """
    flat = [
        test
        for tests in tables.values()
        for test in tests
        if test.p_value is not None and np.isfinite(test.p_value)
    ]
    if not flat:
        return 0
    adjusted = holm_bonferroni([float(test.p_value) for test in flat])
    for test, value in zip(flat, adjusted):
        test.holm_tests = len(flat)
        decide(test, alpha=alpha, p_adjusted=float(value))
    return len(flat)


def dataset_level_difference(
    treatment: Sequence[Any],
    reference: Sequence[Any],
    *,
    classes: Sequence[int],
    thresholds: Sequence[float] | None = None,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    metric: str = "ap50",
) -> dict[str, Any]:
    """The headline drop, with an interval for the estimand the headline claims.

    Two different quantities are easy to confuse and are kept apart here on purpose:

    * the **per-image** interval (:func:`paired_test`) is a bootstrap over the mean of the
      per-image differences. It answers "on an average image, how much does the score
      move";
    * the **dataset-level** interval is a bootstrap over the change in the dataset's own
      mAP. It answers "how much does the number in the table move", and it is the one the
      headline sentence needs.

    They are close but not the same, because mAP is a mean of per-class APs computed from
    pooled detections, not a mean of per-image scores. Reporting the per-image interval
    beside a claim about the dataset's mAP is how a paper ends up with an interval for an
    estimand it never claimed.

    The resample is shared between the two arms: the same images are drawn for both, which
    is what keeps the comparison paired.

    Args:
        treatment: Per-image records for the restored row, one per image.
        reference: Per-image records for the baseline row, in the same order.
        classes: The class ids to score, in the order mAP averages over.
        thresholds: IoU thresholds; defaults to the ten COCO thresholds.
        iterations: Bootstrap resamples.
        confidence: Interval coverage.
        seed: Bootstrap seed.
        metric: ``ap50`` or ``ap50_95``.

    Returns:
        ``{treatment, reference, difference, interval, iterations, seed, unit, estimand}``,
        where ``unit`` is ``image`` and ``estimand`` is the sentence that has to travel with
        the number.

    Raises:
        ValueError: when the two record lists are not the same length, or when ``metric``
            is not one of the two the rows report.
    """
    from src.metrics import COCO_IOU_THRESHOLDS, match_predictions, score_dataset

    if metric not in ("ap50", "ap50_95"):
        raise ValueError(f"metric must be ap50 or ap50_95, got {metric!r}")
    treatment = list(treatment)
    reference = list(reference)
    if len(treatment) != len(reference):
        raise ValueError(
            f"the two rows hold different numbers of images ({len(treatment)} against "
            f"{len(reference)}), so they cannot be resampled together"
        )
    if not treatment:
        raise ValueError("no records to bootstrap")
    # Position is what pairs the arms, so the images have to be the same images in the same
    # order. Two rows collected over the same split in a different order would otherwise be
    # resampled together as if they were the same frames.
    treatment_ids = [str(getattr(record, "image_id", index)) for index, record in enumerate(treatment)]
    reference_ids = [str(getattr(record, "image_id", index)) for index, record in enumerate(reference)]
    if treatment_ids != reference_ids:
        raise ValueError(
            "the two rows do not hold the same images in the same order, so pairing them "
            "would compare different frames"
        )
    thresholds = tuple(thresholds) if thresholds is not None else COCO_IOU_THRESHOLDS
    position = 0 if metric == "ap50" else 1

    def mean_ap(match: Any, weights: np.ndarray | None = None) -> float:
        # Only the classes with ground truth, which is the set COCO averages over: a class
        # nobody annotated has no AP, and its nan (or a zero) would change the estimand the
        # interval is supposed to describe. Under a resample a class can also be emptied by
        # the draw, and then it is left out of that draw's mean rather than scored zero.
        scores = score_dataset(match, weights=weights)
        present = [cls for cls in match.classes if match.n_ground_truth[cls] > 0]
        values = [float(scores[cls][position]) for cls in present]
        finite = [value for value in values if np.isfinite(value)]
        return float(np.mean(finite)) if finite else float("nan")

    treatment_match = match_predictions(treatment, list(classes), list(thresholds))
    reference_match = match_predictions(reference, list(classes), list(thresholds))
    treatment_point = mean_ap(treatment_match)
    reference_point = mean_ap(reference_match)

    n_images = len(treatment)
    rng = np.random.default_rng(seed)
    deltas = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        # One draw, two arms: the pairing is the whole point of the comparison.
        sample = rng.integers(0, n_images, size=n_images)
        weights = np.bincount(sample, minlength=n_images).astype(np.float64)
        deltas[iteration] = mean_ap(treatment_match, weights) - mean_ap(reference_match, weights)

    # The replicates ARE the sampling distribution of the statistic, so their percentiles are
    # the interval. Passing them back through bootstrap_interval resamples them and reports the
    # interval of the mean of the replicates, roughly sqrt(iterations) too narrow.
    interval = percentile_interval(
        deltas, confidence=confidence, iterations=iterations, seed=seed
    )
    return {
        "treatment": treatment_point,
        "reference": reference_point,
        "difference": treatment_point - reference_point,
        "interval": interval,
        "iterations": int(iterations),
        "seed": int(seed),
        "metric": metric,
        "unit": "image",
        "estimand": (
            f"change in the dataset's mAP@{'0.5' if metric == 'ap50' else '0.5:0.95'} "
            "(mAP recomputed on each resampled image set), not the mean per-image difference"
        ),
        "resamples_shared_between_arms": True,
    }


def transfer_coefficient(
    delta_metric: Sequence[float],
    delta_quality: Sequence[float],
    *,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    min_points: int = 3,
    label: str = "transfer coefficient",
) -> dict[str, Any]:
    """Slope of delta-mAP on delta-quality, with a bootstrap interval.

    The proposal defines the transfer coefficient as "the change in mAP per unit
    change in LPIPS, computed per family and per dataset" and, exactly, as "the slope
    of the regression of delta-mAP on delta-LPIPS across images, with its confidence
    interval". A coefficient at or below zero means image quality does not transfer to
    detection **provided the quality axis is oriented so that larger is better**, which
    every caller here does: the image level passes the BRISQUE improvement
    (``raw - restored``) and the seed level passes the LPIPS improvement
    (``input - restored``). On an axis where larger is worse the sign means the opposite,
    and stating the orientation is the only thing that keeps the sentence true.

    LPIPS needs a reference image, and the only dataset that has boxes (ExDark) has no
    references while the only one with references (LOL) has no boxes. The level at
    which both quantities exist is therefore one point per family per seed: delta-mAP
    from ExDark against delta-LPIPS from LOL. ``level`` is passed through so the report
    always says which level produced the number.

    Args:
        delta_metric: Change in mAP per point (restored minus raw).
        delta_quality: Change in LPIPS per point, same order.
        iterations: Bootstrap resamples for the interval on the slope.
        confidence: Interval coverage.
        seed: Bootstrap seed.
        min_points: Fewest points a slope is reported for.
        label: Name used in the returned ``note``.

    Returns:
        ``{slope, interval, r, n, level, note}``. With too few points, or a constant
        predictor, ``slope`` is ``None`` and ``note`` says which condition failed; the
        caller reports the refusal rather than a number.
    """
    x = np.asarray(list(delta_quality), dtype=np.float64).reshape(-1)
    y = np.asarray(list(delta_metric), dtype=np.float64).reshape(-1)
    if x.size != y.size:
        raise ValueError(f"delta-metric and delta-quality differ in length: {y.size} against {x.size}")
    keep = np.isfinite(x) & np.isfinite(y)
    refused = int((~keep).sum())
    x, y = x[keep], y[keep]
    n = int(x.size)
    if refused:
        # A non-finite point is refused, not dropped. Everywhere else in this project a metric
        # that could not be computed refuses the row; dropping it here would report a slope over
        # whichever families happened to produce a number, with n saying how many survived and
        # nothing saying which were left out.
        return {
            "label": label,
            "slope": None,
            "interval": None,
            "r": None,
            "n": n,
            "refused_points": refused,
            "note": (
                f"{refused} of {refused + n} point(s) is not a finite number, so the slope is "
                "refused rather than fitted to the points that happened to compute"
            ),
        }
    if n < min_points:
        return {
            "label": label,
            "slope": None,
            "interval": None,
            "r": None,
            "n": n,
            "note": f"{n} point(s) is below the {min_points} a slope is reported for",
        }
    if float(np.ptp(x)) == 0.0:
        return {
            "label": label,
            "slope": None,
            "interval": None,
            "r": None,
            "n": n,
            "note": "every point has the same change on the x axis, so the slope is undefined",
        }
    slope = float(np.polyfit(x, y, 1)[0])
    generator = np.random.default_rng(seed)
    draws = []
    for _ in range(max(int(iterations), 1)):
        index = generator.integers(0, n, size=n)
        if float(np.ptp(x[index])) == 0.0:
            continue
        draws.append(float(np.polyfit(x[index], y[index], 1)[0]))
    alpha = (1.0 - confidence) / 2.0
    if draws:
        low, high = np.quantile(np.asarray(draws), [alpha, 1.0 - alpha])
        interval = Interval(float(low), float(high), confidence, int(iterations), int(seed))
    else:
        interval = Interval(slope, slope, confidence, int(iterations), int(seed), "no usable resample")
    correlation = float(np.corrcoef(x, y)[0, 1]) if n > 2 and np.std(x) > 0 and np.std(y) > 0 else None
    return {
        "label": label,
        "slope": slope,
        "interval": interval.to_dict(),
        "r": correlation,
        "n": n,
        "note": (
            "slope of delta-mAP on delta-quality, with quality oriented so that larger is "
            "better; a coefficient at or below zero means better quality does not go with "
            "better detection. The orientation is part of the definition: on an axis where "
            "larger is worse the same data would give the opposite sign"
        ),
    }


def spearman(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """Spearman's rank correlation with a two-sided p-value, without scipy.

    Used for the proposal's section 5.7 question: is an image metric related to
    detection at the image level? Ranks are averaged over ties, and the p-value comes
    from the t approximation on the rank correlation, which is accurate enough above
    about ten pairs and is labelled as such.

    Args:
        x: First variable, one value per unit.
        y: Second variable, same order.

    Returns:
        ``{rho, p_value, n, method}``; ``rho`` is ``None`` with fewer than three
        usable pairs.
    """
    left = np.asarray(list(x), dtype=np.float64).reshape(-1)
    right = np.asarray(list(y), dtype=np.float64).reshape(-1)
    if left.size != right.size:
        raise ValueError(f"spearman inputs differ in length: {left.size} against {right.size}")
    keep = np.isfinite(left) & np.isfinite(right)
    left, right = left[keep], right[keep]
    n = int(left.size)
    if n < 3:
        return {"rho": None, "p_value": None, "n": n, "method": f"fewer than three pairs ({n})"}
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    if np.ptp(left_ranks) == 0.0 or np.ptp(right_ranks) == 0.0:
        # A constant variable has no ranks to correlate: np.corrcoef returns nan, the
        # perfect-agreement branch is False for nan, the t approximation is nan, and the
        # incomplete beta clamps nan to 0.0 - so the function reported p = 0.0, the strongest
        # p-value there is, for a comparison that measured nothing. Same degenerate case
        # transfer_coefficient refuses one function over.
        flat = "x" if np.ptp(left_ranks) == 0.0 else "y"
        return {
            "rho": None,
            "p_value": None,
            "n": n,
            "method": (
                f"{flat} is constant across all {n} pairs, so there is no rank correlation to "
                "measure and no p-value to report"
            ),
        }
    rho = float(np.corrcoef(left_ranks, right_ranks)[0, 1])
    if n < MIN_SPEARMAN_PAIRS:
        return {
            "rho": rho,
            "p_value": None,
            "n": n,
            "method": (
                f"{n} pairs: the smallest two-sided p a permutation test can reach is "
                f"{2.0 / math.factorial(n):.3f}, so no p-value is reported"
            ),
        }
    if abs(rho) >= 1.0 - 1e-12:
        # The t approximation gives 0 here, and no finite sample can attain that: with n pairs
        # the smallest attainable two-sided p is 2/n!. Reporting 0.0 puts a p-value in a table
        # the data cannot support, so the floor is reported and named instead.
        floor = 2.0 / math.factorial(n)
        return {
            "rho": rho,
            "p_value": floor,
            "n": n,
            "method": (
                "perfect rank agreement: the t approximation gives 0, which no finite sample "
                f"can attain, so the smallest attainable two-sided p at n={n} is reported "
                f"({floor:.2e}) and named as the floor rather than as a measurement"
            ),
        }
    statistic = rho * math.sqrt((n - 2) / max(1e-12, 1.0 - rho * rho))
    # Two-sided p from Student's t with n-2 degrees of freedom, via the incomplete beta.
    p_value = _student_t_two_sided(abs(statistic), n - 2)
    return {"rho": rho, "p_value": float(p_value), "n": n, "method": "t approximation on ranks"}


def _student_t_two_sided(t: float, degrees: int) -> float:
    """Two-sided p for a t statistic, using the regularised incomplete beta."""
    if degrees <= 0:
        return 1.0
    x = degrees / (degrees + t * t)
    return _betainc(degrees / 2.0, 0.5, x)


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta, by continued fraction (Numerical Recipes 6.4)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    front = math.exp(log_beta) / a
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc(b, a, 1.0 - x)
    tiny = 1e-30
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    result = d
    for step in range(1, 200):
        m = step
        numerator = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1.0 + numerator * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + numerator / c
        c = c if abs(c) > tiny else tiny
        result *= d * c
        numerator = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + numerator * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + numerator / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return min(1.0, max(0.0, front * result))


def compare_grid(
    per_image: Mapping[str, Sequence[float]],
    *,
    families: Mapping[str, Sequence[str]],
    baselines: Sequence[str],
    unit: str = "image",
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    alpha: float = ALPHA,
    min_pairs: int = MIN_PAIRS,
) -> list[PairedTest]:
    """Every family against every baseline, with Holm applied across the whole grid.

    The adjusted p-value and the verdict it produces are what a caller that wants a decision
    should read. ``scripts/run_stats.py`` does not: it relabels these rows as descriptive with
    :func:`as_descriptive`, which drops the adjustment deliberately, because the images of one
    arm are not independent replicates and a corrected p there would read as a test result.

    This is the comparison the thesis needs and the reason the correction exists: nine
    tests (three families by three baselines) are run at once, so an uncorrected p-value
    would find a "significant" family by chance about a third of the time. Each family
    is represented by the mean over its seeds per unit, which keeps the pairing intact:
    the unit is the image, and a seed is a replicate of the same treatment rather than a
    separate sample.

    Args:
        per_image: ``{label: scores}`` where a label is either a baseline name
            (``none``) or a family seed (``ae(seed=0)``), and the scores are one value
            per unit in the same order for every label.
        families: ``{family: [labels, one per seed]}``.
        baselines: The baseline labels to compare against.
        unit: What one pair is, for the report: ``image`` or ``seed``.
        iterations: Bootstrap resamples for each interval.
        confidence: Interval coverage.
        seed: Bootstrap seed.
        alpha: Two-sided level the Holm-adjusted p-values are judged against.
        min_pairs: Below this a test is reported as untestable.

    Returns:
        One :class:`PairedTest` per family per baseline, in family order then baseline
        order, with ``p_adjusted`` and ``verdict`` filled in.

    Raises:
        ValueError: when a family seed or a baseline is missing, or when two labels do
            not have the same number of units, because a silent pairing of different
            images would be worse than no number at all.
    """
    lengths = {label: len(list(values)) for label, values in per_image.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"per-image scores differ in length, so they cannot be paired: {lengths}")

    tests: list[PairedTest] = []
    for family, labels in families.items():
        missing = [label for label in labels if label not in per_image]
        if missing:
            raise ValueError(f"family {family} is missing its seed rows: {missing}")
        stacked = np.vstack([np.asarray(per_image[label], dtype=np.float64) for label in labels])
        family_mean = stacked.mean(axis=0)
        for baseline in baselines:
            if baseline not in per_image:
                raise ValueError(f"baseline {baseline} has no per-image scores")
            reference = np.asarray(per_image[baseline], dtype=np.float64)
            seed_means = [
                float(np.nanmean(np.asarray(per_image[label], dtype=np.float64) - reference))
                for label in labels
            ]
            test = paired_test(
                family_mean,
                reference,
                label=f"{family} vs {baseline}",
                unit=unit,
                iterations=iterations,
                confidence=confidence,
                seed=seed,
                # Always supplied, even with one seed: an empty rule is what let a
                # single-seed family reach "difference supported" while the report
                # said all three conditions had been applied.
                seed_means=seed_means,
                min_pairs=min_pairs,
            )
            tests.append(test)

    tested = [test for test in tests if test.p_value is not None]
    adjusted = holm_bonferroni([test.p_value for test in tested])
    for test, value in zip(tested, adjusted):
        # Every adjusted test carries the size of the family it was adjusted across, so a
        # table can print "N tests contribute to Holm" and a reader can count them.
        test.holm_tests = len(tested)
        decide(test, alpha=alpha, p_adjusted=value)
    for test in tests:
        if test.p_value is None:
            test.holm_tests = 0
            decide(test, alpha=alpha)
    return tests


def seed_level_compare(
    means: Mapping[str, Sequence[float]],
    *,
    families: Mapping[str, Sequence[str]],
    baselines: Sequence[str],
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    alpha: float = ALPHA,
) -> list[PairedTest]:
    """The headline comparison: one point per training run.

    The experimental unit is the training run. The treatment was assigned to a run, and the
    images an arm was measured on are that one run's output, so a comparison whose n is the
    number of images treats one run as thousands of independent pieces of evidence. Here n is
    the number of runs behind the comparison - three on this design - and the interval is a
    percentile bootstrap over those points.

    No significance test is claimed. The smallest two-sided p three pairs can produce is 0.25,
    so the row reports the mean difference, its interval and the spread across runs, and says in
    its verdict that no test is claimed rather than leaving a p-value's absence to be read as an
    oversight.

    Args:
        means: ``{label: values}`` for the family seeds and the baselines. One value per label is
            the usual case; a label measured over more than one unit per run is averaged into its
            point, so a caller can pass either the row's own metric or its per-image scores.
        families: ``{family: [labels, one per seed]}``.
        baselines: The baseline labels to compare against.
        iterations: Bootstrap resamples for each interval.
        confidence: Interval coverage.
        seed: Bootstrap seed.
        alpha: Two-sided level, applied only if a design ever carries enough runs for a test.

    Returns:
        One :class:`PairedTest` per family per baseline, in family order then baseline order,
        each with ``role`` :data:`HEADLINE` and ``unit`` ``seed``.

    Raises:
        ValueError: when a baseline is missing, because a comparison against a row that is not
            there is not a comparison.
    """
    tests: list[PairedTest] = []
    for family, labels in families.items():
        for baseline in baselines:
            if baseline not in means:
                raise ValueError(f"baseline {baseline} has no seed means")
            reference = np.asarray(means[baseline], dtype=np.float64)
            treatment = np.asarray(
                [float(np.nanmean(np.asarray(means[label], dtype=np.float64))) for label in labels],
                dtype=np.float64,
            )
            if reference.size == 1:
                reference = np.repeat(reference, treatment.size)
            test = paired_test(
                treatment,
                reference,
                label=f"{family} vs {baseline}",
                unit="seed",
                iterations=iterations,
                confidence=confidence,
                seed=seed,
                # No seed means: at the seed level the points being compared are the seed
                # means, so applying the between-seed spread to the same numbers would judge
                # the sample against its own variance.
                seed_means=None,
                min_pairs=MIN_PAIRS,
            )
            test.role = HEADLINE
            decide(test, alpha=alpha)
            if test.p_value is None and test.verdict == "untestable: too few pairs":
                test.verdict = NO_TEST_VERDICT
                test.reasons = [
                    f"the unit of analysis is the training run and this comparison has "
                    f"{test.n} of them, so the smallest two-sided p it could produce is "
                    f"{minimum_attainable_p(test.n):.3f}; no significance test is claimed and "
                    "the mean difference with its interval is the result"
                ]
            tests.append(test)
    return tests


def as_descriptive(test: PairedTest) -> PairedTest:
    """Relabel an image-level comparison as a descriptive statistic.

    The numbers stay: the mean paired difference and its interval are what a reader wants, and
    they describe the test split. The verdict stops being a decision, and the Holm adjustment is
    dropped rather than carried, because a corrected p reads as a test result and nothing here is
    one. The row says in words that images are not independent replicates, so the label does not
    depend on a reader knowing the design.

    Args:
        test: A test over images, from :func:`compare_grid`.

    Returns:
        The same test, relabelled: ``role`` :data:`DESCRIPTIVE`, the descriptive verdict, no
        adjusted p-value and no correction size.
    """
    test.role = DESCRIPTIVE
    test.verdict = DESCRIPTIVE_VERDICT
    test.p_adjusted = None
    test.holm_tests = None
    test.reasons = [
        "the arm is the family's mean over its seeds at each image, so its spread is smaller "
        "than any single run's and the images are not independent replicates; the signed-rank p "
        "describes this split rather than the family, and the mean difference and its interval "
        "are descriptive statistics that no claim rests on"
    ]
    return test
