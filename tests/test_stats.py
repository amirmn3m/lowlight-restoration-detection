"""The statistics must refuse more often than they report.

Each test here is one of the cases the analysis has to get right: a difference that is
real, a difference that vanishes once the correction is applied, no difference at all,
and a sample too small to support any test. The numbers are hand-computable, so a change
in the module that quietly changes a verdict shows up as a failure rather than as a
slightly different table.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.metrics import ImageRecord
from src.stats import (
    DESCRIPTIVE,
    DESCRIPTIVE_VERDICT,
    HEADLINE,
    MIN_PAIRS,
    NO_TEST_VERDICT,
    Interval,
    PairedTest,
    as_descriptive,
    bootstrap_interval,
    cohens_dz,
    compare_grid,
    decide,
    holm_bonferroni,
    minimum_attainable_p,
    paired_test,
    per_image_ap,
    rank_biserial,
    seed_level_compare,
    seed_variance_rule,
    spearman,
    transfer_coefficient,
    wilcoxon_signed_rank,
)


def test_the_exact_signed_rank_p_matches_the_enumeration():
    """Six differences all on one side: the exact two-sided p is 2/2**6."""
    outcome = wilcoxon_signed_rank([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert outcome["method"] == "exact"
    assert outcome["statistic"] == 0.0
    assert outcome["p_value"] == pytest.approx(2 / 2 ** 6)


def test_the_smallest_attainable_p_is_the_reason_three_seeds_cannot_decide():
    assert minimum_attainable_p(3) == pytest.approx(0.25)
    assert minimum_attainable_p(6) == pytest.approx(0.03125)
    assert minimum_attainable_p(0) == 1.0


def test_the_floor_holds_for_a_split_the_size_of_a_real_one():
    """2 / 2**n overflows above 1,023 pairs, which is every comparison on a real split.

    The floor is applied in the normal-approximation branch as well as stated in the
    docstring, so ``wilcoxon_signed_rank`` on the image-level rows of a full test split -
    2,557 frames - raised OverflowError and Stage 4 wrote no report at all. The value it
    is trying to produce underflows to zero long before that, so the floor is computed as
    ``ldexp(2, -n)``: the small-n values the docstring quotes are unchanged.
    """
    import numpy as np

    assert minimum_attainable_p(2557) == 0.0
    assert minimum_attainable_p(1024) > 0.0
    assert minimum_attainable_p(1100) == 0.0, "the floor underflows to zero, as the exact p does"

    differences = np.random.default_rng(0).normal(0.2, 1.0, size=2557)
    outcome = wilcoxon_signed_rank(differences)

    assert outcome["n"] == 2557
    assert outcome["method"].startswith("normal approximation")
    assert 0.0 <= outcome["p_value"] <= 1.0


def test_zero_differences_are_dropped_and_reported():
    outcome = wilcoxon_signed_rank([0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert outcome["dropped_zeros"] == 2
    assert outcome["n"] == 6


def test_holm_matches_the_hand_computation():
    assert holm_bonferroni([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_bonferroni([]) == []
    assert holm_bonferroni([0.5]) == pytest.approx([0.5])


def test_an_interval_on_identical_samples_includes_zero():
    values = np.zeros(20)
    interval = bootstrap_interval(values, iterations=200, seed=1)
    assert interval.low == interval.high == 0.0
    assert not interval.excludes_zero()


def test_a_real_difference_is_supported():
    """Every image improves, the interval is far from zero, and the seed rule passes."""
    rng = np.random.default_rng(3)
    treatment = 0.60 + rng.normal(0, 0.01, size=200)
    reference = 0.55 + rng.normal(0, 0.01, size=200)
    test = paired_test(treatment, reference, label="ae vs none", unit="image", seed_means=[0.05, 0.048, 0.052])
    decided = decide(test, p_adjusted=test.p_value)
    assert decided.verdict == "difference supported"
    assert decided.mean_difference == pytest.approx(0.05, abs=0.005)
    assert decided.interval.excludes_zero()
    assert decided.p_value < 1e-6


def test_an_identical_row_is_refused_rather_than_called_not_supported():
    """The same numbers on both sides: zero variance is no result, not a weak one.

    A signed-rank on 100 identical differences has nothing to rank, and the p-value it
    would return describes the sample size rather than the difference. Saying "not
    supported" would present that as a finding about the restorer.
    """
    values = np.linspace(0.1, 0.9, 100)
    test = paired_test(values, values, label="ae vs none", unit="image")
    decided = decide(test, p_adjusted=test.p_value)
    assert decided.verdict == "not evaluable: no variance in the differences"
    assert decided.p_value is None
    assert "nothing to rank" in decided.reasons[0]
    assert decided.dropped_zeros == 100


def test_a_constant_shift_is_refused_too() -> None:
    """Every image moved by the same amount is the same refusal as no movement at all."""
    reference = np.linspace(0.1, 0.9, 100)
    treatment = reference + 0.05
    test = paired_test(treatment, reference, label="ae vs none", unit="image")
    decided = decide(test, p_adjusted=0.0)
    assert decided.verdict == "not evaluable: no variance in the differences"
    assert decided.p_value is None, "no p-value may be quoted from a zero-variance row"


def test_a_difference_that_disappears_after_correction_is_not_supported():
    """A significant raw comparison stops being one after Holm.

    The test is built directly rather than drawn, so it checks the decision rule and not
    the luck of a sample: a p-value of 0.03 becomes 0.27 once the smallest of nine tests
    is corrected, and the verdict has to change with it.
    """
    test = PairedTest(
        label="ae vs none",
        unit="image",
        n=200,
        mean_difference=0.004,
        median_difference=0.004,
        interval=Interval(0.001, 0.007),
        p_value=0.03,
        method="exact",
        rank_biserial=0.18,
        dz=0.14,
        seed_rule={"passed": True, "between_seed_variance": 0.0005, "between_seed_sd": 0.022, "n_seeds": 3},
    )
    decided = decide(test, p_adjusted=0.27)
    assert decided.verdict == "not supported: does not survive Holm"
    assert "Holm-adjusted p-value 0.27" in decided.reasons[0]


def test_the_grid_applies_holm_across_every_family_and_baseline():
    """Nine comparisons, and every adjusted value is at least its raw one."""
    rng = np.random.default_rng(5)
    per_image = {name: rng.normal(0.5, 0.1, size=80) for name in ("none", "gamma(0.6)")}
    families = {}
    for family in ("ae", "vae", "gan"):
        labels = []
        for seed in range(3):
            label = f"{family}(seed={seed})"
            per_image[label] = per_image["none"] + 0.02 + rng.normal(0, 0.1, size=80)
            labels.append(label)
        families[family] = labels
    tests = compare_grid(per_image, families=families, baselines=["none", "gamma(0.6)"], unit="image", seed=0)
    assert len(tests) == 6
    for test in tests:
        if test.p_value is not None:
            assert test.p_adjusted is not None
            assert test.p_adjusted >= test.p_value
    assert {test.verdict for test in tests} <= {
        "difference supported",
        "not supported: interval includes zero",
        "not supported: does not survive Holm",
        "not supported: smaller than between-seed variance",
    }


def test_too_few_pairs_is_untestable_and_says_why():
    test = paired_test([0.6, 0.61, 0.62], [0.5, 0.5, 0.5], label="ae vs none", unit="seed")
    decided = decide(test)
    assert decided.verdict == "untestable: too few pairs"
    assert decided.p_value is None
    assert "0.250" in decided.reasons[0]
    assert test.n == 3


def test_the_seed_variance_rule_can_stop_a_difference():
    """A difference inside the between-seed noise is not supported even when it is significant."""
    rng = np.random.default_rng(11)
    treatment = 0.6 + rng.normal(0, 0.002, size=400)
    reference = 0.59 + rng.normal(0, 0.002, size=400)
    test = paired_test(
        treatment,
        reference,
        label="gan vs none",
        unit="image",
        seed_means=[0.30, -0.25, 0.10],
    )
    decided = decide(test, p_adjusted=test.p_value)
    assert decided.verdict == "not supported: smaller than between-seed variance"
    assert decided.seed_rule["passed"] is False


def test_the_seed_rule_needs_two_seeds():
    rule = seed_variance_rule(0.01, [0.01])
    assert rule["passed"] is None
    assert "fewer than two seeds" in rule["note"]


def test_effect_sizes_have_the_expected_sign_and_range():
    differences = [0.02, 0.03, 0.01, 0.04, 0.02, 0.03]
    assert rank_biserial(differences) == pytest.approx(1.0)
    assert rank_biserial([-value for value in differences]) == pytest.approx(-1.0)
    assert cohens_dz(differences) > 2.0


def test_transfer_coefficient_recovers_a_known_slope():
    quality = [-0.05, -0.02, 0.01, 0.03, 0.06]
    metric = [2.0 * value + 0.001 for value in quality]
    outcome = transfer_coefficient(metric, quality, iterations=200, seed=1)
    assert outcome["slope"] == pytest.approx(2.0, rel=1e-6)
    assert outcome["n"] == 5
    assert outcome["interval"] is not None


def test_transfer_coefficient_refuses_too_few_points_and_a_flat_predictor():
    too_few = transfer_coefficient([0.01, 0.02], [0.1, 0.2])
    assert too_few["slope"] is None
    assert "below the" in too_few["note"]
    flat = transfer_coefficient([0.01, 0.02, 0.03], [0.1, 0.1, 0.1])
    assert flat["slope"] is None
    assert "undefined" in flat["note"]


def test_spearman_is_one_for_a_monotone_relationship():
    outcome = spearman([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [2, 1, 4, 3, 6, 5, 8, 7, 10, 9])
    assert outcome["rho"] > 0.9
    assert outcome["p_value"] < 0.001
    assert spearman([1, 2], [1, 2])["rho"] is None


def record(boxes, classes, scores, gt_boxes, gt_classes) -> ImageRecord:
    """One image record with predictions and ground truth, for the AP checks."""
    return ImageRecord(
        image_id="image",
        gt_boxes=np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4),
        gt_classes=np.asarray(gt_classes, dtype=np.int64).reshape(-1),
        pred_boxes=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
        pred_classes=np.asarray(classes, dtype=np.int64).reshape(-1),
        pred_scores=np.asarray(scores, dtype=np.float64).reshape(-1),
        brightness=0.2,
        image_area=640.0 * 480.0,
    )


def test_per_image_ap_is_one_for_a_perfect_detection_and_zero_for_a_miss():
    perfect = record([[10, 10, 60, 60]], [3], [0.9], [[10, 10, 60, 60]], [3])
    missed = record([[10, 10, 60, 60]], [3], [0.9], [[200, 200, 260, 260]], [3])
    values = per_image_ap([perfect, missed], classes=[3], thresholds=(0.5,))
    assert values[0] == pytest.approx(1.0)
    assert values[1] == pytest.approx(0.0)


def test_per_image_ap_leaves_images_without_ground_truth_as_nan():
    empty = record([[10, 10, 60, 60]], [3], [0.9], np.zeros((0, 4)), np.zeros(0))
    values = per_image_ap([empty], classes=[3], thresholds=(0.5,))
    assert np.isnan(values[0])


def test_compare_grid_refuses_to_pair_different_images():
    per_image = {"none": [0.1, 0.2, 0.3], "ae(seed=0)": [0.2, 0.3]}
    with pytest.raises(ValueError, match="differ in length"):
        compare_grid(per_image, families={"ae": ["ae(seed=0)"]}, baselines=["none"])
    with pytest.raises(ValueError, match="missing its seed rows"):
        compare_grid(
            {"none": [0.1, 0.2, 0.3], "ae(seed=0)": [0.2, 0.3, 0.4]},
            families={"ae": ["ae(seed=1)"]},
            baselines=["none"],
        )


def test_the_seed_level_headline_never_reports_a_significant_difference():
    """The headline's unit is the training run, and three runs claim no test at all.

    A signed-rank test on three pairs cannot produce a two-sided p below 0.25, so the row
    reports the difference and its interval and says in words that no test is claimed.
    "Not significant" would read as a weak result; there is no result of that kind here.
    """
    means = {"none": [0.65], "ae(seed=0)": [0.66], "ae(seed=1)": [0.665], "ae(seed=2)": [0.67]}
    tests = seed_level_compare(means, families={"ae": ["ae(seed=0)", "ae(seed=1)", "ae(seed=2)"]}, baselines=["none"])
    assert len(tests) == 1
    assert tests[0].verdict == NO_TEST_VERDICT
    assert "difference supported" not in tests[0].verdict
    assert tests[0].role == HEADLINE
    assert tests[0].unit == "seed"
    assert tests[0].n == 3
    # The interval and the point estimate are still there: they are the result.
    assert tests[0].mean_difference == pytest.approx(0.015, abs=1e-9)
    assert tests[0].interval.low <= tests[0].mean_difference <= tests[0].interval.high
    assert "no significance test is claimed" in tests[0].reasons[0]


def test_an_image_level_comparison_can_be_relabelled_as_descriptive():
    """The numbers survive the relabelling; the decision and the correction do not.

    An image-level p-value is printed as a description of the split, so it must not carry a
    Holm adjustment: a corrected p reads as a test result, and this row is not one.
    """
    rng = np.random.default_rng(5)
    baseline = rng.normal(0.4, 0.1, 40)
    per_image = {
        "none": baseline,
        "ae(seed=0)": baseline + 0.05 + rng.normal(0, 0.01, 40),
    }
    test = compare_grid(
        per_image, families={"ae": ["ae(seed=0)"]}, baselines=["none"], unit="image", seed=0
    )[0]
    descriptive = as_descriptive(test)
    assert descriptive is test
    assert descriptive.role == DESCRIPTIVE
    assert descriptive.verdict == DESCRIPTIVE_VERDICT
    assert "not independent replicates" in descriptive.verdict
    assert descriptive.p_value is not None, "the descriptive p-value has to stay in the output"
    assert descriptive.p_adjusted is None, "a descriptive p must not carry a Holm adjustment"
    assert descriptive.holm_tests is None
    assert descriptive.mean_difference == pytest.approx(test.mean_difference)
    assert "not independent replicates" in descriptive.sentence()
    assert descriptive.to_dict()["role"] == DESCRIPTIVE


def test_min_pairs_is_the_boundary_the_module_documents():
    assert MIN_PAIRS == 6
    just_below = paired_test(list(range(MIN_PAIRS - 1)), [0] * (MIN_PAIRS - 1), label="x", unit="image")
    assert just_below.p_value is None
    at_boundary = paired_test(list(range(MIN_PAIRS)), [0] * MIN_PAIRS, label="x", unit="image")
    assert at_boundary.p_value is not None


def test_the_baseline_check_gates_map_and_per_class_ap_but_not_precision():
    """The shipped check has two levels, and precision is reported rather than gated."""
    import pandas as pd

    from src.stage3 import BASELINE_TOLERANCE, compare_baseline_rows

    columns = ["model", "role", "preprocessing", "level", "class", "instances", "precision", "recall", "ap50", "ap50_low", "ap50_high", "ap50_95", "ap50_95_low", "ap50_95_high", "images"]
    def frame(ap50, class_ap50, precision):
        return pd.DataFrame(
            [
                {"model": "yolo26s", "role": "primary", "preprocessing": "none", "level": "overall", "class": "ALL", "instances": 7117, "precision": precision, "recall": 0.6, "ap50": ap50, "ap50_low": ap50 - 0.01, "ap50_high": ap50 + 0.01, "ap50_95": 0.35, "ap50_95_low": 0.34, "ap50_95_high": 0.36, "images": 2563},
                {"model": "yolo26s", "role": "primary", "preprocessing": "none", "level": "class", "class": "car", "instances": 600, "precision": 0.7, "recall": 0.6, "ap50": class_ap50, "ap50_low": class_ap50 - 0.02, "ap50_high": class_ap50 + 0.02, "ap50_95": 0.4, "ap50_95_low": 0.38, "ap50_95_high": 0.42, "images": 2563},
            ]
        )[columns]

    stored = frame(0.65089, 0.75, 0.75)
    # A stack-level difference: mAP off by 0.0006, a class AP by 0.004, precision by 0.07.
    close = frame(0.65026, 0.7541, 0.8275)
    verdict = compare_baseline_rows(close, stored)
    assert verdict["within_tolerance"] is True
    assert verdict["matched"] is False
    assert verdict["largest"]["precision"] == pytest.approx(0.0775)

    # A real difference: mAP off by more than the limit.
    far = frame(0.66, 0.75, 0.75)
    failed = compare_baseline_rows(far, stored)
    assert failed["within_tolerance"] is False
    assert failed["failures"][0]["column"] == "ap50"
    assert failed["failures"][0]["limit"] == BASELINE_TOLERANCE["ap50"]

    # Exact mode keeps the proof's 1e-9 rule.
    assert compare_baseline_rows(close, stored, exact=True)["within_tolerance"] is False


def test_a_single_seed_family_is_not_evaluable_not_supported() -> None:
    """The audit's case: one seed per family, and the third condition was dropped.

    ``compare_grid`` passed no seed means when a family had one seed, so ``decide``
    skipped the between-seed condition and returned "difference supported" beside a
    preamble claiming all three conditions had been applied.
    """
    rng = np.random.default_rng(3)
    per_image = {name: rng.normal(0.5, 0.1, size=200) for name in ("none",)}
    per_image["ae(seed=0)"] = per_image["none"] + 0.05 + rng.normal(0, 0.02, size=200)
    tests = compare_grid(
        per_image, families={"ae": ["ae(seed=0)"]}, baselines=["none"], unit="image", seed=0
    )
    assert len(tests) == 1
    test = tests[0]
    assert test.seed_rule is not None, "the third condition was dropped instead of reported"
    assert test.seed_rule["passed"] is None
    assert test.verdict == "not evaluable: between-seed variance needs two seeds"
    assert "difference supported" not in test.verdict


def test_a_decided_test_with_no_seed_means_is_never_supported() -> None:
    test = paired_test(
        [0.6 + i * 1e-4 for i in range(60)],
        [0.5] * 60,
        label="ae vs none",
        unit="image",
        seed_means=None,
    )
    decided = decide(test, p_adjusted=test.p_value)
    assert decided.verdict == "not evaluable: between-seed variance needs two seeds"


def test_a_baseline_row_of_nans_is_not_a_reproduction() -> None:
    """The audit's case: an all-NaN stored row compared zero values and matched True."""
    from src.stage3 import compare_baseline_rows

    stored = pd.DataFrame(
        [
            {"level": "overall", "class": "all", "instances": 100, "ap50": float("nan"),
             "ap50_95": float("nan"), "precision": float("nan"), "recall": float("nan")}
        ]
    )
    recomputed = stored.copy()
    recomputed["ap50"] = 0.65
    verdict = compare_baseline_rows(recomputed, stored)
    assert verdict["compared"] == 1  # only "instances" holds a number on both sides
    assert verdict["enough"] is False
    assert verdict["matched"] is False and verdict["within_tolerance"] is False


def test_a_full_row_of_numbers_still_compares() -> None:
    from src.stage3 import COMPARED_COLUMNS, compare_baseline_rows

    rows = []
    for index in range(3):
        row = {"level": "overall" if index == 0 else "class", "class": "all"}
        row.update({column: 0.5 + index * 0.01 for column in COMPARED_COLUMNS})
        rows.append(row)
    frame = pd.DataFrame(rows)
    verdict = compare_baseline_rows(frame.copy(), frame.copy())
    assert verdict["compared"] >= 12
    assert verdict["enough"] is True and verdict["matched"] is True


def test_the_effective_n_is_the_pairs_the_test_used_not_the_split() -> None:
    """A p-value quoted without the n it was computed on hides its own sample.

    The signed-rank drops zero differences, and a restorer that leaves a frame unchanged
    produces exactly those, so on a restored row the n beside a p can be smaller than the
    split. Both numbers are reported, and the drop is counted.
    """
    reference = [0.5] * 10
    treatment = [0.5, 0.5, 0.5, 0.6, 0.62, 0.64, 0.66, 0.68, 0.7, 0.72]
    test = paired_test(treatment, reference, label="ae vs none", unit="image")
    assert test.n == 10
    assert test.dropped_zeros == 3
    assert test.effective_n == 7
    assert "7 non-zero pairs" in test.sentence()
    assert "(3 zero, dropped)" in test.sentence()


def test_a_row_where_nothing_changed_has_no_effective_n_to_report() -> None:
    values = [0.4] * 6
    test = paired_test(values, values, label="ae vs none", unit="image")
    assert test.dropped_zeros == 6
    assert test.effective_n == 0
    assert test.p_value is None
    assert test.verdict == "not evaluable: no variance in the differences"


def test_every_adjusted_p_carries_the_size_of_the_correction() -> None:
    """Holm has to be checkable against the table: the count travels with the p."""
    rng = np.random.default_rng(0)
    baseline = rng.normal(0.4, 0.1, 40)
    per_image = {
        "none": baseline,
        "gamma(0.6)": baseline + rng.normal(0.01, 0.02, 40),
        "ae(seed=0)": baseline + 0.05 + rng.normal(0, 0.01, 40),
        "vae(seed=0)": baseline + 0.06 + rng.normal(0, 0.01, 40),
    }
    families = {"ae": ["ae(seed=0)"], "vae": ["vae(seed=0)"]}
    tests = compare_grid(
        per_image, families=families, baselines=["none", "gamma(0.6)"], unit="image", seed=0
    )
    assert len(tests) == 4
    assert {test.holm_tests for test in tests} == {4}
    assert all(test.p_adjusted is not None for test in tests)


def test_the_report_prints_the_holm_coverage_and_names_the_estimand(tmp_path) -> None:
    """A correction a reader cannot check against the table is a correction to trust blindly."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_report", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    rng = np.random.default_rng(1)
    baseline = rng.normal(0.4, 0.1, 40)
    per_image = {
        "none": baseline,
        "gamma(0.6)": baseline + rng.normal(0.01, 0.02, 40),
        "ae(seed=0)": baseline + 0.05 + rng.normal(0, 0.01, 40),
        "vae(seed=0)": baseline + 0.06 + rng.normal(0, 0.01, 40),
    }
    tests = compare_grid(
        per_image,
        families={"ae": ["ae(seed=0)"], "vae": ["vae(seed=0)"]},
        baselines=["none", "gamma(0.6)"],
        unit="image",
        seed=0,
    )
    table = module.comparison_table(tests, "mAP@0.5", "yolo26s")
    report = module.markdown_report(tmp_path, {"mAP@0.5": table}, [], [], [], 1000, 0.95)
    assert "contributes **4** tests to a single Holm correction over **4** reported tests" in report
    assert "mean per-image difference" in report
    assert "effective n" in report


def test_every_recorded_geometry_number_is_printed(tmp_path: Path) -> None:
    """A geometry number in stats.json that the report never prints is one a reader cannot check.

    largest_source_area_px was recorded on every row and in the payload, and the paragraph only
    printed it when something had been downscaled - so on a run where nothing was, the one
    geometry number a reader might want to confirm (how big the biggest source frame was) was in
    the JSON and nowhere in the report.
    """
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_geometry", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    geometry = {
        "working_size": 640,
        "frames_downscaled": 0,
        "frames_kept_at_size": 2,
        "largest_source_area_px": 6144,
        "network_input_imgsz": 640,
        "frames": 2,
        "subset": False,
    }
    report = module.markdown_report(tmp_path, {}, [], [], [], 1000, 0.95, geometry=geometry)
    assert "6,144 px" in report, "the largest source frame's area is not printed"
    assert "640 px" in report
    assert "network_input_imgsz" not in report  # the key is named, the value is printed


def test_the_seed_rule_compares_against_the_standard_deviation_not_the_variance() -> None:
    """A difference and a variance are not in the same units.

    seed_means [0, 0.1, 0.2] have a variance of 0.01 and an SD of 0.1. A difference of
    0.05 is larger than the variance and smaller than the SD, and it is the SD the rule
    has to use: 0.05 inside a 0.1 seed-to-seed spread is noise.
    """
    rule = seed_variance_rule(0.05, [0.0, 0.1, 0.2])
    assert rule["between_seed_variance"] == pytest.approx(0.01)
    assert rule["between_seed_sd"] == pytest.approx(0.1)
    assert rule["passed"] is False
    assert "standard deviation" in rule["note"]

    assert seed_variance_rule(0.2, [0.0, 0.1, 0.2])["passed"] is True


def test_a_row_with_a_non_finite_value_is_refused_instead_of_averaged_around() -> None:
    """An image with no ground truth has no AP; a mean over the rest is a number with a footnote."""
    reference = [0.4] * 10
    treatment = [0.5] * 8 + [float("nan")] * 2
    test = paired_test(treatment, reference, label="ae vs none", unit="image")
    assert test.verdict == "not evaluable: non-finite per-image values"
    assert test.p_value is None and test.effective_n is None
    assert test.dropped_non_finite == 2
    assert not np.isfinite(test.mean_difference)
    decided = decide(test, p_adjusted=0.001)
    assert decided.verdict == "not evaluable: non-finite per-image values"
    assert "not finite" in decided.reasons[0]


def test_a_refused_row_prints_no_number_in_the_table(tmp_path) -> None:
    """A cell that says "no estimate" must not contain an estimate-shaped string."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_refusal", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    reference = [0.4] * 10
    treatment = [0.5] * 8 + [float("nan")] * 2
    tests = [paired_test(treatment, reference, label="ae vs none", unit="image")]
    table = module.comparison_table(tests, "mAP@0.5", "yolo26s")
    report = module.markdown_report(tmp_path, {"mAP@0.5": table}, [], [], [], 1000, 0.95)
    row = next(line for line in report.splitlines() if line.startswith("| ae vs none"))
    assert "nan" not in row.lower()
    assert "not evaluable: non-finite per-image values" in row


def _records(shift: float = 0.0, n: int = 12, seed: int = 0, miss: int = 0):
    """Records with one ground-truth box per image.

    ``miss`` images carry no prediction at all, which is what lowers recall and therefore
    AP: shifting every confidence up or down leaves AP unchanged when every detection is
    correct, so a missed image is the only way to build a row that scores worse.
    """
    from src.metrics import ImageRecord

    rng = np.random.default_rng(seed)
    records = []
    for index in range(n):
        box = np.array([[10.0 + index, 10.0, 40.0 + index, 40.0]])
        confidence = 0.5 + shift + 0.05 * rng.random()
        missed = index < miss
        records.append(
            ImageRecord(
                image_id=f"{index:04d}.jpg",
                gt_boxes=box,
                gt_classes=np.array([2]),  # car in COCO ids used by the project
                pred_boxes=np.zeros((0, 4)) if missed else box,
                pred_classes=np.zeros(0, dtype=np.int64) if missed else np.array([2]),
                pred_scores=np.zeros(0) if missed else np.array([confidence]),
                brightness=30.0,
                image_area=640.0 * 480.0,
            )
        )
    return records


def test_the_dataset_level_interval_is_for_the_change_in_map_not_the_mean_image() -> None:
    """The headline claims a change in mAP; its interval has to be for that.

    Both quantities are reported and each says what it is. This test pins the dataset-level
    one: its point estimate is the difference of the two rows' mAPs, and its interval comes
    from resampling images and recomputing mAP on each resample, not from averaging
    per-image differences.
    """
    from src.constants import EXDARK_TO_COCO_ID
    from src.stats import dataset_level_difference

    classes = sorted(EXDARK_TO_COCO_ID.values())
    treatment = _records(0.0, miss=4)   # a row that misses four images
    reference = _records(0.0)
    result = dataset_level_difference(
        treatment, reference, classes=classes, iterations=200, seed=0
    )
    assert result["treatment"] < result["reference"]
    assert result["difference"] == pytest.approx(result["treatment"] - result["reference"])
    assert result["interval"].low <= result["difference"] <= result["interval"].high
    assert "change in the dataset's mAP" in result["estimand"]
    assert "not the mean per-image difference" in result["estimand"]
    assert result["resamples_shared_between_arms"] is True


def test_identical_rows_give_a_zero_difference_and_a_zero_interval() -> None:
    from src.constants import EXDARK_TO_COCO_ID
    from src.stats import dataset_level_difference

    classes = sorted(EXDARK_TO_COCO_ID.values())
    records = _records()
    result = dataset_level_difference(records, records, classes=classes, iterations=100, seed=0)
    assert result["difference"] == pytest.approx(0.0)
    assert result["interval"].low == pytest.approx(0.0)
    assert result["interval"].high == pytest.approx(0.0)


def test_the_dataset_level_bootstrap_is_reproducible_from_its_seed() -> None:
    from src.constants import EXDARK_TO_COCO_ID
    from src.stats import dataset_level_difference

    classes = sorted(EXDARK_TO_COCO_ID.values())
    first = dataset_level_difference(
        _records(0.0, miss=4), _records(0.0), classes=classes, iterations=100, seed=7
    )
    second = dataset_level_difference(
        _records(0.0, miss=4), _records(0.0), classes=classes, iterations=100, seed=7
    )
    assert first["interval"].low == second["interval"].low
    assert first["interval"].high == second["interval"].high


def test_the_dataset_level_interval_refuses_unpaired_rows() -> None:
    from src.constants import EXDARK_TO_COCO_ID
    from src.stats import dataset_level_difference

    classes = sorted(EXDARK_TO_COCO_ID.values())
    with pytest.raises(ValueError, match="cannot be resampled together"):
        dataset_level_difference(_records(n=12), _records(n=11), classes=classes)


def test_the_report_prints_the_dataset_level_drop_as_its_own_quantity(tmp_path) -> None:
    """Two intervals for two estimands, each labelled, never one standing in for the other."""
    import importlib.util
    from pathlib import Path

    from src.constants import EXDARK_TO_COCO_ID
    from src.stats import dataset_level_difference

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_dataset", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    classes = sorted(EXDARK_TO_COCO_ID.values())
    measured = dataset_level_difference(
        _records(0.0, miss=4), _records(0.0), classes=classes, iterations=100, seed=0
    )
    measured.update({"detector": "yolo26s", "comparison": "ae(seed=0) vs none"})
    report = module.markdown_report(
        tmp_path, {}, [], [], [], 1000, 0.95, dataset_level=[measured]
    )
    assert "## The headline drop, dataset level" in report
    assert "ae(seed=0) vs none" in report
    assert "not interchangeable" in report
    assert "change in the dataset's own mAP" in report


def test_the_report_says_so_when_there_is_no_dataset_level_interval(tmp_path) -> None:
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_dataset_absent", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    report = module.markdown_report(tmp_path, {}, [], [], [], 1000, 0.95)
    assert "Not computed" in report
    assert "not a substitute" in report


def test_the_dataset_level_interval_refuses_rows_in_a_different_order() -> None:
    """Position pairs the arms; different orders would compare different frames."""
    from src.constants import EXDARK_TO_COCO_ID
    from src.stats import dataset_level_difference

    classes = sorted(EXDARK_TO_COCO_ID.values())
    forward = _records(0.0)
    backward = list(reversed(_records(0.0)))
    with pytest.raises(ValueError, match="same images in the same order"):
        dataset_level_difference(forward, backward, classes=classes, iterations=20)


def test_the_image_level_coefficient_recovers_a_known_slope_and_its_sign_convention() -> None:
    """y = 2x is the whole claim of a transfer coefficient; the sign is the claim's direction.

    The x axis is the **improvement** in BRISQUE, ``raw - restored``, and BRISQUE is
    lower-is-better, so a frame the restorer made better sits at a positive x. A detection
    score that rises with quality therefore gives a **positive** slope. This is the assertion
    that keeps the sentence travelling with the coefficient true: on the old orientation
    (``restored - raw``) the same data gives -0.02 and a reader following the note would have
    said quality did not transfer, which is the opposite of what was measured.
    """
    from src.stats import image_level_transfer

    rng = np.random.default_rng(0)
    ids = [f"{index:04d}.jpg" for index in range(200)]
    improvement = rng.normal(0.0, 2.0, 200)  # positive = the restored frame is better
    quality = {
        image_id: {"raw": 30.0, "restored": 30.0 - float(value)}
        for image_id, value in zip(ids, improvement)
    }
    # A detection score that moves 2 per unit of BRISQUE improvement, plus noise.
    treatment = 0.5 + 2.0 * improvement / 100.0 + rng.normal(0, 0.001, 200)
    reference = np.full(200, 0.5)
    result = image_level_transfer(
        quality, ids, treatment, reference, iterations=200, seed=0, min_points=30
    )
    assert result["level"] == "image"
    assert result["paired_by"] == "image id"
    assert result["n_paired"] == 200
    assert result["quality_direction"] == "higher-is-better"
    assert result["slope"] == pytest.approx(2.0 / 100.0, rel=0.15)

    # The same frames read the other way round are the same measurement of the opposite sign,
    # which is why the orientation has to be part of the definition rather than a detail.
    worse = {
        image_id: {"raw": 30.0 - float(value), "restored": 30.0}
        for image_id, value in zip(ids, improvement)
    }
    flipped = image_level_transfer(
        worse, ids, treatment, reference, iterations=200, seed=0, min_points=30
    )
    assert flipped["slope"] == pytest.approx(-result["slope"], rel=0.05)


def test_the_coefficient_says_which_way_its_axis_points() -> None:
    """A slope is not readable without its orientation, so the note has to name it."""
    from src.stats import transfer_coefficient

    record = transfer_coefficient([0.1, 0.2, 0.3], [0.1, 0.2, 0.35], iterations=20)
    assert record["slope"] is not None
    assert "larger is better" in record["note"]
    assert "at or below zero" in record["note"]
    # The old wording described the LPIPS axis and read the BRISQUE sign backwards.
    assert "delta-LPIPS; a coefficient near zero or negative" not in record["note"]


def test_the_image_level_coefficient_refuses_a_quality_file_from_another_run() -> None:
    """The ids are the assertion: a file about other frames is not a weaker fit, it is wrong."""
    from src.stats import image_level_transfer

    quality = {"a.jpg": {"raw": 1.0, "restored": 2.0}, "elsewhere.jpg": {"raw": 1.0, "restored": 2.0}}
    with pytest.raises(ValueError, match="different run's frames"):
        image_level_transfer(quality, ["a.jpg", "b.jpg"], [0.1, 0.2], [0.0, 0.0])


def test_the_image_level_coefficient_refuses_to_fit_on_the_frames_it_has() -> None:
    """A slope over whichever images happened to have a score is a subset nobody chose."""
    from src.stats import image_level_transfer

    ids = [f"{index:04d}.jpg" for index in range(60)]
    quality = {image_id: {"raw": 30.0, "restored": 31.0} for image_id in ids[:50]}
    result = image_level_transfer(
        quality, ids, np.linspace(0.4, 0.6, 60), np.full(60, 0.5), iterations=50
    )
    assert result["slope"] is None
    assert result["missing_quality"] == 10
    assert "subset nobody chose" in result["note"]


def test_the_image_level_coefficient_refuses_repeated_ids() -> None:
    from src.stats import image_level_transfer

    quality = {"a.jpg": {"raw": 1.0, "restored": 2.0}}
    with pytest.raises(ValueError, match="repeat"):
        image_level_transfer(quality, ["a.jpg", "a.jpg"], [0.1, 0.2], [0.0, 0.0])


def test_the_report_prints_the_image_level_coefficient_and_its_refusal(tmp_path) -> None:
    """A section that vanishes when it has nothing to say is how a missing axis goes unnoticed."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_image_level", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    rng = np.random.default_rng(4)
    baseline = rng.normal(0.4, 0.1, 40)
    per_image = {
        "raw": baseline,
        "zero_dce": baseline + 0.05 + rng.normal(0, 0.01, 40),
    }
    tests = compare_grid(
        per_image,
        families={"zero_dce": ["zero_dce"]},
        baselines=["raw"],
        unit="image",
        seed=0,
    )
    table = module.comparison_table(tests, "mAP@0.5", "yolov8n")
    reported = {
        "detector": "yolov8n",
        "comparison": "zero_dce vs raw",
        "label": "zero_dce vs raw",
        "level": "image",
        "slope": 0.0004,
        # The producer's own shape: transfer_coefficient serialises its interval with to_dict(),
        # so the report reads a dict. A hand-built Interval here would pass whatever the report
        # did with it, which is how the AttributeError reached a real run.
        "interval": {"low": 0.0001, "high": 0.0007},
        "r": 0.31,
        "n": 2563,
        "n_paired": 2563,
        "missing_quality": 0,
        "quality_axis": "brisque",
        "paired_by": "image id",
        "note": "",
    }
    refused = {
        "detector": "yolov8n",
        "comparison": "retinexformer vs raw",
        "label": "retinexformer vs raw",
        "level": "image",
        "slope": None,
        "interval": None,
        "r": None,
        "n": 0,
        "n_paired": 0,
        "missing_quality": 69,
        "quality_axis": "brisque",
        "note": "69 of 2563 image(s) have no quality score",
    }
    report = module.markdown_report(
        tmp_path,
        {"mAP@0.5": table},
        [],
        [],
        [],
        1000,
        0.95,
        image_level=[reported, refused],
    )
    assert "## The quality axis, image level" in report
    assert "paired **by image id**" in report
    assert "+0.00040" in report
    # A refused slope is a dash in its cells and its reason in its own sentence, so a reader
    # can see which comparison has no number and why.
    assert "not reported | - | -" in report
    assert "- **retinexformer vs raw** (yolov8n): 69 of 2563 image(s) have no quality score" in report

    empty = module.markdown_report(tmp_path, {"mAP@0.5": table}, [], [], [], 1000, 0.95)
    assert "Not computed: no row carried a `quality.json`" in empty


def test_the_second_axis_reads_an_amount_of_change_not_a_pair_of_scores() -> None:
    """LPIPS gives one number per image; the pairing logic must take it as it is."""
    from src.stats import image_level_transfer

    ids = [f"{index:04d}" for index in range(100)]
    rng = np.random.default_rng(2)
    change = rng.uniform(0.0, 0.5, 100)
    quality = {image_id: {"change_lpips": float(value)} for image_id, value in zip(ids, change)}
    treatment = 0.3 + 0.4 * change
    reference = np.full(100, 0.3)
    result = image_level_transfer(
        quality,
        ids,
        treatment,
        reference,
        iterations=100,
        seed=0,
        x_of=lambda entry: entry["change_lpips"],
        axis="lpips-delta",
    )
    assert result["quality_axis"] == "lpips-delta"
    assert result["slope"] == pytest.approx(0.4, rel=0.05)


def test_the_report_does_not_read_the_two_axes_as_agreeing_about_transfer(tmp_path) -> None:
    """Two axes with different orientations cannot confirm each other, so no claim is made.

    The deleted check compared the signs of a signed quality improvement and an unsigned
    amount of change: a restorer that improved frames gave opposite signs ("not identified")
    and a restorer that destroyed frames gave the same sign ("consistent with transfer"), so
    its verdict tracked the direction of the effect rather than the presence of transfer.
    """
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_axes", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    def row(axis: str, slope: float) -> dict:
        return {
            "detector": "yolov8n",
            "comparison": "zero_dce vs raw",
            "label": "zero_dce vs raw",
            "level": "image",
            "slope": slope,
            "interval": {"low": 0.0005, "high": 0.0015},
            "r": 0.2,
            "n": 100,
            "n_paired": 100,
            "missing_quality": 0,
            "quality_axis": axis,
            "quality_direction": (
                "higher-is-better" if axis == "brisque" else "no-quality-direction"
            ),
            "paired_by": "image id",
            "note": "",
        }

    report = module.markdown_report(
        tmp_path,
        {},
        [],
        [],
        [],
        100,
        0.95,
        image_level=[row("brisque", 0.001), row("lpips-delta", -0.002)],
    )
    assert "## The quality axis, image level" in report
    assert "How to read the sign" in report
    assert "higher-is-better" in report
    assert "no-quality-direction" in report
    assert "their signs are **not** compared" in report
    # The two paragraphs the old check drove, and neither may come back.
    assert "consistent with the restorer's change carrying through" not in report
    assert "not identified by these data" not in report


def test_a_refused_slope_is_named_with_its_own_reason(tmp_path) -> None:
    """A missing number is explained in its own sentence, not left as a dash in a cell."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_refused", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    refused = {
        "detector": "yolov8n",
        "comparison": "retinexformer vs raw",
        "level": "image",
        "slope": None,
        "interval": None,
        "r": None,
        "n": 0,
        "n_paired": 0,
        "missing_quality": 69,
        "quality_axis": "brisque",
        "note": "69 of 2563 image(s) have no quality score",
    }
    report = module.markdown_report(
        tmp_path, {}, [], [], [], 100, 0.95, image_level=[refused]
    )
    assert "- **retinexformer vs raw** (yolov8n): 69 of 2563 image(s) have no quality score" in report


def test_a_one_seed_grid_reports_the_seed_level_quantity_as_not_evaluable(tmp_path) -> None:
    """Three families at one seed each is three points that differ by architecture.

    A slope through them is a cross-family slope, and the old code would print it as the
    transfer coefficient because three points is the documented minimum.
    """
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_one_seed", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    report = module.markdown_report(
        tmp_path,
        {},
        [],
        [],
        [],
        100,
        0.95,
        one_seed=True,
        seeds_per_family={"ae": 1, "vae": 1, "gan": 1},
    )
    assert "one checkpoint per family" in report
    assert "ae 1, gan 1, vae 1" in report
    assert "not evaluable" in report
    two_seeds = module.markdown_report(tmp_path, {}, [], [], [], 100, 0.95)
    assert "one checkpoint per family" not in two_seeds


def _run_stats_module(name: str):
    """Load scripts/run_stats.py without running it, the way the other report tests do."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_rows_read_from_results_csv_are_the_overall_ones(tmp_path) -> None:
    """results.csv holds one line per class and then the overall line, in that order.

    `frame.iloc[0]` was therefore the bicycle line, and reading a per-class AP as the row's
    mAP is a number about one class wearing the dataset's name. The filter belongs in the
    loader, once, not at each of the four places that select a row.
    """
    import pandas as pd

    module = _run_stats_module("_run_stats_overall")
    columns = [
        "model", "role", "preprocessing", "level", "class", "coco_class", "coco_id",
        "instances", "ap50", "ap50_95", "images", "working_size",
    ]
    rows = [
        {
            "model": "yolo26s", "role": "primary", "preprocessing": "ae(seed=0)",
            "level": "class", "class": f"c{index}", "coco_class": f"c{index}",
            "coco_id": index, "instances": 10, "ap50": 0.01 * index, "ap50_95": 0.005 * index,
            "images": 2563, "working_size": 640,
        }
        for index in range(12)
    ]
    rows.append(
        {
            "model": "yolo26s", "role": "primary", "preprocessing": "ae(seed=0)",
            "level": "overall", "class": "ALL", "coco_class": "all", "coco_id": -1,
            "instances": 7117, "ap50": 0.2586, "ap50_95": 0.1, "images": 2563,
            "working_size": 640,
        }
    )
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "results.csv", index=False)

    frame = module.load_rows(tmp_path)
    assert len(frame) == 1
    assert frame.iloc[0]["level"] == "overall"
    assert frame.iloc[0]["ap50"] == pytest.approx(0.2586)
    # The column the seed-level code used to ask for is not in this file at all, which is why
    # a rename alone would not have been the fix.
    assert "map50" not in frame.columns
    assert "seed" not in frame.columns


def test_a_three_seed_grid_produces_the_points_the_seed_level_coefficient_fits(tmp_path) -> None:
    """One point per family per seed, from the row records that carry map50 and the run path.

    The old loop read `restoration_run` and `map50` off results.csv, which has neither, so it
    skipped every row and the coefficient was never fitted at any number of seeds. This builds
    a three-seed grid with a known slope: delta-mAP must rise with the LPIPS improvement, and
    the slope through the nine points must come back positive.
    """
    import json

    from src.stats import transfer_coefficient

    module = _run_stats_module("_run_stats_three_seed")
    families = {"ae": ["ae(seed=0)", "ae(seed=1)", "ae(seed=2)"],
                "vae": ["vae(seed=0)", "vae(seed=1)", "vae(seed=2)"],
                "gan": ["gan(seed=0)", "gan(seed=1)", "gan(seed=2)"]}
    entries = [
        {"detector": "yolo26s", "preprocessing": label, "seed": seed, "kind": "restoration",
         "family": family}
        for family, labels in families.items()
        for seed, label in enumerate(labels)
    ]
    row_records: dict[tuple[str, str], dict] = {}
    improvement = {"ae": 0.02, "vae": 0.03, "gan": 0.01}
    for family, labels in families.items():
        for seed, label in enumerate(labels):
            run_dir = tmp_path / f"{family}_{seed}"
            run_dir.mkdir()
            gain = improvement[family]
            (run_dir / "results.json").write_text(
                json.dumps(
                    {
                        "metrics": {
                            "primary": {"psnr": 18.0, "lpips": 0.40 - gain},
                            "input_baseline": {"psnr": 12.0, "lpips": 0.40},
                        }
                    }
                ),
                encoding="utf-8",
            )
            row_records[("yolo26s", label)] = {
                "model": "yolo26s",
                "preprocessing": label,
                "family": family,
                "seed": seed,
                "checkpoint": "last",
                "restoration_run": str(run_dir),
                # delta-mAP tracks the quality improvement: +0.1 mAP per unit of LPIPS gain.
                "map50": 0.30 + 10.0 * gain,
            }

    # one_seed must be False on this grid: that is the whole point of the fix.
    assert module.seeds_behind("yolo26s", families, entries, row_records) == {
        "ae": 3, "vae": 3, "gan": 3
    }
    assert max(module.seeds_behind("yolo26s", families, entries, row_records).values()) >= 2

    delta_map, delta_quality, points, notes = module.seed_level_points(
        "yolo26s", families, row_records, 0.30, tmp_path
    )
    assert notes == []
    assert len(points) == 9
    assert all(point["delta_map50"] > 0 for point in points)
    assert all(point["delta_lpips_improvement"] > 0 for point in points)
    assert {point["family"] for point in points} == {"ae", "vae", "gan"}

    coefficient = transfer_coefficient(delta_map, delta_quality, iterations=200, seed=0, min_points=3)
    assert coefficient["slope"] is not None
    # Positive: a larger LPIPS improvement goes with a higher delta-mAP.
    assert coefficient["slope"] > 0

    # A one-seed grid is still refused, and for the seed reason rather than a missing column.
    single = {family: [labels[0]] for family, labels in families.items()}
    single_entries = [
        entry for entry in entries if str(entry["preprocessing"]).endswith("(seed=0)")
    ]
    assert module.seeds_behind("yolo26s", single, single_entries, row_records) == {
        "ae": 1, "vae": 1, "gan": 1
    }


def test_the_dataset_interval_is_the_percentiles_of_the_replicates() -> None:
    """Resampling the replicates reports the interval of their mean, sqrt(n) too narrow.

    Simulated replicates with a known sampling SD: the interval must be about
    2 * 1.96 * SD wide, not about that divided by the square root of the replicate count.
    """
    from src.stats import bootstrap_interval, percentile_interval

    rng = np.random.default_rng(0)
    sd = 0.08
    replicates = rng.normal(0.05, sd, 1000)
    interval = percentile_interval(replicates, confidence=0.95, iterations=1000, seed=0)
    width = interval.high - interval.low
    expected = 2 * 1.96 * sd
    assert width == pytest.approx(expected, rel=0.25), (width, expected)
    wrong = bootstrap_interval(replicates, iterations=1000, confidence=0.95, seed=0)
    assert (wrong.high - wrong.low) < width / 10
    assert interval.low < float(replicates.mean()) < interval.high


def test_an_alpha_row_is_not_a_seed_of_its_family() -> None:
    """Folding the dose response into the family mean would let an alpha spread look like seeds."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_alpha", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    entries = [
        {"kind": "restoration", "family": "ae", "preprocessing": "ae(seed=0)"},
        {"kind": "restoration", "family": "ae", "preprocessing": "ae(seed=0,alpha=0.5)"},
        {"kind": "restoration", "family": "ae", "preprocessing": "ae(seed=0,alpha=1)"},
        {"kind": "baseline", "family": None, "preprocessing": "none"},
    ]
    assert module.families_from(entries) == {"ae": ["ae(seed=0)", "ae(seed=0,alpha=1)"]}


def test_a_perfect_rank_correlation_does_not_report_a_p_value_no_sample_can_reach() -> None:
    """|rho| = 1 gave p = 0.0, which needs an infinite sample."""
    from src.stats import MIN_SPEARMAN_PAIRS, spearman

    three = spearman([1, 2, 3], [10, 20, 30])
    assert three["rho"] == pytest.approx(1.0)
    assert three["p_value"] is None
    assert "smallest two-sided p" in three["method"]

    many = list(range(MIN_SPEARMAN_PAIRS + 5))
    perfect = spearman(many, [value * 3 for value in many])
    assert perfect["rho"] == pytest.approx(1.0)
    # The floor, not zero: 2/n! is the smallest two-sided p n pairs can produce.
    import math

    assert perfect["p_value"] == pytest.approx(2.0 / math.factorial(len(many)))
    assert perfect["p_value"] > 0.0
    assert "floor" in perfect["method"]


def test_one_holm_correction_covers_every_table() -> None:
    """Per-table correction let the same delta pass in one table and fail in another."""
    import numpy as np

    from src.stats import compare_grid, correct_across_tables

    rng = np.random.default_rng(7)
    baseline = rng.normal(0.4, 0.1, 60)
    per_image = {
        "none": baseline,
        "gamma": baseline + rng.normal(0.0, 0.01, 60),
        "ae(seed=0)": baseline + 0.05 + rng.normal(0, 0.01, 60),
        "vae(seed=0)": baseline + 0.06 + rng.normal(0, 0.01, 60),
    }
    families = {"ae": ["ae(seed=0)"], "vae": ["vae(seed=0)"]}
    first = compare_grid(per_image, families=families, baselines=["none"], unit="image", seed=0)
    second = compare_grid(per_image, families=families, baselines=["gamma"], unit="image", seed=0)
    assert first[0].holm_tests == 2, "the grid corrects only its own tests"
    total = correct_across_tables({"a": first, "b": second})
    assert total == 4
    assert all(test.holm_tests == 4 for test in first + second)
    assert all(test.p_adjusted >= test.p_value for test in first + second)


def test_the_geometry_columns_reach_the_results_csv(tmp_path) -> None:
    """Stage 4 reads results.csv; a geometry only in row.json does not exist for it."""
    import pandas as pd

    from src.stage3 import GEOMETRY_COLUMNS, with_geometry

    frame = pd.DataFrame([{"model": "yolo26s", "level": "overall", "ap50": 0.6}])
    row = {
        "working_size": 640,
        "frames_downscaled": 69,
        "frames_kept_at_size": 2494,
        "largest_source_area_px": 13996800,
        "network_input_imgsz": 640,
    }
    stamped = with_geometry(frame, row)
    for column in GEOMETRY_COLUMNS:
        assert column in stamped.columns
        assert int(stamped[column].iloc[0]) == row[column]
    path = tmp_path / "results.csv"
    stamped.to_csv(path, index=False)
    back = pd.read_csv(path)
    assert int(back["working_size"].iloc[0]) == 640
    assert int(back["frames_downscaled"].iloc[0]) == 69


def test_the_dataset_level_interval_never_goes_through_the_mean_of_its_replicates(monkeypatch) -> None:
    """The call site, not the helper: this is the defect D32 describes, pinned where it lived.

    ``bootstrap_interval`` resamples its input and reports percentiles of the mean of the
    replicates, so a dataset-level interval computed through it is about sqrt(iterations) too
    narrow. The earlier test pinned ``percentile_interval``; this one makes
    ``bootstrap_interval`` raise, so a call site that reaches for it fails here instead of
    producing a confident-looking interval nobody questions.
    """
    import src.stats as stats_module
    from src.constants import EXDARK_TO_COCO_ID

    def explode(*args, **kwargs):  # noqa: ANN002, ANN003 - a tripwire
        raise AssertionError("the dataset-level interval went through bootstrap_interval")

    monkeypatch.setattr(stats_module, "bootstrap_interval", explode)
    classes = sorted(EXDARK_TO_COCO_ID.values())
    result = stats_module.dataset_level_difference(
        _records(0.0, miss=4), _records(0.0), classes=classes, iterations=100, seed=0
    )
    assert result["interval"].low <= result["interval"].high
    assert result["difference"] != 0.0, "the tripwire test measured no difference at all"


def test_each_table_names_its_own_share_of_the_correction_and_the_global_span(tmp_path) -> None:
    """Four tables each claimed the same 36 tests, because the count stamped on every test is
    the size of the whole correction. The sentence exists so a reader can check the correction
    against the table, so it has to say both numbers: this table's share, and the span.
    """
    import importlib.util
    from pathlib import Path

    from src.stats import correct_across_tables

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_holm_share", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    rng = np.random.default_rng(3)
    baseline = rng.normal(0.4, 0.1, 40)
    first = compare_grid(
        {"none": baseline, "ae(seed=0)": baseline + 0.05 + rng.normal(0, 0.01, 40)},
        families={"ae": ["ae(seed=0)"]},
        baselines=["none"],
        unit="image",
        seed=0,
    )
    second = compare_grid(
        {"none": baseline, "vae(seed=0)": baseline + 0.06 + rng.normal(0, 0.01, 40)},
        families={"vae": ["vae(seed=0)"]},
        baselines=["none"],
        unit="image",
        seed=0,
    )
    corrected = correct_across_tables({"first": first, "second": second})
    assert corrected == 2
    tables = {
        "mAP@0.5, ae": module.comparison_table(first, "mAP@0.5", "yolo26s"),
        "mAP@0.5, vae": module.comparison_table(second, "mAP@0.5", "yolo26s"),
    }
    report = module.markdown_report(tmp_path, tables, [], [], [], 1000, 0.95)
    assert report.count("contributes **1** test") == 2, report
    assert report.count("over **2** reported tests in all") == 2, report


def test_a_constant_input_gives_no_rank_correlation_and_no_p_value() -> None:
    """A constant variable cannot correlate, and the function used to report p = 0.0 for it.

    np.corrcoef on a constant returns nan; the perfect-agreement branch is False for nan; the t
    approximation is nan; and the incomplete beta clamps nan to 0.0 - so the strongest p-value
    there is came out of a comparison that measured nothing. transfer_coefficient refuses the
    same degenerate case one function over.
    """
    from src.stats import spearman

    flat = spearman([1.0, 2.0, 3.0, 4.0, 5.0], [7.0] * 5)
    assert flat["rho"] is None, flat
    assert flat["p_value"] is None, flat
    assert "constant" in flat["method"], flat
    assert flat["n"] == 5

    other = spearman([7.0] * 5, [1.0, 2.0, 3.0, 4.0, 5.0])
    assert other["rho"] is None and other["p_value"] is None


def test_a_non_finite_transfer_point_refuses_the_slope_instead_of_dropping_it() -> None:
    """Dropping the point reports a slope over whichever families happened to compute.

    Everywhere else a metric that could not be computed refuses the row; the finite mask here
    was the one place a non-finite value quietly left the sample and n simply came out smaller.
    """
    from src.stats import transfer_coefficient

    result = transfer_coefficient(
        [0.01, 0.02, float("nan")], [0.10, 0.20, 0.30], iterations=200, seed=0
    )
    assert result["slope"] is None, result
    assert result["refused_points"] == 1, result
    assert "not a finite number" in result["note"], result


def test_an_effect_size_is_reported_with_an_interval_that_narrows_with_n() -> None:
    """A point effect size beside a p-value reads as exact, and it is not.

    The table printed ``+0.62`` for a comparison over 440 images and would have printed
    the same characters for one over 15. Both effect sizes are now resampled over the
    paired differences the same way the interval on the mean is, so a row can quote the
    estimate and how well the sample pins it down.
    """
    rng = np.random.default_rng(11)
    small = list(rng.normal(0.05, 0.10, 20))
    large = list(rng.normal(0.05, 0.10, 400))

    few = paired_test(small, [0.0] * len(small), label="ae vs none", unit="image",
                      iterations=500, seed=0, seed_means=[0.05, 0.06])
    many = paired_test(large, [0.0] * len(large), label="ae vs none", unit="image",
                       iterations=500, seed=0, seed_means=[0.05, 0.06])

    for test in (few, many):
        assert test.rank_biserial_interval is not None
        assert test.dz_interval is not None
        for interval in (test.rank_biserial_interval, test.dz_interval):
            assert interval.low <= interval.high
            assert interval.confidence == 0.95
            assert "percentile bootstrap" in interval.method
        # An effect size for this design is bounded; an interval outside those bounds is
        # not an interval for the quantity the table names.
        assert -1.0 <= test.rank_biserial_interval.low
        assert test.rank_biserial_interval.high <= 1.0

    width = lambda test: test.rank_biserial_interval.high - test.rank_biserial_interval.low
    assert width(many) < width(few) / 2.0, (
        "twenty times the pairs has to pin the effect size down much more tightly; "
        f"widths were {width(few):.3f} and {width(many):.3f}"
    )


def test_a_refused_comparison_has_no_effect_interval_to_quote() -> None:
    """A row that reports no difference must not report an interval for one either."""
    flat = paired_test([0.02] * 12, [0.0] * 12, label="ae vs none", unit="image",
                       iterations=200, seed=0, seed_means=[0.02, 0.02])
    assert flat.verdict == "not evaluable: no variance in the differences"
    assert flat.rank_biserial_interval is None
    assert flat.dz_interval is None
    assert flat.to_dict()["rank_biserial_interval"] is None


def test_the_table_prints_the_effect_size_with_its_interval(tmp_path: Path) -> None:
    """The interval has to reach the report, not only the object it is computed on."""
    module = pytest.importorskip("scripts.run_stats")
    rng = np.random.default_rng(5)
    baseline = rng.uniform(0.2, 0.6, 40)
    per_image = {
        "none": list(baseline),
        "ae(seed=0)": list(baseline + 0.05 + rng.normal(0, 0.01, 40)),
        "ae(seed=1)": list(baseline + 0.04 + rng.normal(0, 0.01, 40)),
    }
    tests = compare_grid(
        per_image,
        families={"ae": ["ae(seed=0)", "ae(seed=1)"]},
        baselines=["none"],
        unit="image",
        iterations=300,
        seed=0,
    )
    table = module.comparison_table(tests, "mAP@0.5", "yolo26s")
    assert "rank_biserial_low" in table.columns
    row = table.iloc[0]
    assert not pd.isna(row["rank_biserial_low"])
    report = module.markdown_report(tmp_path, {"mAP@0.5": table}, [], [], [], 300, 0.95)
    assert "rank-biserial [95%]" in report
    cell = f"{row['rank_biserial']:+.2f} [{row['rank_biserial_low']:+.2f}, {row['rank_biserial_high']:+.2f}]"
    assert cell in report, f"the effect size reached the table without its interval: {cell}"



def _three_seed_per_image(
    shifts: tuple[float, float, float] = (0.03, 0.05, 0.07),
    noise: float = 0.005,
    n: int = 60,
    seed: int = 7,
):
    """Per-image scores for one baseline and a three-seed family, as Stage 3 caches them.

    The seeds differ by design: three runs of one family do not land on the same number, and a
    fixture where they did would hide the very spread the seed-level interval exists to show.
    """
    rng = np.random.default_rng(seed)
    baseline = rng.normal(0.40, 0.08, n)
    per_image = {"none": {"map50": baseline, "map50_95": baseline * 0.6}}
    for index, shift in enumerate(shifts):
        moved = baseline + shift + rng.normal(0, noise, n)
        per_image[f"ae(seed={index})"] = {"map50": moved, "map50_95": moved * 0.6}
    return per_image


def test_the_headline_row_is_the_seed_level_comparison(tmp_path) -> None:
    """The row the report's claim rests on has three pairs, not sixty.

    The same three training runs produced every image of the split, so the image-level n
    overstates the evidence by a factor of the split size. The headline counts the runs; the
    descriptive row counts the images, and the two report the same mean difference because the
    estimand is the same and only the unit changed.
    """
    module = _run_stats_module("_run_stats_headline")
    per_image = _three_seed_per_image()
    rows, complete = module.comparison_rows(
        per_image,
        metric="map50",
        families={"ae": ["ae(seed=0)", "ae(seed=1)", "ae(seed=2)"]},
        baselines=["none"],
        row_means={},
        iterations=100,
        confidence=0.95,
        seed=0,
        alpha=0.05,
        min_pairs=MIN_PAIRS,
    )
    assert complete, "the fixture carries every label's per-image scores"
    headline, descriptive = rows[0], rows[1]
    assert headline.role == HEADLINE
    assert headline.unit == "seed"
    assert headline.n == 3, "the headline counts training runs, not images"
    assert headline.verdict == NO_TEST_VERDICT
    assert descriptive.role == DESCRIPTIVE
    assert descriptive.unit == "image"
    assert descriptive.n == 60
    # One estimand, two units: the point estimate does not move when the unit does.
    assert headline.mean_difference == pytest.approx(descriptive.mean_difference)
    # And the interval over three runs is the honest one: it carries the spread between runs,
    # which the interval over sixty images cannot show because those images are one run's output.
    headline_width = headline.interval.high - headline.interval.low
    descriptive_width = descriptive.interval.high - descriptive.interval.low
    assert headline_width > descriptive_width

    table = module.comparison_table(rows, "mAP@0.5", "yolo26s")
    assert list(table["level"]) == [HEADLINE, DESCRIPTIVE], "the headline has to come first"
    report = module.markdown_report(tmp_path, {"mAP@0.5": table}, [], [], [], 100, 0.95)
    first_row = next(line for line in report.splitlines() if line.startswith("| ae vs none"))
    assert "| headline (seed: the training run) |" in first_row
    assert "no significance test claimed" in first_row


def test_the_image_level_row_is_labelled_descriptive(tmp_path) -> None:
    """A p-value over 60 images that belong to three runs is not a test of the family.

    The fixture is built so the image-level signed-rank would say "difference supported": a
    consistent shift with tiny image-to-image noise and almost no seed-to-seed spread. That is
    exactly the row a reader would quote as the significance result, so the relabelling has to
    remove the decision, the correction and any reading of the p as one.
    """
    module = _run_stats_module("_run_stats_descriptive")
    per_image = _three_seed_per_image(noise=0.002)
    families = {"ae": ["ae(seed=0)", "ae(seed=1)", "ae(seed=2)"]}
    raw = compare_grid(
        {label: values["map50"] for label, values in per_image.items()},
        families=families,
        baselines=["none"],
        unit="image",
        seed=0,
        iterations=100,
    )[0]
    assert raw.verdict == "difference supported", (
        "the fixture no longer reproduces the row this defect is about"
    )

    rows, _complete = module.comparison_rows(
        per_image,
        metric="map50",
        families=families,
        baselines=["none"],
        row_means={},
        iterations=100,
        confidence=0.95,
        seed=0,
        alpha=0.05,
        min_pairs=MIN_PAIRS,
    )
    descriptive = rows[1]
    assert descriptive.verdict == DESCRIPTIVE_VERDICT
    assert descriptive.p_adjusted is None, "a descriptive p must not be Holm-adjusted"
    assert descriptive.p_value is not None, "the p stays in the output, labelled"

    table = module.comparison_table(rows, "mAP@0.5", "yolo26s")
    report = module.markdown_report(tmp_path, {"mAP@0.5": table}, [], [], [], 100, 0.95)
    assert "difference supported" not in report, "no row may be read as a significance result"
    assert "| level (unit of analysis) |" in report, "the column header names the unit"
    assert "| p (descriptive only) |" in report, "the p column says what the p is"
    row = next(line for line in report.splitlines() if line.startswith("| ae vs none | descriptive"))
    assert "descriptive (image, not independent)" in row
    assert DESCRIPTIVE_VERDICT in row
    assert "images are **not independent replicates**" in report
    assert "No row in this table enters a Holm correction" in report


def test_an_effect_size_without_an_interval_says_so_in_the_table(tmp_path) -> None:
    """The column header promises a 95% interval; a bare point under it reads as exact.

    A rank-biserial whose bootstrap interval could not be estimated - fewer than MIN_PAIRS
    usable resamples - printed as "+0.62" under a header that says [95%], which is exactly
    the reading the interval exists to prevent.
    """
    import importlib.util
    from pathlib import Path

    from src.stats import DESCRIPTIVE, Interval, PairedTest

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_effect", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    test = PairedTest(
        label="ae vs none",
        unit="image",
        n=40,
        mean_difference=0.02,
        median_difference=0.02,
        interval=Interval(0.01, 0.03),
        rank_biserial=0.62,
        rank_biserial_interval=None,
        role=DESCRIPTIVE,
        verdict=DESCRIPTIVE,
    )
    table = module.comparison_table([test], "mAP@0.5", "yolo26s")
    report = module.markdown_report(tmp_path, {"mAP@0.5": table}, [], [], [], 1000, 0.95)
    assert "+0.62 (no interval)" in report
    assert "| +0.62 |" not in report


def test_the_table_carries_cohens_dz_with_its_interval(tmp_path) -> None:
    """The README says the Stage 4 row carries Cohen dz; the table printed only the other one.

    stats.csv carried cohens_dz and the markdown did not, so a reader of stats.md alone
    never saw the second effect size the report claims to carry.
    """
    import importlib.util
    from pathlib import Path

    from src.stats import DESCRIPTIVE, Interval, PairedTest

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py"
    spec = importlib.util.spec_from_file_location("_run_stats_dz", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    test = PairedTest(
        label="ae vs none",
        unit="image",
        n=40,
        mean_difference=0.02,
        median_difference=0.02,
        interval=Interval(0.01, 0.03),
        rank_biserial=0.62,
        rank_biserial_interval=Interval(0.41, 0.78),
        dz=0.55,
        dz_interval=Interval(0.33, 0.77),
        role=DESCRIPTIVE,
        verdict=DESCRIPTIVE,
    )
    table = module.comparison_table([test], "mAP@0.5", "yolo26s")
    report = module.markdown_report(tmp_path, {"mAP@0.5": table}, [], [], [], 1000, 0.95)
    assert "Cohen's dz [95%]" in report
    assert "+0.55 [+0.33, +0.77]" in report


def test_a_baseline_is_matched_by_its_rows_not_by_a_frozen_label() -> None:
    """A CLAHE arm whose clip limit changed is still a baseline.

    The labels a report names carry the variant's parameters, and the statistics module used to
    hold its own copy of the three default ones. After a clip-limit change nothing matched that
    copy, so the comparisons against that arm vanished and the report showed fewer rows with no
    error at all. The candidates now come from the run's own baseline rows or from the variants
    the configuration declares, both of which follow the config.
    """
    module = _run_stats_module("_run_stats_known_baselines")
    means = {
        "none": [0.10],
        "clahe(clip=3.0, tile=8)": [0.20],
        "ae(seed=0)": [0.30],
    }
    rows, _complete = module.comparison_rows(
        {},
        metric="map50",
        families={"ae": ["ae(seed=0)"]},
        baselines=[],
        row_means=means,
        iterations=50,
        confidence=0.95,
        seed=0,
        alpha=0.05,
        min_pairs=MIN_PAIRS,
        known_baselines=["none", "clahe(clip=3.0, tile=8)"],
    )
    assert [row.label for row in rows] == ["ae vs none", "ae vs clahe(clip=3.0, tile=8)"]
    assert all(row.role == HEADLINE for row in rows)


def test_the_seed_rule_docstring_describes_the_comparison_it_applies():
    """The docstring said the literal variance test was applied, and the code did not.

    Section 5.6's sentence is "larger than the variance between seeds", and the rule compares
    the difference with the between-seed standard deviation, which is what the returned note
    and PAPER_NOTES say. A docstring that describes the other comparison is the one a reader
    quotes into the paper, so it is held to the code here: the standard deviation is named as
    the quantity compared, the variance is named as the reported companion, and the sentence
    that claimed the variance was the test cannot come back.
    """
    text = " ".join((seed_variance_rule.__doc__ or "").split())
    assert "standard deviation" in text, "the docstring does not name the quantity compared"
    assert "the literal test is the one applied" not in text, (
        "the docstring still claims the literal variance comparison is the one applied"
    )
    assert "variance is reported" in text, (
        "the docstring does not say the variance is still reported beside it"
    )

    # And the code the docstring now describes: a difference inside the spread fails, one
    # beyond it passes, and both numbers come back so the reader can see the other comparison.
    inside = seed_variance_rule(0.004, [0.010, 0.060, 0.035])
    outside = seed_variance_rule(0.090, [0.010, 0.060, 0.035])
    assert inside["passed"] is False and outside["passed"] is True
    assert inside["between_seed_variance"] == pytest.approx(
        inside["between_seed_sd"] ** 2
    )
