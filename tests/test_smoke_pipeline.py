"""End-to-end smoke test: convert, data card, COCO space, baseline, outputs.

The last test loads a real detector and needs Ultralytics plus the published
weights (about 20 MB on first use). It is marked ``slow`` and skips with a clear
reason when the weights cannot be fetched, so the rest of the suite still runs
offline.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import Config
from src.data.exdark_to_yolo import build_coco_space_dataset, convert_exdark_to_yolo, write_visual_samples
from src.datacard import build_exdark_data_card
from src.logging_utils import get_logger

LOGGER = get_logger("tests.smoke")


def test_pipeline_end_to_end_without_a_detector(smoke_config: Config, tmp_path: Path) -> None:
    """Ten-plus images through conversion, the data card and the COCO remap."""
    report = convert_exdark_to_yolo(smoke_config, LOGGER)
    assert report["images_per_split"] == {"train": 2, "val": 2, "test": 12}
    assert report["boxes_per_split"] == {"train": 2, "val": 2, "test": 12}

    samples = write_visual_samples(smoke_config, LOGGER, tmp_path / "samples", count=3)
    assert len(samples) == 3

    card = build_exdark_data_card(
        smoke_config.paths.exdark_yolo,
        tmp_path / "card",
        class_names=smoke_config.data.classes,
        sample_size=0,
        brightness_bins=10,
        seed=0,
        logger=LOGGER,
    )
    assert card.csv_paths["per_class"].is_file()
    assert card.csv_paths["brightness_histogram"].is_file()
    assert card.figure_paths and all(path.is_file() for path in card.figure_paths)
    assert card.summary["measured_images"] == 16

    per_class = pd.read_csv(card.csv_paths["per_class"])
    assert per_class["boxes"].sum() == 16
    assert per_class["class_name"].nunique() == 12

    coco_report = build_coco_space_dataset(smoke_config, LOGGER)
    assert coco_report["total_instances"] == {"train": 2, "val": 2, "test": 12}
    assert coco_report["label_space"] == "COCO-80"

    coco_yaml = Path(coco_report["data_yaml"])
    assert coco_yaml.is_file()
    assert "dining table" in coco_yaml.read_text(encoding="utf-8")


@pytest.mark.slow
def test_baseline_smoke_run_over_twelve_images(smoke_config: Config, tmp_path: Path) -> None:
    """The whole Stage 1 pipeline including a real frozen detector.

    ``cross_check=False``: these images are 64x48 noise, so the detector matches
    nothing, both evaluators score zero and the comparison would be vacuous. The
    cross-check has its own test over real images below, which is the only place
    it can be checked honestly.
    """
    pytest.importorskip("ultralytics")
    from src.evaluate import evaluate_baseline

    convert_exdark_to_yolo(smoke_config, LOGGER)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    try:
        payload = evaluate_baseline(
            smoke_config,
            LOGGER,
            run_dir,
            models=["yolo26s"],
            device="cpu",
            cross_check=False,
        )
    except Exception as exc:  # noqa: BLE001 - offline machines skip instead of failing
        message = str(exc).lower()
        if "download" in message or "connection" in message or "offline" in message:
            pytest.skip(f"pretrained weights are not available offline: {exc}")
        raise

    assert payload["protocol"].startswith("A:")
    assert payload["dataset"]["instances"] == 12
    assert len(payload["dataset"]["instances_per_class"]) == 12

    model = payload["models"][0]
    assert len(model["per_class"]) == 12
    assert 0.0 <= model["map50"] <= 1.0
    assert 0.0 <= model["map50_95"] <= 1.0
    assert model["map50_95"] <= model["map50"] + 1e-9
    assert model["speed"]["inference"] > 0

    for name in ("results.csv", "results.json", "summary.md"):
        assert (run_dir / name).is_file(), name
    assert (run_dir / "figures" / "fig_ap50_per_class.png").is_file()

    frame = pd.read_csv(run_dir / "results.csv")
    assert set(frame["class"]) == set(smoke_config.data.classes) | {"ALL"}
    overall = frame[frame["class"] == "ALL"].iloc[0]
    # The CSV gives every row the same metric columns; the JSON keeps the
    # model-level names used in the thesis tables.
    assert overall["level"] == "overall"
    assert overall["ap50"] == pytest.approx(model["map50"], abs=1e-4)
    assert overall["ap50_95"] == pytest.approx(model["map50_95"], abs=1e-4)

    stored = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert stored["settings"]["conf"] == smoke_config.baseline.conf
    assert stored["environment"]["gpu"]["available"] in (True, False)

    # summary.md's per-class table, against the numbers this run measured. It is the report a
    # draft is pasted from, and nothing until now read it end to end.
    from src.evaluate import ClassResult, VariantResult, _interval_cell, _markdown_summary

    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "## Per class" in summary
    for row in model["per_class"]:
        assert f"| {row['class']} |" in summary
        assert _interval_cell(row["ap50"], row["ap50_low"], row["ap50_high"]) in summary

    def rebuilt(rows: list[dict], unannotated: str | None = None) -> VariantResult:
        """This run's own numbers as the objects the report is rendered from."""

        def kept(row: dict, key: str) -> float:
            return float("nan") if row["class"] == unannotated else row[key]

        return VariantResult(
            model=model["model"],
            role=model["role"],
            weights=model["weights"],
            preprocessing=model["preprocessing"],
            parameters=model["parameters"],
            gflops=model["gflops"],
            images=model["images"],
            instances=model["instances"],
            map50=model["map50"],
            map50_95=model["map50_95"],
            map50_low=model["map50_ci"][0],
            map50_high=model["map50_ci"][1],
            map50_95_low=model["map50_95_ci"][0],
            map50_95_high=model["map50_95_ci"][1],
            classes=[
                ClassResult(
                    exdark_class=row["class"],
                    coco_class=row["coco_class"],
                    coco_id=row["coco_id"],
                    instances=0 if row["class"] == unannotated else row["instances"],
                    ap50=kept(row, "ap50"),
                    ap50_95=kept(row, "ap50_95"),
                    ap50_low=kept(row, "ap50_low"),
                    ap50_high=kept(row, "ap50_high"),
                    ap50_95_low=kept(row, "ap50_95_low"),
                    ap50_95_high=kept(row, "ap50_95_high"),
                    precision=row["precision"],
                    precision_low=row["precision_low"],
                    precision_high=row["precision_high"],
                    recall=row["recall"],
                    recall_low=row["recall_low"],
                    recall_high=row["recall_high"],
                )
                for row in rows
            ],
            strata=model["strata"],
            speed=model["speed"],
        )

    # The smoke tree annotates all twelve classes, so the "no ground truth" cell is exercised
    # here on this run's own results with one class's ground truth taken away. Printed as
    # 0.000 it read as a class the detector scored zero on, which is a claim the data does
    # not support.
    unannotated = model["per_class"][0]["class"]
    text = _markdown_summary(
        [rebuilt(model["per_class"], unannotated)],
        smoke_config,
        {**payload["dataset"]["instances_per_class"], unannotated: 0},
        {"iterations": 10, "confidence": 0.95, "seed": 1, "unit": "image"},
    )
    row_text = next(line for line in text.splitlines() if line.startswith(f"| {unannotated} |"))
    # All four measured columns, not only the two AP columns. The evaluator returns 0.0 for
    # the precision and recall of a class with no ground truth, so those cells have to be
    # decided by the ground-truth count and not by the number.
    assert row_text.count("n/a (no ground truth)") == 4, row_text
    assert "nan" not in row_text and "0.000" not in row_text, row_text


def test_a_class_the_detector_returned_nothing_for_says_so(smoke_config: Config) -> None:
    """Ground truth but no detections: precision has nothing to divide, recall is a real zero.

    The two are not the same absence. A class nobody annotated has no AP, precision or recall
    and the cell says that; a class with four objects and no boxes returned has a precision of
    0/0 and a recall that is genuinely 0.000, which is a measurement and is printed as one.
    """
    from src.evaluate import ClassResult, VariantResult, _markdown_summary

    nan = float("nan")
    classes = [
        ClassResult(exdark_class="dog", coco_class="dog", coco_id=18, instances=4, ap50=0.2,
                    ap50_95=0.1, ap50_low=0.1, ap50_high=0.3, ap50_95_low=0.05,
                    ap50_95_high=0.2, precision=nan, precision_low=nan, precision_high=nan,
                    recall=0.0, recall_low=0.0, recall_high=0.0),
        ClassResult(exdark_class="bicycle", coco_class="bicycle", coco_id=2, instances=0,
                    ap50=nan, ap50_95=nan, ap50_low=nan, ap50_high=nan, ap50_95_low=nan,
                    ap50_95_high=nan, precision=nan, precision_low=nan, precision_high=nan,
                    recall=nan, recall_low=nan, recall_high=nan),
    ]
    variant = VariantResult(
        model="yolo26s", role="primary", weights="w.pt", preprocessing="none",
        parameters=1, gflops=1.0, images=2, instances=4, map50=0.2, map50_95=0.1,
        classes=classes, strata={}, speed={"inference": 1.0},
    )
    text = _markdown_summary(
        [variant],
        smoke_config,
        {"dog": 4, "bicycle": 0},
        {"iterations": 10, "confidence": 0.95, "seed": 1, "unit": "image"},
    )
    dog = next(line for line in text.splitlines() if line.startswith("| dog |"))
    unannotated_row = next(line for line in text.splitlines() if line.startswith("| bicycle |"))

    assert "n/a (no detections)" in dog and "0.000 [0.000, 0.000]" in dog, dog
    assert "nan" not in dog, dog
    assert unannotated_row.count("n/a (no ground truth)") == 4, unannotated_row

    # The case a real run produces: the evaluator computes precision and recall as 0.0 for a
    # class nobody annotated, and those numbers are not a measurement of the detector.
    zeroed = [
        ClassResult(**{**classes[1].__dict__, "precision": 0.0, "precision_low": 0.0,
                       "precision_high": 0.0, "recall": 0.0, "recall_low": 0.0,
                       "recall_high": 0.0})
    ]
    text = _markdown_summary(
        [VariantResult(model="yolo26s", role="primary", weights="w.pt", preprocessing="none",
                       parameters=1, gflops=1.0, images=2, instances=0, map50=nan,
                       map50_95=nan, classes=zeroed, strata={}, speed={"inference": 1.0})],
        smoke_config,
        {"bicycle": 0},
        {"iterations": 10, "confidence": 0.95, "seed": 1, "unit": "image"},
    )
    row = next(line for line in text.splitlines() if line.startswith("| bicycle |"))
    assert row.count("n/a (no ground truth)") == 4, row
    assert "0.000" not in row, row


def test_summary_tables_cover_every_model(smoke_config: Config) -> None:
    """The per-bin tables used to keep only the first model and drop the second."""
    from src.evaluate import ClassResult, VariantResult, _markdown_summary

    def variant(model: str, value: float) -> VariantResult:
        classes = [
            ClassResult(exdark_class=name, coco_class=name, coco_id=index + 1, instances=10,
                        ap50=value, ap50_95=value - 0.1)
            for index, name in enumerate(smoke_config.data.classes)
        ]
        strata = {
            kind: [
                {"bin": 0, "lower": 0.0, "upper": 0.1, "objects": 5, "classes_present": 2, "map50": value, "map50_95": value},
                {"bin": 1, "lower": 0.1, "upper": 1.0, "objects": 5, "classes_present": 2, "map50": value, "map50_95": value},
            ]
            for kind in ("brightness", "size")
        }
        return VariantResult(
            model=model, role="primary", weights="w.pt", preprocessing="none", parameters=1,
            gflops=1.0, images=10, instances=20, map50=value, map50_95=value - 0.1,
            classes=classes, strata=strata,
        )

    text = _markdown_summary(
        [variant("yolo26s", 0.8), variant("yolo11s", 0.6)],
        smoke_config,
        {name: 10 for name in smoke_config.data.classes},
        {"iterations": 10, "confidence": 0.95, "seed": 1, "unit": "image"},
    )
    assert "By image brightness - yolo26s" in text
    assert "By image brightness - yolo11s" in text
    assert "By relative object size - yolo11s" in text


@pytest.mark.slow
def test_cross_check_on_real_images_agrees_and_is_not_vacuous(
    real_exdark_config: Config, tmp_path: Path
) -> None:
    """The cross-check over real ExDark images: it must agree, and it must have something to compare.

    Two assertions carry the weight. ``map50 > 0`` says the fixture produced
    detections that match, so the comparison is not zero against zero. And the
    metric check, which re-scores this run's own detections with Ultralytics'
    matcher and AP code, has to agree to within 1e-4. On a real run this pair of
    numbers disagreed by 0.024 because the validator scores every class hypothesis
    of a box while the predictor scores only the best one; the settings block now
    records which convention was used, and the patch is asserted here so removing
    it fails the suite instead of a run.
    """
    pytest.importorskip("ultralytics")
    from src.evaluate import evaluate_baseline

    convert_exdark_to_yolo(real_exdark_config, LOGGER)
    run_dir = tmp_path / "real_run"
    run_dir.mkdir()

    try:
        payload = evaluate_baseline(
            real_exdark_config,
            LOGGER,
            run_dir,
            models=["yolo26s"],
            variants=["none"],
            device="cpu",
        )
    except Exception as exc:  # noqa: BLE001 - offline machines skip instead of failing
        message = str(exc).lower()
        if "download" in message or "connection" in message or "offline" in message:
            pytest.skip(f"pretrained weights are not available offline: {exc}")
        raise

    model = payload["models"][0]
    check = model["cross_check"]
    assert check is not None
    assert model["map50"] > 0.0, "the fixture must produce matching detections or the check proves nothing"

    # The metric itself, compared on this run's own detections. This is the verdict.
    assert check["metric_check"]["difference"] < 1e-4
    assert check["metric_check"]["within_tolerance"] is True
    assert check["metric_check"]["map50"] == pytest.approx(model["map50"], abs=1e-4)

    # The end-to-end pass runs the same NMS convention, and says so.
    assert check["settings"]["nms_patched"] is True
    assert check["settings"]["multi_label_ultralytics"] is False
    assert check["settings"]["multi_label_predict"] is False
    # Only the hard failure threshold is asserted here. Twelve images carry one or two
    # objects per class, so one object found or missed by the two pipelines' different
    # image transforms moves mAP by several thousandths; the tolerance verdict belongs
    # to the metric check above, which has no such noise. On the full 2,563-image split
    # the same end-to-end comparison lands within 1e-4 of the metric check.
    assert check["difference"] < 0.10

    # Enough of a per-class record to localise a future disagreement.
    assert len(check["ultralytics_per_class"]) == 12
    assert set(check["per_class_difference"]) == set(real_exdark_config.data.classes)
    stored = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert stored["models"][0]["cross_check"]["metric_check"]["difference"] < 1e-4


def test_summary_states_the_cross_check_convention(smoke_config: Config) -> None:
    """summary.md has to carry the multi-label caveat and this run's own cross-check numbers.

    A reader of the report sees a passing cross-check. Without the convention written
    beside it, that reads as clean agreement with a stock ``model.val``, which scores
    every class hypothesis of a box and reads about 0.024 mAP@0.5 higher on ExDark.
    This test keeps the caveat, and the numbers it qualifies, in the generated text.
    """
    from src.evaluate import ClassResult, VariantResult, _markdown_summary

    classes = [
        ClassResult(exdark_class=name, coco_class=name, coco_id=index + 1, instances=10, ap50=0.65, ap50_95=0.35)
        for index, name in enumerate(smoke_config.data.classes)
    ]
    check = {
        "own_map50": 0.65089,
        "ultralytics_map50": 0.65084,
        "difference": 5e-05,
        "metric_check": {"map50": 0.65089, "difference": 0.0, "within_tolerance": True},
        "settings": {},
    }
    checked = VariantResult(
        model="yolo26s", role="primary", weights="w.pt", preprocessing="none", parameters=1,
        gflops=1.0, images=2563, instances=7117, map50=0.65089, map50_95=0.35846,
        classes=classes, strata={}, cross_check=check,
    )
    plain = VariantResult(
        model="yolo26s", role="primary", weights="w.pt", preprocessing="gamma(0.6)", parameters=1,
        gflops=1.0, images=2563, instances=7117, map50=0.62876, map50_95=0.34586,
        classes=classes, strata={},
    )

    text = _markdown_summary(
        [checked, plain],
        smoke_config,
        {name: 10 for name in smoke_config.data.classes},
        {"iterations": 10, "confidence": 0.95, "seed": 1, "unit": "image"},
    )

    assert "multi-label" in text
    assert "single-label convention model.predict uses" in text
    assert "own mAP@0.5 0.6509" in text and "difference 0.00000" in text
    # One line for the model that was cross-checked, none for the variants that were not.
    assert text.count("own mAP@0.5") == 1


def test_summary_says_a_class_with_no_ground_truth_has_no_ap(smoke_config: Config) -> None:
    """A class the split does not annotate has no AP, and the table must not print 0.000.

    mAP now averages over the classes with ground truth, so such a class is left as nan.
    Printed as 0.000 it read as a class the detector scored zero on, and the header
    sentence claimed the split annotates every class in the label space.
    """
    from src.evaluate import ClassResult, VariantResult, _markdown_summary

    names = list(smoke_config.data.classes)
    classes = [
        ClassResult(
            exdark_class=name,
            coco_class=name,
            coco_id=index + 1,
            instances=10 if index == 0 else 0,
            ap50=0.65 if index == 0 else float("nan"),
            ap50_95=0.35 if index == 0 else float("nan"),
        )
        for index, name in enumerate(names)
    ]
    result = VariantResult(
        model="yolo26s", role="primary", weights="w.pt", preprocessing="none", parameters=1,
        gflops=1.0, images=10, instances=10, map50=0.65, map50_95=0.35,
        classes=classes, strata={},
    )

    text = _markdown_summary(
        [result],
        smoke_config,
        {name: 10 if index == 0 else 0 for index, name in enumerate(names)},
        {"iterations": 10, "confidence": 0.95, "seed": 1, "unit": "image"},
    )

    assert "n/a (no ground truth)" in text
    assert "annotated objects over 1 class," in text
    assert "| 0.000 [0.000, 0.000] |" not in text


def test_the_data_card_leaves_out_a_frame_the_split_does_not_name(
    smoke_config: Config, tmp_path: Path
) -> None:
    """A stale converted tree does not get its extra frame counted in the card.

    ``scripts/make_data_card.py`` writes the per-class counts and the lighting counts side
    by side. The lighting counts came from the split membership and the per-class counts
    came from whatever was in ``images/<split>``, so a frame left behind by an older
    conversion was counted by one and not the other, in the same card. The card now takes
    the membership and counts only its members, and records how many frames it left out so
    the difference is visible rather than silent.
    """
    from src.data.exclusions import split_frame_stems

    convert_exdark_to_yolo(smoke_config, LOGGER)
    images = smoke_config.paths.exdark_yolo / "images" / "test"
    labels = smoke_config.paths.exdark_yolo / "labels" / "test"
    stray_image = images / "2099_99999.jpg"
    stray_image.write_bytes(next(iter(sorted(images.glob("*.jpg")))).read_bytes())
    stray_label = next(iter(sorted(labels.glob("*.txt")))).read_text(encoding="utf-8")
    (labels / "2099_99999.txt").write_text(stray_label, encoding="utf-8")

    membership = split_frame_stems(
        smoke_config.paths.exdark_raw / smoke_config.data.exdark.classlist_filename,
        smoke_config.data.split_map,
        smoke_config.project_root,
        smoke_config.data.exdark.exclusions_file,
    )
    card = build_exdark_data_card(
        smoke_config.paths.exdark_yolo,
        tmp_path / "card",
        class_names=smoke_config.data.classes,
        sample_size=0,
        brightness_bins=10,
        seed=0,
        logger=LOGGER,
        membership=membership,
    )
    assert card.summary["measured_images"] == 16
    assert card.summary["membership"] == {
        "checked": True,
        "non_member_frames": {"train": 0, "val": 0, "test": 1},
    }
    per_class = pd.read_csv(card.csv_paths["per_class"])
    assert per_class["boxes"].sum() == 16


def test_the_data_card_says_so_when_it_cannot_check_the_split(
    smoke_config: Config, tmp_path: Path
) -> None:
    """Without the raw split list the card reports no check rather than a clean one."""
    convert_exdark_to_yolo(smoke_config, LOGGER)
    card = build_exdark_data_card(
        smoke_config.paths.exdark_yolo,
        tmp_path / "card",
        class_names=smoke_config.data.classes,
        sample_size=0,
        brightness_bins=10,
        seed=0,
        logger=LOGGER,
    )
    assert card.summary["membership"] == {"checked": False, "non_member_frames": {}}


def test_the_label_anomaly_count_says_which_set_it_covers(
    smoke_config: Config, tmp_path: Path
) -> None:
    """--limit cuts the frames the card measures, not the label files it counts anomalies in.

    The anomaly count is read from every label file on disk, so a limited card showed a count
    larger than the sample beside it with nothing saying which set it described. The same
    applies to a frame the membership check left out: its label file is still counted, so the
    note says the tree rather than the split.
    """
    convert_exdark_to_yolo(smoke_config, LOGGER)
    card = build_exdark_data_card(
        smoke_config.paths.exdark_yolo,
        tmp_path / "card",
        class_names=smoke_config.data.classes,
        sample_size=0,
        brightness_bins=10,
        seed=0,
        logger=LOGGER,
        limit_per_split=1,
    )
    assert card.summary["measured_images"] == 3
    anomalies = card.summary["label_anomalies"]
    assert anomalies
    for split, found in anomalies.items():
        assert "every label file in the tree" in found["covers"], split
        assert "did not measure" in found["covers"], split


def test_the_lighting_distribution_counts_the_membership_and_names_its_source(
    smoke_config: Config, tmp_path: Path
) -> None:
    """The lighting table had no test at all, and it is a number the card is quoted from.

    ``write_lighting_distribution`` walks the authors' class list, applies the committed
    exclusions, and writes a CSV, a figure and a summary; coverage showed every line of it
    unexecuted, and the smoke run skips the data card outright, so nothing in the project
    ran it. A count that included an excluded frame, or that lost a split, would be a wrong
    number in the card with nothing to catch it.
    """
    from src.constants import LIGHTING_TYPES
    from src.data.exclusions import count_splits, split_membership
    from src.datacard import write_lighting_distribution

    convert_exdark_to_yolo(smoke_config, LOGGER)
    classlist = smoke_config.paths.exdark_raw / smoke_config.data.exdark.classlist_filename
    out_dir = tmp_path / "lighting"

    summary = write_lighting_distribution(
        classlist,
        out_dir,
        smoke_config.data.split_map,
        LOGGER,
        project_root=smoke_config.project_root,
        exclusions_file="",
    )

    assert summary is not None
    # The fixture writes lighting value 2 on every row, which is LIGHTING_TYPES[1].
    expected_name = LIGHTING_TYPES[1]
    membership, _ = split_membership(
        classlist, smoke_config.data.split_map, smoke_config.project_root, ""
    )
    sizes = count_splits(membership)
    assert summary["per_split"] == {
        split: {expected_name: size} for split, size in sizes.items() if size
    }
    assert sum(sum(per_split.values()) for per_split in summary["per_split"].values()) == sum(
        sizes.values()
    )

    table = pd.read_csv(summary["csv"])
    assert set(table.columns) == {"split", "lighting", "images"}
    assert int(table["images"].sum()) == sum(sizes.values())
    assert set(table["lighting"]) == {expected_name}
    assert Path(summary["csv"]).is_file()
    assert summary["figure"] and Path(summary["figure"]).is_file()
    written = json.loads((out_dir / "data_card_lighting.json").read_text(encoding="utf-8"))
    assert written["per_split"] == summary["per_split"]
    assert written["source"] == str(classlist)


def test_an_excluded_frame_leaves_the_lighting_count(
    smoke_config: Config, tmp_path: Path
) -> None:
    """The exclusion is the whole reason the function reads the membership, so it is checked.

    A frame the committed list takes out of its split must not be counted there: the card
    describes the split a run measures, and one frame too many in a lighting row is a number
    that disagrees with every other count in the same card.
    """
    from src.datacard import write_lighting_distribution

    convert_exdark_to_yolo(smoke_config, LOGGER)
    classlist = smoke_config.paths.exdark_raw / smoke_config.data.exdark.classlist_filename
    rows = [
        line
        for line in classlist.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.split()[-1].isdigit()
    ]
    body = [
        line
        for line in classlist.read_text(encoding="utf-8").splitlines()
        if line.strip() and line.split()[-1].isdigit()
    ]
    split_value = {name: number for number, name in smoke_config.data.split_map.items()}
    test_rows = [line for line in body if line.split()[-1] == str(split_value["test"])]
    assert len(test_rows) >= 2
    classlist.write_text("\n".join(rows + body) + "\n", encoding="utf-8")

    without = write_lighting_distribution(
        classlist,
        tmp_path / "without",
        smoke_config.data.split_map,
        LOGGER,
        project_root=smoke_config.project_root,
        exclusions_file="",
    )
    assert without is not None

    dropped = test_rows[0].split()[0]
    exclusions = tmp_path / "exclusions.json"
    exclusions.write_text(
        json.dumps(
            {
                "excluded": [
                    {
                        "image": dropped,
                        "split": "test",
                        "duplicate_of": test_rows[1].split()[0],
                        "duplicate_split": "train",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with_exclusion = write_lighting_distribution(
        classlist,
        tmp_path / "with",
        smoke_config.data.split_map,
        LOGGER,
        project_root=tmp_path,
        exclusions_file=exclusions.name,
    )

    assert with_exclusion is not None
    before = sum(without["per_split"]["test"].values())
    after = sum(with_exclusion["per_split"]["test"].values())
    assert after == before - 1, (
        "the excluded frame is still counted in the test split's lighting table"
    )
