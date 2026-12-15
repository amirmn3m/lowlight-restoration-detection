"""Verification: the checks must fail loudly, not shrug."""

from __future__ import annotations

import ast
import json

from src.config import Config
from src.data.exclusions import configured_split_sizes
from src.data.exdark_to_yolo import convert_exdark_to_yolo
from src.data.verify import (
    VerificationError,
    raise_for_errors,
    summarize,
    verify_converted,
    verify_exdark,
)
from src.logging_utils import get_logger

LOGGER = get_logger("tests.verify")


def _by_name(checks):
    return {check.name: check for check in checks}


def test_exdark_structure_passes_without_official_totals(config: Config) -> None:
    checks = verify_exdark(config, LOGGER, check_official_totals=False)
    named = _by_name(checks)
    assert named["exdark.images_dir"].ok
    assert named["exdark.categories"].ok
    assert named["exdark.box_area"].ok
    assert named["exdark.image_count"].ok
    # The check is skipped but must say so rather than silently pass.
    assert named["exdark.image_count"].severity == "warning"
    assert not any(check.ok is False and check.severity == "error" for check in checks)


def test_exdark_counts_fail_against_the_official_totals(config: Config) -> None:
    checks = verify_exdark(config, LOGGER, check_official_totals=True)
    named = _by_name(checks)
    assert named["exdark.image_count"].ok is False
    assert named["exdark.box_count"].ok is False
    assert named["exdark.split_sizes"].ok is False


def test_images_without_boxes_are_reported_as_a_warning(config: Config) -> None:
    checks = _by_name(verify_exdark(config, LOGGER, check_official_totals=False))
    warning = checks["exdark.images_without_boxes"]
    assert warning.ok is True
    assert warning.severity == "warning"
    assert "2015_00005.jpg" in warning.detail


def test_converted_dataset_verifies_clean(config: Config) -> None:
    convert_exdark_to_yolo(config, LOGGER)
    checks = verify_converted(config, LOGGER)
    failed = [check for check in checks if not check.ok and check.severity == "error"]
    assert not failed, failed


def test_a_deleted_label_file_is_caught(config: Config) -> None:
    convert_exdark_to_yolo(config, LOGGER)
    (config.paths.exdark_yolo / "labels" / "test" / "2015_00006.txt").unlink()
    checks = _by_name(verify_converted(config, LOGGER))
    assert checks["yolo.test.label_files"].ok is False


def test_out_of_range_coordinates_are_caught(config: Config) -> None:
    convert_exdark_to_yolo(config, LOGGER)
    label = config.paths.exdark_yolo / "labels" / "test" / "2015_00006.txt"
    label.write_text("99 1.400000 0.500000 0.200000 0.200000\n", encoding="utf-8")
    checks = _by_name(verify_converted(config, LOGGER))
    assert checks["yolo.test.values"].ok is False
    assert checks["yolo.test.classes"].ok is False


def test_raise_for_errors_reports_every_failure(config: Config) -> None:
    checks = verify_exdark(config, LOGGER, check_official_totals=True)
    report = summarize(checks)
    assert report["passed"] is False
    assert report["errors"] >= 3
    try:
        raise_for_errors(checks)
    except VerificationError as exc:
        message = str(exc)
        assert "exdark.image_count" in message
        assert "exdark.box_count" in message
    else:  # pragma: no cover - the call above must raise
        raise AssertionError("raise_for_errors did not raise")


def test_verification_report_is_json_serialisable(config: Config) -> None:
    report = summarize(verify_exdark(config, LOGGER, check_official_totals=False))
    text = json.dumps(report)
    assert '"checks"' in text


def test_the_verifier_counts_the_membership_a_run_measures(config: Config) -> None:
    """The split-size check reports the same frames the baseline check requires.

    The two numbers used to be produced by two pieces of code: the verifier subtracted
    the exclusions from the published totals, and the notebook's baseline check read the
    download's total from the config. They now come from one function, so a new
    exclusion moves both or neither.
    """
    named = _by_name(verify_exdark(config, LOGGER))
    counted = ast.literal_eval(named["exdark.split_sizes"].detail.split(" (official")[0])
    assert counted == configured_split_sizes(config)


def test_the_config_and_the_constants_state_the_same_exdark_totals() -> None:
    """Two authorities for one number is how a gate and a checker come apart.

    ``verify.py`` compares the tree against ``src.constants``; ``preflight.data_check``
    compares it against ``configs/stage1.yaml``. Both are right today, and nothing
    noticed if one was edited: the gate would then accept a tree the checker rejects,
    or the reverse, and each would look authoritative. This test makes the two copies
    agree, so an edit to either side has to be an edit to both.
    """
    from pathlib import Path

    from src.config import load_config
    from src.constants import (
        OFFICIAL_CLASS_IMAGE_COUNTS,
        OFFICIAL_SPLIT_IMAGES,
        OFFICIAL_TOTAL_BOXES,
        OFFICIAL_TOTAL_IMAGES,
    )

    root = Path(__file__).resolve().parents[1]
    expected = load_config(root / "configs" / "stage1.yaml", []).data.exdark.expected
    assert int(expected.images) == OFFICIAL_TOTAL_IMAGES
    assert int(expected.boxes) == OFFICIAL_TOTAL_BOXES
    assert {
        "train": int(expected.train_images),
        "val": int(expected.val_images),
        "test": int(expected.test_images),
    } == dict(OFFICIAL_SPLIT_IMAGES)
    assert {
        name: int(count) for name, count in expected.per_class_images.items()
    } == dict(OFFICIAL_CLASS_IMAGE_COUNTS)
