"""The authors' own annotation release: parsing, matching, and the loud failures.

The regression these tests exist for: the archive holds ``2015_00391.jpg.txt``
for the image ``2015_00391.JPG``, and a converter that matches annotation files
to images by exact name drops that image's seven boxes without a word. The
fixtures reproduce the same shape on a miniature dataset.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pytest

from src.config import Config, load_config
from src.data.annotations import ConversionError
from src.data.exdark_official import (
    annotation_stem,
    compare_sources,
    index_annotation_files,
    load_official_annotations,
    parse_annotation_file,
    parse_annotation_lines,
)
from src.data.exdark_to_yolo import convert_exdark_to_yolo, load_coco_annotations
from src.data.verify import verify_converted, verify_exdark
from src.logging_utils import get_logger
from tests.conftest import CONFIG_PATH, DEFAULT_EXDARK_PLAN, build_exdark_root, build_official_annotations

LOGGER = get_logger("tests.official")


def _images_dir(config: Config) -> Path:
    return config.paths.exdark_raw / config.data.exdark.images_subdir


def _official_dir(config: Config) -> Path:
    return config.paths.exdark_raw / config.data.exdark.official_annotations_subdir


def _with_source(config: Config, source: str) -> Config:
    """The same config with ``data.exdark.annotations_source`` replaced."""
    return dataclasses.replace(
        config,
        data=dataclasses.replace(
            config.data,
            exdark=dataclasses.replace(config.data.exdark, annotations_source=source),
        ),
    )


def test_parser_reads_the_bbgt_format(tmp_path: Path) -> None:
    path = tmp_path / "2015_02161.jpg.txt"
    path.write_text(
        "% bbGt version=3\n"
        "Bus 48 118 485 184 0 0 0 0 0 0 0\n"
        "People 302 200 43 128 0 0 0 0 0 0 0\n",
        encoding="utf-8",
    )
    rows = parse_annotation_file(path)
    assert rows == [
        ("Bus", 48.0, 118.0, 485.0, 184.0),
        ("People", 302.0, 200.0, 43.0, 128.0),
    ]


def test_parser_accepts_a_header_only_file() -> None:
    # 2015_05894 in the real archive has no object at all.
    assert parse_annotation_lines(["% bbGt version=3"], "x.txt") == []


def test_parser_rejects_a_short_line() -> None:
    with pytest.raises(ConversionError, match="at least 5 columns"):
        parse_annotation_lines(["% bbGt version=3", "Bus 48 118 485"], "x.txt")


def test_parser_rejects_a_non_numeric_box() -> None:
    with pytest.raises(ConversionError, match="not numbers"):
        parse_annotation_lines(["Bus forty-eight 118 485 184"], "x.txt")


def test_annotation_stem_ignores_extension_case() -> None:
    assert annotation_stem(Path("ExDark_Annno/Bicycle/2015_00391.jpg.txt")) == "2015_00391"
    assert annotation_stem(Path("ExDark_Annno/Dog/2015_05230.JPEG.txt")) == "2015_05230"


def test_top_level_text_file_is_not_an_annotation(tmp_path: Path) -> None:
    # The archive ships imageclasslist.txt beside the class folders.
    (tmp_path / "Cat").mkdir()
    (tmp_path / "Cat" / "2015_00001.jpg.txt").write_text("Cat 1 2 3 4\n", encoding="utf-8")
    (tmp_path / "imageclasslist.txt").write_text("2015_00001.jpg 1 2 1 1\n", encoding="utf-8")

    index, unmatched = index_annotation_files(tmp_path)

    assert list(index) == ["2015_00001"]
    assert [path.name for path in unmatched] == ["imageclasslist.txt"]


def test_two_files_for_the_same_stem_stop_the_load(tmp_path: Path) -> None:
    for folder in ("Cat", "Dog"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "2015_00001.jpg.txt").write_text("Cat 1 2 3 4\n", encoding="utf-8")
    with pytest.raises(ConversionError, match="both describe the image stem"):
        index_annotation_files(tmp_path)


def test_extension_case_mismatch_keeps_the_boxes(config: Config) -> None:
    """The 2015_00391 regression: ``.jpg.txt`` next to ``.JPG``."""
    build_official_annotations(
        config.paths.exdark_raw,
        DEFAULT_EXDARK_PLAN,
        annotation_extension={"2015_00002.JPG": ".jpg"},
    )
    images, annotations, categories = load_official_annotations(_official_dir(config), _images_dir(config))

    assert "2015_00002.JPG" in images
    boxes = annotations["2015_00002.JPG"]
    assert len(boxes) == 1
    assert boxes[0].bbox == (0.0, 0.0, 32.0, 24.0)
    assert boxes[0].category == "Boat"
    assert sorted(categories.values()) == ["Bicycle", "Boat", "Bottle", "Bus", "Cat", "Chair"]


def test_an_image_without_an_annotation_file_stops_the_load(config: Config) -> None:
    build_official_annotations(config.paths.exdark_raw, DEFAULT_EXDARK_PLAN, skip=["2015_00003.jpg"])
    with pytest.raises(ConversionError, match="have no annotation file"):
        load_official_annotations(_official_dir(config), _images_dir(config))


def test_an_annotation_for_a_missing_image_stops_the_load(config: Config) -> None:
    root = build_official_annotations(config.paths.exdark_raw, DEFAULT_EXDARK_PLAN)
    (root / "Cat" / "2015_09999.jpg.txt").write_text("Cat 1 2 3 4\n", encoding="utf-8")
    with pytest.raises(ConversionError, match="describe images that are not"):
        load_official_annotations(root, _images_dir(config))


def test_conversion_prefers_the_authors_release(official_config: Config) -> None:
    report = convert_exdark_to_yolo(official_config, LOGGER)

    assert report["annotation_source"] == "official"
    assert report["boxes_total"] == 7
    assert report["images_per_split"] == {"train": 3, "val": 2, "test": 2}
    # 2015_00002.JPG is the extension-case image in this fixture.
    label = (official_config.paths.exdark_yolo / "labels" / "train" / "2015_00002.txt").read_text()
    assert label.strip() == "1 0.250000 0.250000 0.500000 0.500000"
    # An image the authors left without an object still gets an empty label file.
    assert (official_config.paths.exdark_yolo / "labels" / "val" / "2015_00005.txt").read_text() == ""


def test_auto_falls_back_to_the_mirror_and_says_so(config: Config, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        report = convert_exdark_to_yolo(config, LOGGER)

    assert report["annotation_source"] == "mirror"
    assert any("2015_00391" in record.getMessage() for record in caplog.records)


def test_forcing_the_official_source_without_the_archive_stops(config: Config) -> None:
    with pytest.raises(ConversionError, match="annotations_source is 'official'"):
        convert_exdark_to_yolo(_with_source(config, "official"), LOGGER)


def test_an_unknown_source_stops(config: Config) -> None:
    with pytest.raises(ConversionError, match="expected one of"):
        convert_exdark_to_yolo(_with_source(config, "authoritative"), LOGGER)


def test_comparison_names_the_image_whose_boxes_differ(official_config: Config) -> None:
    official = load_official_annotations(_official_dir(official_config), _images_dir(official_config))
    mirror = load_coco_annotations(
        [official_config.paths.exdark_raw / name for name in official_config.data.exdark.annotation_files.values()]
    )

    comparison = compare_sources(official, mirror)
    assert comparison.agrees
    assert comparison.boxes_official == comparison.boxes_mirror == 7

    images, annotations, categories = mirror
    annotations["2015_00003.jpg"] = []
    dropped = compare_sources(official, (images, annotations, categories))
    assert not dropped.agrees
    assert dropped.images_with_different_box_counts == (("2015_00003.jpg", 2, 0),)
    assert "2015_00003.jpg (2 vs 0)" in dropped.summary()


def test_verify_exdark_reports_the_source_and_the_agreement(official_config: Config) -> None:
    checks = {check.name: check for check in verify_exdark(official_config, LOGGER, check_official_totals=False)}

    assert checks["exdark.annotation_source"].ok is True
    assert "official" in checks["exdark.annotation_source"].detail
    assert checks["exdark.sources_agree"].ok is True
    assert "mirror_shortfall" not in checks


def test_the_mirror_source_raises_a_shortfall_warning(config: Config) -> None:
    checks = {check.name: check for check in verify_exdark(config, LOGGER, check_official_totals=False)}

    assert checks["exdark.annotation_source"].ok is False
    assert checks["exdark.annotation_source"].severity == "warning"
    assert checks["exdark.mirror_shortfall"].severity == "warning"
    assert "2015_00391" in checks["exdark.mirror_shortfall"].detail


def test_every_written_label_is_checked_against_the_authors_file(official_config: Config) -> None:
    convert_exdark_to_yolo(official_config, LOGGER)
    checks = {check.name: check for check in verify_converted(official_config, LOGGER)}

    assert checks["yolo.official_boxes"].ok is True
    assert "7 box(es)" in checks["yolo.official_boxes"].detail


def test_a_moved_box_is_caught_against_the_authors_file(official_config: Config) -> None:
    convert_exdark_to_yolo(official_config, LOGGER)
    label = official_config.paths.exdark_yolo / "labels" / "test" / "2015_00006.txt"
    label.write_text("5 0.500000 0.500000 0.900000 0.900000\n", encoding="utf-8")

    checks = {check.name: check for check in verify_converted(official_config, LOGGER)}
    assert checks["yolo.official_boxes"].ok is False
    assert "differ" in checks["yolo.official_boxes"].detail


def test_a_lost_box_is_caught_against_the_authors_file(official_config: Config) -> None:
    convert_exdark_to_yolo(official_config, LOGGER)
    label = official_config.paths.exdark_yolo / "labels" / "train" / "2015_00003.txt"
    label.write_text("", encoding="utf-8")

    checks = {check.name: check for check in verify_converted(official_config, LOGGER)}
    assert checks["yolo.official_boxes"].ok is False
    assert "different box count" in checks["yolo.official_boxes"].detail


def test_the_label_check_warns_when_the_archive_is_absent(config: Config) -> None:
    convert_exdark_to_yolo(config, LOGGER)
    checks = {check.name: check for check in verify_converted(config, LOGGER)}

    assert checks["yolo.official_boxes"].severity == "warning"
    assert "not at" in checks["yolo.official_boxes"].detail


def test_the_archive_furniture_is_not_counted_as_annotations(tmp_path: Path) -> None:
    """The download counts annotation files, not files: the archive carries extras."""
    from src.data.download import count_annotation_files

    (tmp_path / "Cat").mkdir()
    (tmp_path / "Cat" / "2015_00001.jpg.txt").write_text("Cat 1 2 3 4\n", encoding="utf-8")
    (tmp_path / "Cat" / "._2015_00001.jpg.txt").write_text("junk", encoding="utf-8")
    (tmp_path / "imageclasslist.txt").write_text("2015_00001.jpg 1 2 1 1\n", encoding="utf-8")
    (tmp_path / "__MACOSX" / "Cat").mkdir(parents=True)
    (tmp_path / "__MACOSX" / "Cat" / "2015_00001.jpg.txt").write_text("Cat 1 2 3 4\n", encoding="utf-8")

    assert count_annotation_files(tmp_path) == 1


def test_box_bounds_reads_the_image_size_the_authors_files_do_not_carry(official_config: Config) -> None:
    """A box inside the image must not be reported as outside it.

    The authors' files carry boxes but no image size, so the record's own width and
    height are 0 for this source. Comparing against those reported every box in the
    real dataset (all 23,710) as extending past the edge, which reads as a data
    defect rather than a bug in the check.
    """
    checks = {check.name: check for check in verify_exdark(official_config, LOGGER, check_official_totals=False)}

    bounds = checks["exdark.box_bounds"]
    assert bounds.ok is True, bounds.detail
    assert bounds.detail.startswith("0 box(es)")


def test_a_box_past_the_image_edge_is_still_caught(tmp_path: Path) -> None:
    """Reading the size must not turn the check off: a genuinely out-of-bounds box fails."""
    plan = (("2015_40001.jpg", 3, 1, [(60.0, 5.0, 20.0, 10.0)]),)  # 60 + 20 = 80 in a 64 px wide image
    root = tmp_path / "out_of_bounds"
    build_exdark_root(root / "raw" / "exdark", plan)
    build_official_annotations(root / "raw" / "exdark", plan)
    config = load_config(
        CONFIG_PATH,
        [
            f"paths.data_root={root}",
            "device=cpu",
            "num_workers=0",
            "data.exdark.annotations_source=official",
        ],
    )

    checks = {check.name: check for check in verify_exdark(config, LOGGER, check_official_totals=False)}

    bounds = checks["exdark.box_bounds"]
    assert bounds.ok is False
    assert bounds.detail.startswith("1 box(es)")
    assert bounds.severity == "warning"
