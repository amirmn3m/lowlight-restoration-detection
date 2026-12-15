"""Label conversion: the geometry, the split, the failures, and COCO label space."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.config import Config
from src.constants import EXDARK_TO_COCO_ID
from src.data.exdark_to_yolo import (
    ConversionError,
    build_coco_space_dataset,
    convert_exdark_to_yolo,
    label_lines,
    load_classlist,
    normalise_box,
    write_visual_samples,
)
from src.logging_utils import get_logger

LOGGER = get_logger("tests.conversion")


def test_normalise_box_matches_hand_computation() -> None:
    # Box (10, 5, 20, 10) in a 64x48 image.
    box = normalise_box(10, 5, 20, 10, 64, 48)
    assert box is not None
    cx, cy, w, h = box
    assert cx == pytest.approx(20 / 64)
    assert cy == pytest.approx(10 / 48)
    assert w == pytest.approx(20 / 64)
    assert h == pytest.approx(10 / 48)


def test_normalise_box_clips_to_the_image() -> None:
    # A box starting outside the top-left corner is clipped to the image.
    cx, cy, w, h = normalise_box(-10, -5, 30, 20, 64, 48)
    assert cx == pytest.approx(10 / 64)
    assert cy == pytest.approx(7.5 / 48)
    assert w == pytest.approx(20 / 64)
    assert h == pytest.approx(15 / 48)


def test_normalise_box_without_clipping_can_exceed_one() -> None:
    _, _, w, _ = normalise_box(32, 0, 64, 10, 64, 48, clip=False)
    assert w == pytest.approx(1.0)


def test_normalise_box_drops_a_box_outside_the_image() -> None:
    assert normalise_box(100, 100, 10, 10, 64, 48) is None


def test_convert_writes_labels_and_reports_counts(config: Config, tmp_path: Path) -> None:
    report = convert_exdark_to_yolo(config, LOGGER)

    assert report["images_per_split"] == {"train": 3, "val": 2, "test": 2}
    assert report["boxes_per_split"] == {"train": 4, "val": 1, "test": 2}
    assert report["boxes_total"] == 7
    assert report["images_without_boxes"] == ["2015_00005.jpg"]

    label = (config.paths.exdark_yolo / "labels" / "train" / "2015_00001.txt").read_text().strip()
    assert label == "0 0.312500 0.208333 0.312500 0.208333"

    empty_label = config.paths.exdark_yolo / "labels" / "val" / "2015_00005.txt"
    assert empty_label.is_file()
    assert empty_label.read_text() == ""

    assert (config.paths.exdark_yolo / "images" / "train" / "2015_00001.png").is_file()
    assert (config.paths.exdark_yolo / "images" / "train" / "2015_00002.JPG").is_file()

    document = yaml.safe_load((config.paths.exdark_yolo / "data.yaml").read_text())
    assert document["nc"] == 12
    assert document["names"] == list(config.data.classes)
    assert document["test"] == "images/test"


def test_conversion_is_idempotent(config: Config) -> None:
    first = convert_exdark_to_yolo(config, LOGGER)
    second = convert_exdark_to_yolo(config, LOGGER)
    assert first["boxes_total"] == second["boxes_total"]


def test_conversion_stops_when_an_image_is_missing(config: Config) -> None:
    images_dir = config.paths.exdark_raw / config.data.exdark.images_subdir
    (images_dir / "2015_00007.jpg").unlink()
    with pytest.raises(ConversionError, match="missing on disk"):
        convert_exdark_to_yolo(config, LOGGER, force=True)


def test_conversion_stops_on_a_stem_collision(smoke_config: Config) -> None:
    """Two images with the same stem would write the same label file."""
    raw = smoke_config.paths.exdark_raw
    images_dir = raw / smoke_config.data.exdark.images_subdir
    (images_dir / "2015_10001.png").write_bytes((images_dir / "2015_10001.jpg").read_bytes())

    train_json = raw / smoke_config.data.exdark.annotation_files["train"]
    document = json.loads(train_json.read_text())
    document["images"].append({"file_name": "2015_10001.png", "id": 900, "width": 64, "height": 48})
    document["annotations"].append(
        {"id": 900, "image_id": 900, "category_id": 0, "bbox": [4, 4, 20, 20], "area": 400, "iscrowd": 0}
    )
    train_json.write_text(json.dumps(document), encoding="utf-8")

    classlist = raw / smoke_config.data.exdark.classlist_filename
    classlist.write_text(classlist.read_text() + "2015_10001.png 1 2 2 1\n", encoding="utf-8")

    with pytest.raises(ConversionError, match="share the stem"):
        convert_exdark_to_yolo(smoke_config, LOGGER, force=True)


def test_classlist_parsing_rejects_a_bad_split_value(tmp_path: Path) -> None:
    path = tmp_path / "imageclasslist.txt"
    path.write_text("Name | Class | Light | In/Out | Train/Val/Test\n2015_00001.jpg 1 2 2 9\n")
    with pytest.raises(ConversionError, match="unknown split value"):
        load_classlist(path, {1: "train", 2: "val", 3: "test"})


def test_classlist_parsing_rejects_a_short_row(tmp_path: Path) -> None:
    path = tmp_path / "imageclasslist.txt"
    path.write_text("2015_00001.jpg 1 2\n")
    with pytest.raises(ConversionError, match="expected 5 columns"):
        load_classlist(path, {1: "train"})


def test_coco_space_dataset_remaps_the_class_ids(config: Config) -> None:
    convert_exdark_to_yolo(config, LOGGER)
    report = build_coco_space_dataset(config, LOGGER)

    # 2015_00006 is ExDark class 6 (cat) and 2015_00007 is class 7 (chair).
    cat_label = (config.paths.exdark_coco / "labels" / "test" / "2015_00006.txt").read_text().split()
    chair_label = (config.paths.exdark_coco / "labels" / "test" / "2015_00007.txt").read_text().split()
    assert int(cat_label[0]) == EXDARK_TO_COCO_ID["cat"] == 15
    assert int(chair_label[0]) == EXDARK_TO_COCO_ID["chair"] == 56

    document = yaml.safe_load((config.paths.exdark_coco / "data.yaml").read_text())
    assert document["nc"] == 80
    assert document["names"][0] == "person"
    assert report["total_instances"] == {"train": 4, "val": 1, "test": 2}


def test_visual_samples_are_written(config: Config, tmp_path: Path) -> None:
    convert_exdark_to_yolo(config, LOGGER)
    written = write_visual_samples(config, LOGGER, tmp_path / "samples", count=2)
    assert len(written) == 2
    for path in written:
        assert path.is_file()
        assert path.suffix == ".png"
        assert path.stat().st_size > 0


def test_an_exclusion_added_without_reconverting_fails_loudly(
    config: Config, tmp_path: Path
) -> None:
    """Evaluation re-derives the membership instead of trusting the converted tree.

    The tree under ``paths.exdark_coco`` is derived: the converter applies the committed
    exclusions once, and nothing downstream re-reads the official list. An exclusion added
    after that conversion leaves the dropped frame in the tree, and evaluation used to score
    it - which is the duplicate the exclusion exists to keep out of the results.
    """
    from src.evaluate import build_ground_truth

    convert_exdark_to_yolo(config, LOGGER)
    build_coco_space_dataset(config, LOGGER)
    test_images = sorted((config.paths.exdark_coco / "images" / "test").iterdir())
    assert test_images, "the fixture converted no test frames"
    dropped = test_images[0].name
    kept = sorted((config.paths.exdark_coco / "images" / "train").iterdir())[0].name
    exclusions = tmp_path / "exclusions.json"
    exclusions.write_text(
        json.dumps(
            {
                "excluded": [
                    {
                        "image": dropped,
                        "split": "test",
                        "duplicate_of": kept,
                        "duplicate_split": "train",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    import dataclasses

    exdark = dataclasses.replace(config.data.exdark, exclusions_file=str(exclusions))
    config = dataclasses.replace(config, data=dataclasses.replace(config.data, exdark=exdark))

    with pytest.raises(RuntimeError, match="not the split's membership"):
        build_ground_truth(config, LOGGER)


def test_classlist_parsing_rejects_a_file_listed_twice(tmp_path: Path) -> None:
    """A stem in two splits is the leak the whole membership chain exists to prevent.

    The membership is a dict keyed by file name, so a second line would silently overwrite
    the first and move the frame to whichever split was written last. It raises instead, and
    nothing tested that branch.
    """
    path = tmp_path / "imageclasslist.txt"
    path.write_text(
        "Name | Class | Light | In/Out | Train/Val/Test\n"
        "2015_00001.jpg 1 2 2 1\n"
        "2015_00001.jpg 1 2 2 3\n"
    )
    with pytest.raises(ConversionError, match="listed twice"):
        load_classlist(path, {1: "train", 2: "val", 3: "test"})


def test_reconverting_removes_a_frame_that_left_its_split(config: Config, tmp_path: Path) -> None:
    """The one-command fix for a tree older than the exclusion list has to actually fix it.

    convert_labels skips an image that is already on disk, so without pruning a frame that
    left its split survives a --force rebuild and the membership check keeps refusing the
    tree. Pruning is what makes "convert again" a complete answer.
    """
    import dataclasses

    from src.evaluate import build_ground_truth

    convert_exdark_to_yolo(config, LOGGER)
    build_coco_space_dataset(config, LOGGER)
    test_images = sorted((config.paths.exdark_coco / "images" / "test").iterdir())
    dropped = test_images[0].name
    kept = sorted((config.paths.exdark_coco / "images" / "train").iterdir())[0].name
    exclusions = tmp_path / "exclusions.json"
    exclusions.write_text(
        json.dumps(
            {"excluded": [{"image": dropped, "split": "test", "duplicate_of": kept, "duplicate_split": "train"}]}
        ),
        encoding="utf-8",
    )
    exdark = dataclasses.replace(config.data.exdark, exclusions_file=str(exclusions))
    config = dataclasses.replace(config, data=dataclasses.replace(config.data, exdark=exdark))

    convert_exdark_to_yolo(config, LOGGER, force=True)
    build_coco_space_dataset(config, LOGGER, force=True)

    assert not (config.paths.exdark_coco / "images" / "test" / dropped).exists()
    ground_truth = build_ground_truth(config, LOGGER)
    assert dropped.split(".")[0] not in {path.stem for path in ground_truth.image_paths}


def test_label_anomalies_counts_what_a_run_would_drop_or_double(tmp_path: Path) -> None:
    """Two annotations that a run silently loses or double-counts, counted by file and line."""
    from src.data.exdark_to_yolo import label_anomalies

    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "a.txt").write_text("2 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.2 0.2\n99 0.5 0.5 0.2 0.2\n")
    (labels / "b.txt").write_text("3 0.5 0.5 0.2 0.2\n")

    found = label_anomalies(labels, range(12))

    assert found["duplicate"] == 1
    assert found["out_of_range"] == 1
    assert found["duplicate_files"] == ["a.txt:2"]
    assert found["out_of_range_files"] == ["a.txt:3"]

    # The COCO-space tree is written in COCO ids, so the same file is clean when those are
    # the classes the split scores: a range check would call every class above 11 an error.
    assert label_anomalies(labels, [2, 3, 99])["out_of_range"] == 0


def test_the_class_map_is_injective_and_names_the_same_coco_id_the_table_uses() -> None:
    """The map every number depends on: one id per ExDark class, and the id is that class.

    A shifted map would relabel every box in the corpus and the labels would stay
    self-consistent, so nothing downstream could see it. This pins the two directions
    against each other and against COCO80_NAMES, which is the only other place the
    ordering lives.
    """
    from src.constants import COCO80_NAMES, EXDARK_CLASSES, EXDARK_TO_COCO, EXDARK_TO_COCO_ID

    assert sorted(EXDARK_TO_COCO) == sorted(EXDARK_CLASSES), "every ExDark class needs a COCO name"

    ids = [EXDARK_TO_COCO_ID[name] for name in EXDARK_CLASSES]
    assert len(set(ids)) == len(EXDARK_CLASSES), f"two classes share a COCO id: {ids}"
    assert len(set(EXDARK_TO_COCO.values())) == len(EXDARK_TO_COCO), "two classes share a COCO name"

    for name in EXDARK_CLASSES:
        coco_id = EXDARK_TO_COCO_ID[name]
        assert COCO80_NAMES[coco_id] == EXDARK_TO_COCO[name], (
            f"{name} maps to id {coco_id}, which is {COCO80_NAMES[coco_id]!r} in COCO order, "
            f"not {EXDARK_TO_COCO[name]!r}"
        )

    # The reverse map the reports build from the same table must be the exact inverse.
    reverse = {coco_id: name for name, coco_id in EXDARK_TO_COCO_ID.items()}
    assert len(reverse) == len(EXDARK_TO_COCO_ID)
    assert all(reverse[EXDARK_TO_COCO_ID[name]] == name for name in EXDARK_CLASSES)


def test_a_box_hanging_off_one_edge_only_is_counted_as_clipped() -> None:
    """The clip guard is a chain of ``or``s: a box out on one side alone still counts.

    Joined by ``and`` the guard would only fire for a box out on every side at once, so a box
    hanging off the left edge but sitting inside the top would be clipped without being
    counted - and nothing else in the run notices, because the box is normalised either way.
    """
    from src.data.annotations import Annotation, ImageRecord

    record = ImageRecord(file_name="a.jpg", width=64, height=48, image_id=1)
    annotations = [Annotation(file_name="a.jpg", category="dog", bbox=(-8.0, 10.0, 30.0, 10.0))]
    lines, stats = label_lines(annotations, record, {"dog": 0}, clip=True)
    assert stats["clipped"] == 1, "a box out on the left edge was not counted as clipped"
    assert stats["dropped"] == 0
    assert len(lines) == 1
