"""The duplicate exclusions: ten frames, one side of each pair, and no train frame lost.

The rule Amir approved: keep the copy in train and drop the other side of the pair
when a pair involves train; when a pair is entirely inside validation and test, keep
the validation copy and drop the test copy. These tests hold the committed list to
that rule, hold the rule to the official split column, and check that applying the
list leaves no pair crossing a split boundary.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.config import Config, RestorationDataConfig, load_config
from src.data.exclusions import (
    Exclusion,
    ExclusionError,
    apply_exclusions,
    configured_split_sizes,
    count_splits,
    describe_exclusions,
    load_exclusions,
    split_membership,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "stage1.yaml"
EXCLUSIONS = ROOT / "configs" / "exdark_excluded_images.json"
CHILD = ROOT / "tests" / "membership_child.py"
LOGGER = logging.getLogger("tests.test_exclusions")

#: The ten pairs from DEFECTS.md D49, with each side's split read from the official
#: imageclasslist.txt (1 = train, 2 = val, 3 = test). D49 recorded four of these with
#: the sides reversed; the split column is the authority and these are its values.
PAIRS: tuple[tuple[str, str, str, str], ...] = (
    ("2015_00253.jpg", "val", "2015_06378.jpg", "train"),
    ("2015_01506.jpg", "train", "2015_01800.JPEG", "test"),
    ("2015_01626.jpg", "val", "2015_04841.JPEG", "test"),
    ("2015_01767.png", "test", "2015_04798.png", "val"),
    ("2015_04079.jpg", "val", "2015_07094.jpg", "train"),
    ("2015_04082.jpg", "val", "2015_07095.jpg", "train"),
    ("2015_04200.jpg", "test", "2015_07203.jpg", "val"),
    ("2015_05191.jpg", "train", "2015_05374.jpg", "test"),
    ("2015_05227.jpg", "val", "2015_05407.jpg", "test"),
    ("2015_06308.jpg", "train", "2015_06550.jpg", "val"),
)


def _classlist() -> dict[str, str]:
    """A membership holding every pair, at the split the official list gives it."""
    membership: dict[str, str] = {}
    for first, first_split, second, second_split in PAIRS:
        membership[first] = first_split
        membership[second] = second_split
    # A frame in each split that is not part of any pair, so the counts have a base.
    membership.update({"2015_90001.jpg": "train", "2015_90002.jpg": "val", "2015_90003.jpg": "test"})
    return membership


def _drop_side(first: str, first_split: str, second: str, second_split: str) -> str:
    """The side the approved rule removes."""
    if "train" in (first_split, second_split):
        return first if first_split != "train" else second
    # val / test only: the validation copy stays.
    return first if first_split == "test" else second


def test_the_committed_list_drops_exactly_one_side_of_each_pair() -> None:
    exclusions = load_exclusions(EXCLUSIONS)
    assert len(exclusions) == len(PAIRS) == 10
    dropped = {exclusion.image: exclusion for exclusion in exclusions}
    for first, first_split, second, second_split in PAIRS:
        expected = _drop_side(first, first_split, second, second_split)
        assert expected in dropped, f"{expected} should be the side that leaves its split"
        entry = dropped[expected]
        kept = second if expected == first else first
        assert entry.duplicate_of == kept
        assert entry.split == (first_split if expected == first else second_split)
        assert entry.duplicate_split == (second_split if expected == first else first_split)
        assert kept not in dropped, f"{kept} is the copy that must stay"


def test_no_train_frame_is_dropped() -> None:
    """The rule protects training data: a train frame leaves only if no copy is in train."""
    exclusions = load_exclusions(EXCLUSIONS)
    assert not [entry for entry in exclusions if entry.split == "train"]


def test_the_committed_list_takes_four_from_validation_and_six_from_test() -> None:
    described = describe_exclusions(load_exclusions(EXCLUSIONS))
    assert described["per_split"] == {"train": 0, "val": 4, "test": 6}
    assert described["count"] == 10


def test_applying_the_list_leaves_no_pair_crossing_a_split() -> None:
    """The property that cannot come back: after the exclusions, no pair spans two splits.

    This is the same check the duplicate scan makes on pixels, made on the membership
    the scan reports, so a pair added back to a split fails here even when nobody
    re-runs the scan.
    """
    membership = _classlist()
    kept, dropped = apply_exclusions(membership, load_exclusions(EXCLUSIONS))
    assert len(dropped) == 10
    for first, _first_split, second, _second_split in PAIRS:
        present = [name for name in (first, second) if name in kept]
        assert len(present) == 1, f"exactly one copy of {first}/{second} must stay: {present}"


def test_an_entry_that_names_the_wrong_split_is_refused() -> None:
    """A reversed side would delete a frame the official split keeps, so it is refused."""
    membership = _classlist()
    wrong = Exclusion(
        image="2015_06378.jpg", split="val", duplicate_of="2015_00253.jpg", duplicate_split="train"
    )
    with pytest.raises(ExclusionError, match="official list"):
        apply_exclusions(membership, [wrong])


def test_an_excluded_image_missing_from_the_list_is_refused() -> None:
    membership = _classlist()
    unknown = Exclusion(
        image="2015_00000.jpg", split="val", duplicate_of="2015_06378.jpg", duplicate_split="train"
    )
    with pytest.raises(ExclusionError, match="not in the official split list"):
        apply_exclusions(membership, [unknown])


def test_a_copy_that_is_itself_gone_is_refused(tmp_path: Path) -> None:
    membership = {"2015_00253.jpg": "val"}
    entry = Exclusion(
        image="2015_00253.jpg", split="val", duplicate_of="2015_06378.jpg", duplicate_split="train"
    )
    with pytest.raises(ExclusionError, match="not in the official split list either"):
        apply_exclusions(membership, [entry])


def test_a_missing_exclusion_file_is_an_error_not_an_empty_list(tmp_path: Path) -> None:
    with pytest.raises(ExclusionError, match="does not exist"):
        load_exclusions(tmp_path / "absent.json")


def test_the_same_image_dropped_and_kept_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "exclusions.json"
    path.write_text(
        json.dumps(
            {
                "excluded": [
                    {"image": "a.jpg", "split": "val", "duplicate_of": "b.jpg", "duplicate_split": "train"},
                    {"image": "b.jpg", "split": "train", "duplicate_of": "a.jpg", "duplicate_split": "val"},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ExclusionError, match="dropped in one entry and kept in another"):
        load_exclusions(path)


def test_an_entry_with_an_unknown_split_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "exclusions.json"
    path.write_text(
        json.dumps(
            {
                "excluded": [
                    {"image": "a.jpg", "split": "holdout", "duplicate_of": "b.jpg", "duplicate_split": "train"}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ExclusionError, match="not one of"):
        load_exclusions(path)


def test_the_configuration_points_at_the_committed_list() -> None:
    """The exclusion list is configuration, not a literal inside three modules."""
    assert RestorationDataConfig().split_file  # the LOL split is configured too
    config = load_config(CONFIG, [])
    assert config.data.exdark.exclusions_file == "configs/exdark_excluded_images.json"
    assert (ROOT / config.data.exdark.exclusions_file).is_file()


def _raw_tree(tmp_path: Path, membership: dict[str, str]) -> Path:
    """A raw ExDark root holding an official split list and an empty file per image."""
    raw = tmp_path / "raw" / "exdark"
    images = raw / "JPEGImages" / "IMGS"
    images.mkdir(parents=True)
    for name in membership:
        (images / name).write_bytes(b"")
    split_column = {"train": 1, "val": 2, "test": 3}
    lines = ["Name | Class | Light | In/Out | Train/Val/Test"]
    for name, split in membership.items():
        lines.append(f"{name} 1 2 2 {split_column[split]}")
    (raw / "imageclasslist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return raw


def test_the_verifier_counts_the_split_a_run_uses(tmp_path: Path, smoke_config: Config) -> None:
    """The split-size check compares against the official totals minus the exclusions.

    The check this holds is ``exdark.split_sizes``: it compared a run's membership with the
    download's own totals, which the ten excluded frames made every correct run fail. The
    fixture takes one validation frame out of its split, so the expectation the verifier
    prints has to be the official validation count minus one, and has to say why.
    """
    from src.data.verify import OFFICIAL_SPLIT_IMAGES, verify_exdark

    exclusions = tmp_path / "one_duplicate.json"
    exclusions.write_text(
        json.dumps(
            {
                "excluded": [
                    {
                        "image": "2015_10003.jpg",
                        "split": "val",
                        "duplicate_of": "2015_10001.jpg",
                        "duplicate_split": "train",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    config = load_config(
        CONFIG,
        [
            f"paths.data_root={smoke_config.paths.data_root}",
            "device=cpu",
            "num_workers=0",
            "conversion.sample_count=1",
            f"data.exdark.exclusions_file={exclusions}",
            "data.lol.expected_pairs={our485: 1, eval15: 1}",
            "evaluation.bootstrap_iterations=25",
        ],
    )
    checks = {
        check.name: check
        for check in verify_exdark(config, LOGGER, check_official_totals=True)
    }
    sizes = checks["exdark.split_sizes"]
    expected = dict(OFFICIAL_SPLIT_IMAGES)
    expected["val"] -= 1
    assert "minus 1 duplicate(s)" in sizes.detail
    assert str(expected) in sizes.detail
    # The fixture is sixteen frames, so the count cannot match the published totals. What
    # this holds is the expectation the count is compared against, which is the fault.
    assert sizes.ok is False


def test_the_split_sizes_count_the_membership_and_not_the_download(tmp_path: Path) -> None:
    """How many frames a run measures: the official split minus the exclusions.

    ``data.exdark.expected.test_images`` is the download's total, 6 frames more than the
    test split holds after the duplicate frames leave theirs. A check built on the
    download's total fails every correct pass over the split, which is what happened to
    the notebook's baseline check.
    """
    membership = _classlist()
    raw = _raw_tree(tmp_path, membership)
    config = load_config(
        CONFIG,
        [
            f"paths.data_root={tmp_path}",
            "device=cpu",
            "num_workers=0",
            f"data.exdark.exclusions_file={EXCLUSIONS}",
        ],
    )
    sizes = configured_split_sizes(config)
    kept, _ = split_membership(
        raw / "imageclasslist.txt",
        config.data.split_map,
        config.project_root,
        str(EXCLUSIONS),
    )
    assert sizes == count_splits(kept)
    dropped = {exclusion.image for exclusion in load_exclusions(EXCLUSIONS)}
    assert sizes == {
        split: sum(
            1 for name, where in membership.items() if where == split and name not in dropped
        )
        for split in ("train", "val", "test")
    }
    assert sizes["test"] != config.data.exdark.expected.test_images


def test_counting_a_split_nobody_uses_is_zero_not_a_missing_key() -> None:
    assert count_splits({"a.jpg": "train"}) == {"train": 1, "val": 0, "test": 0}


def test_the_membership_is_byte_identical_in_two_fresh_processes(tmp_path: Path) -> None:
    """Two interpreters, two hash seeds, one membership.

    The in-process tests above cannot see a dependency on the interpreter: a hash order
    or a filesystem order gives the same answer twice inside one process and a different
    one on the next machine. That matters here more than anywhere else in the project,
    because every count, every cache key and every reported number downstream is a count
    of this membership, and the exclusions were applied to it after the fact - so the
    official list, the exclusion file, and the order the two are combined in all have to
    give the same bytes everywhere. The child prints every member, not a summary, so a
    difference in one frame is visible.
    """
    raw = _raw_tree(tmp_path, _classlist())
    outputs = []
    for hash_seed in ("0", "1"):
        environment = dict(os.environ, PYTHONHASHSEED=hash_seed)
        result = subprocess.run(
            [sys.executable, str(CHILD), str(raw / "imageclasslist.txt"), str(EXCLUSIONS)],
            check=True,
            capture_output=True,
            env=environment,
        )
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1], (
        "the ExDark membership came out different in two fresh processes, so the split a "
        "run trains and measures on depends on something outside its arguments"
    )
    produced = json.loads(outputs[0])
    kept, dropped = split_membership(
        raw / "imageclasslist.txt", {1: "train", 2: "val", 3: "test"}, Path("/"), str(EXCLUSIONS)
    )
    assert produced["members"] == [f"{name}\t{kept[name]}" for name in sorted(kept)]
    assert produced["sizes"] == count_splits(kept)
    assert produced["dropped"] == sorted(exclusion.image for exclusion in dropped)


def test_an_exclusion_list_that_is_not_a_list_is_refused(tmp_path: Path) -> None:
    """A wrong type is not an empty list.

    The guard reads ``not isinstance(entries, list) or not entries``, and no test passed it
    anything but a list, so mutation showed the type half of that check was never exercised:
    ``{"excluded": "2015_00001.jpg"}`` would have been iterated as characters.
    """
    path = tmp_path / "excluded.json"
    path.write_text(json.dumps({"excluded": "2015_00001.jpg"}), encoding="utf-8")
    with pytest.raises(ExclusionError, match="non-empty list"):
        load_exclusions(path)
