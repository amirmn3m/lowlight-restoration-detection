"""The duplicate scan: does it find the copies, and does it leave different frames alone.

The cases below are the ones the real dataset produced, in miniature: a byte-identical
copy, the same photo re-encoded at a lower quality, two different frames of the same
scene with identical dimensions and identical luma statistics, and the transitive case
of one picture under three names. A threshold that catches the first two and misses the
third is the one this module ships.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.data.duplicates import (
    DUPLICATE_THRESHOLD,
    VERIFY_SIMILARITY,
    candidate_pairs,
    DuplicateGroup,
    dhash,
    find_duplicates,
    hamming,
    hash_images,
    scan_duplicates,
    summarize,
)


def _scene(seed: int = 0, size: tuple[int, int] = (64, 96)) -> Image.Image:
    """A smooth, structured frame: a gradient with a few bright blobs.

    Structured rather than pure noise, because dHash on noise hashes the noise and two
    encodings of one noisy frame would not agree.
    """
    rng = np.random.default_rng(seed)
    height, width = size[1], size[0]
    ys, xs = np.mgrid[0:height, 0:width]
    canvas = 40.0 + 1.2 * xs + 0.8 * ys
    for _ in range(5):
        cx, cy = rng.integers(10, width - 10), rng.integers(10, height - 10)
        canvas += 60.0 * np.exp(-(((xs - cx) ** 2 + (ys - cy) ** 2) / 120.0))
    canvas += rng.normal(0.0, 1.0, canvas.shape)
    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))


def _save(image: Image.Image, path, quality: int | None = None):
    if quality is None:
        image.save(path)
    else:
        image.save(path, quality=quality)
    return path


def test_an_identical_copy_hashes_identically(tmp_path):
    image = _scene()
    first = _save(image, tmp_path / "2015_00001.png")
    second = _save(image, tmp_path / "2015_00002.png")
    assert hamming(dhash(first), dhash(second)) == 0
    groups = find_duplicates(hash_images([first, second]), threshold=DUPLICATE_THRESHOLD)
    assert len(groups) == 1
    assert groups[0].names == ("2015_00001.png", "2015_00002.png")


def test_the_same_photo_re_encoded_is_still_the_same_photo(tmp_path):
    """The pair that a cryptographic hash misses and this check has to catch."""
    image = _scene()
    high = _save(image, tmp_path / "2015_05191.jpg", quality=95)
    low = _save(image, tmp_path / "2015_05374.jpg", quality=40)
    distance = hamming(dhash(high), dhash(low))
    assert distance <= DUPLICATE_THRESHOLD, f"re-encoded copy hashed {distance} bits apart"
    groups = find_duplicates(hash_images([high, low]), threshold=DUPLICATE_THRESHOLD)
    assert len(groups) == 1


def test_different_frames_of_one_scene_are_not_a_duplicate(tmp_path):
    """Identical size, identical brightness, different picture: the false positive to avoid.

    ``2015_03854`` and ``2015_01214`` share dimensions, object count and every luma
    statistic in the data card, so a statistics-only rule groups them. Their hashes are
    27 bits apart, which is why the check hashes pixels.
    """
    first = _save(_scene(seed=1), tmp_path / "2015_03854.png")
    second = _save(_scene(seed=2), tmp_path / "2015_01214.png")
    assert hamming(dhash(first), dhash(second)) > DUPLICATE_THRESHOLD
    assert find_duplicates(hash_images([first, second]), threshold=DUPLICATE_THRESHOLD) == []


def test_a_duplicate_across_splits_is_flagged_and_a_copy_inside_one_is_not(tmp_path):
    image = _scene()
    inside = [
        _save(image, tmp_path / "train_a.png"),
        _save(image, tmp_path / "train_b.png"),
    ]
    across = [_save(image, tmp_path / "val_a.png")]
    hashes = hash_images(inside + across)
    splits = {
        "train_a.png": "train",
        "train_b.png": "train",
        "val_a.png": "val",
    }
    groups = find_duplicates(hashes, splits, threshold=DUPLICATE_THRESHOLD)
    assert len(groups) == 1
    group = groups[0]
    assert group.cross_split is True
    assert group.splits == ("train", "val")
    assert set(group.names) == {"train_a.png", "train_b.png", "val_a.png"}


def test_a_group_of_two_train_copies_does_not_count_as_crossing_a_split():
    hashes = {"a.png": 0, "b.png": 0}
    groups = find_duplicates(hashes, {"a.png": "train", "b.png": "train"}, threshold=0)
    assert len(groups) == 1
    assert groups[0].cross_split is False


def test_the_group_is_transitive_and_reports_its_widest_distance(tmp_path):
    """One picture under three names, where the ends are further apart than the threshold."""
    hashes = {"a.png": 0b0000, "b.png": 0b0011, "c.png": 0b1111}
    groups = find_duplicates(hashes, threshold=2)
    assert len(groups) == 1
    assert groups[0].names == ("a.png", "b.png", "c.png")
    assert groups[0].max_distance == 4


def test_a_threshold_of_zero_finds_only_exact_hashes():
    hashes = {"a.png": 0b0000, "b.png": 0b0001}
    assert find_duplicates(hashes, threshold=0) == []
    assert len(find_duplicates(hashes, threshold=1)) == 1


def test_a_negative_threshold_is_refused():
    with pytest.raises(ValueError):
        find_duplicates({"a.png": 0, "b.png": 0}, threshold=-1)


def test_one_image_is_not_a_duplicate_of_itself():
    assert find_duplicates({"a.png": 7}) == []


def test_a_mirrored_copy_is_not_claimed_as_a_duplicate(tmp_path):
    """The limitation, pinned so it cannot be read as a promise the check does not make."""
    image = _scene()
    original = _save(image, tmp_path / "original.png")
    mirrored = _save(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), tmp_path / "mirrored.png")
    assert hamming(dhash(original), dhash(mirrored)) > DUPLICATE_THRESHOLD


def test_the_summary_names_the_crossing_groups_and_the_threshold():
    groups = [
        DuplicateGroup(names=("a.png", "b.png"), splits=("train", "val"), max_distance=0),
        DuplicateGroup(names=("c.png", "d.png"), splits=("test",), max_distance=1),
    ]
    line = summarize(groups, 2)
    assert "2 duplicate group(s)" in line
    assert "1 cross a split boundary" in line
    assert "a.png" in line and "c.png" not in line


def _ramp(tmp_path, name: str, *, weight: float, size: tuple[int, int] = (96, 64)):
    """A ramp that rises along both axes, dominated by one of them.

    Both axes rise, so every comparison dHash makes is "greater" and the fingerprint
    is the same whatever the weights; the pictures are still different, because one
    is mostly a horizontal ramp and the other mostly a vertical one. That is the
    collision the near-black frames in ExDark produce: distance 0, different photos.
    """
    width, height = size
    ys, xs = np.mgrid[0:height, 0:width]
    values = 10.0 + 120.0 * (weight * xs / (width - 1) + (1.0 - weight) * ys / (height - 1))
    path = tmp_path / name
    Image.fromarray(values.astype(np.uint8)).save(path)
    return path


def test_a_hash_collision_between_two_dark_frames_is_not_a_duplicate(tmp_path):
    """The measured failure of hashes alone: distance 0, different pictures.

    Twelve of the 33 pairs at Hamming 0 in the real dataset are different
    photographs of near-black scenes. The scan has to reject them on pixels.
    """
    first = _ramp(tmp_path, "2015_00001.png", weight=0.9)
    second = _ramp(tmp_path, "2015_00002.png", weight=0.1)
    assert hamming(dhash(first), dhash(second)) <= DUPLICATE_THRESHOLD
    scan = scan_duplicates([first, second])
    assert scan.candidate_pairs == 1
    assert scan.confirmed_pairs == 0
    assert scan.groups == ()


def test_a_copy_is_confirmed_on_pixels_not_only_on_its_hash(tmp_path):
    image = _scene()
    first = _save(image, tmp_path / "2015_00003.png")
    second = _save(image, tmp_path / "2015_00004.jpg", quality=40)
    scan = scan_duplicates([first, second], {"2015_00003.png": "train", "2015_00004.jpg": "val"})
    assert scan.candidate_pairs >= 1
    assert scan.confirmed_pairs == 1
    assert len(scan.groups) == 1
    assert scan.crossing and scan.crossing[0].splits == ("train", "val")
    assert str(VERIFY_SIMILARITY) in scan.describe()


def test_the_candidate_threshold_nominates_copies_that_hash_more_than_two_bits_apart() -> None:
    """The measured miss, pinned at the level it lives: nomination, not pixels.

    Three pairs in the real dataset are one photograph at two resolutions, 4 and 5 bits
    apart, and all three cross a split boundary. With a candidate threshold of 2 the scan
    never looked at them and reported 7 crossing pairs where the pixels find 10. A
    synthetic fixture cannot reproduce that gap reliably (this module's own test scene
    hashes identically through rescaling and re-encoding), so the rule is pinned directly:
    a pair four bits apart is a candidate.
    """
    names = ["2015_00001.png", "2015_00002.png", "2015_00003.png"]
    values = np.array([0, 0b1111, 0b1111_1111], dtype=np.uint64)
    pairs = candidate_pairs(names, values, DUPLICATE_THRESHOLD)
    assert (0, 1) in pairs, "a pair four bits apart is no longer nominated"
    assert DUPLICATE_THRESHOLD >= 5, "the widest gap between two confirmed copies is five bits"
