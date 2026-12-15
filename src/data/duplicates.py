"""Images that are the same picture under two names, including across splits.

Why this exists. The split is only a held-out set if no frame in it is also a
frame in training. The name-level checks in :mod:`src.data.verify` cannot see the
case that breaks that: ExDark was collected from the web, and it ships the same
photo twice under different file names (``2015_07095.jpg`` in train is
``2015_04082.jpg`` in val, byte for byte). Nothing in the pipeline noticed, so a
validation frame could also be a training frame and the mAP would be optimistic
by however much those frames contribute.

Method, and why it is this one. A cryptographic hash only finds byte-identical
files, so it misses the same photo re-encoded at a different JPEG quality - which
is exactly the pair ``2015_05191.jpg`` / ``2015_05374.jpg`` in this dataset. The
check therefore uses a difference hash (dHash): the image is converted to
greyscale, resized to 9x8 pixels, and each row of 8 comparisons between
neighbouring pixels becomes one bit, giving a 64-bit fingerprint of the *layout of
light* in the frame. Two encodings of one photo hash within a couple of bits of
each other; two different photos of the same scene generally do not.

The threshold is a candidate rule, not a verdict. On this dataset a 64-bit hash is
not enough on its own to call two frames one picture: measured over the 7,363
ExDark images, even at distance 0 twelve of the 33 pairs are *different*
photographs, and a threshold tight enough to exclude those misses real copies -
three pairs the pixels confirm at 0.999 or better sit 4 and 5 bits apart. They are the
near-black frames, where every one of the 64 comparisons is noise and thousands of
distinct pictures collapse onto the same fingerprint. An earlier revision of this
module reported those collisions as duplicates: it claimed 13 groups and 5 crossing
a split boundary, where the verified answer is 22 pairs and 7.

So the hash only nominates candidates, and the threshold nominates generously.
:func:`scan_duplicates` confirms each candidate pair by comparing pixels: both
frames are reduced to a 64x64 greyscale thumbnail, each is centred and scaled to unit
norm, and the normalised correlation between them has to reach
:data:`VERIFY_SIMILARITY` (0.99). Measured on the real tree at that correlation, 26
pairs are one picture and 10 of them cross a split boundary; the widest hash gap
among them is 5 bits, which is why :data:`DUPLICATE_THRESHOLD` is 8 rather than 2. The hash does the cheap rejection of
the thousands of dark frames that resemble each other and nothing else; the pixels
decide.

:func:`find_duplicates` still groups on hashes alone, with the threshold as an
argument, so a stricter or looser run can be compared rather than believed. Every
caller reports the threshold and the similarity it used.

What this does not catch: a crop, a flip or a colour re-grade of the same frame
survives neither dHash nor this pixel comparison, and no threshold in this module
claims to. A group here is "the same picture", not "the same scene".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from src.imaging import open_image

__all__ = [
    "DUPLICATE_THRESHOLD",
    "VERIFY_SIMILARITY",
    "VERIFY_SIZE",
    "DuplicateGroup",
    "DuplicateScan",
    "candidate_pairs",
    "dhash",
    "find_duplicates",
    "hamming",
    "hash_images",
    "scan_duplicates",
    "similarity",
    "thumbnail",
]

#: Bits of a 64-bit dHash two frames may differ by and still be worth checking.
#: This nominates candidates; :data:`VERIFY_SIMILARITY` decides. Measured on the real
#: tree, the widest gap between two frames the pixels confirm as one picture is 5 bits
#: (``2015_01506`` / ``2015_01800.JPEG``, correlation 0.9993), so a threshold of 2 was
#: missing whole copies; 8 leaves a margin and costs only candidates, which the pixel
#: check then rejects.
DUPLICATE_THRESHOLD = 8

#: Side of the greyscale thumbnail two candidate frames are compared on.
VERIFY_SIZE = 64

#: Normalised correlation two candidates must reach to be called one picture.
#: Measured: every confirmed pair on the real dataset scores at least 0.9947, and
#: the best rejected candidate scores 0.9896.
VERIFY_SIMILARITY = 0.99

#: Side of the square hash. 8 gives 64 bits; the width is one more so that every
#: row yields exactly ``size`` comparisons.
HASH_SIZE = 8

#: How many hashes are compared against the whole set at once. 512 rows of 7,363
#: uint64 is 30 MB, which is small enough to stay in cache-friendly territory and
#: large enough that the Python loop runs 15 times instead of 7,363.
_CHUNK = 512


def dhash(path: str | Path, *, size: int = HASH_SIZE) -> int:
    """The difference hash of one image, as a 64-bit integer.

    Args:
        path: The image file. Decoded through :func:`src.imaging.open_image`, so a
            truncated file fails naming its own path.
        size: Side of the hash. The fingerprint is ``size * size`` bits.

    Returns:
        The hash, as an unsigned 64-bit integer when ``size`` is 8 (the default).

    Raises:
        ImageDecodeError: when the file cannot be decoded.
    """
    with open_image(path, mode="L") as image:
        grey = image.resize((size + 1, size), _resample())
    pixels = np.asarray(grey, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _resample():
    """PIL's bilinear filter, imported here so the module needs no PIL at import time."""
    from PIL import Image  # noqa: PLC0415 - PIL is already a dependency of the loader

    return Image.Resampling.BILINEAR


def hamming(left: int, right: int) -> int:
    """Number of differing bits between two hashes."""
    return int(left ^ right).bit_count()


def hash_images(paths: Iterable[Path]) -> dict[str, int]:
    """Hash every image, keyed by file name.

    The name is the key rather than the full path because two splits are two
    directories holding different files with the same kind of name, and a duplicate
    is reported by the names a reader can find in the dataset.
    """
    return {path.name: dhash(path) for path in paths}


def candidate_pairs(names: Sequence[str], values: np.ndarray, threshold: int) -> list[tuple[int, int]]:
    """Index pairs whose hashes are within ``threshold`` bits, ``left < right``.

    Split out of :func:`find_duplicates` because :func:`scan_duplicates` has to see
    the pairs before they are grouped: it verifies each one and only then unions the
    survivors.
    """
    pairs: list[tuple[int, int]] = []
    lookup = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)
    for start in range(0, len(names), _CHUNK):
        block = values[start : start + _CHUNK]
        differences = np.bitwise_xor(block[:, None], values[None, :])
        bit_counts = lookup[differences.view(np.uint8).reshape(len(block), len(names), 8)].sum(axis=2)
        rows, columns = np.where(bit_counts <= threshold)
        for row, column in zip(rows.tolist(), columns.tolist()):
            left, right = start + row, column
            if left < right:
                pairs.append((left, right))
    return pairs


def thumbnail(path: str | Path, *, size: int = VERIFY_SIZE) -> np.ndarray:
    """A grey thumbnail of one frame, centred and scaled to unit norm.

    Centring removes a global brightness shift and the unit norm removes a gain, so
    two encodings of one photo correlate at ~1 whatever their exposure; two
    different photographs of the same dark scene do not.
    """
    with open_image(path, mode="L") as image:
        grey = np.asarray(image.resize((size, size), _resample()), dtype=np.float64)
    grey = grey - grey.mean()
    norm = float(np.linalg.norm(grey))
    return grey / norm if norm > 1e-9 else grey


def similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Normalised correlation of two :func:`thumbnail` vectors, in ``[-1, 1]``."""
    return float(np.sum(left * right))


def find_duplicates(
    hashes: Mapping[str, int],
    splits: Mapping[str, str] | None = None,
    *,
    threshold: int = DUPLICATE_THRESHOLD,
    logger: logging.Logger | None = None,
) -> list[DuplicateGroup]:
    """Group images whose hashes are within ``threshold`` bits of each other.

    Transitive: if A is within the threshold of B and B of C, all three are one
    group even when A and C are further apart than the threshold. That is the
    honest reading of "the same picture under three names", and it is why a group
    reports the largest distance inside it rather than a single number.

    Args:
        hashes: File name -> hash.
        splits: File name -> split name, for the cross-split flag. Optional.
        threshold: Bits of 64 two hashes may differ by and still be grouped.
        logger: Optional logger for one line about the scan.

    Returns:
        Groups with more than one member, largest first, then by name.
    """
    if threshold < 0:
        raise ValueError(f"a Hamming threshold cannot be negative, got {threshold}")
    names = sorted(hashes)
    if len(names) < 2:
        return []
    values = np.array([hashes[name] for name in names], dtype=np.uint64)
    parent = np.arange(len(names))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    for left, right in candidate_pairs(names, values, threshold):
        union(left, right)

    members: dict[int, list[int]] = {}
    for index in range(len(names)):
        members.setdefault(find(index), []).append(index)

    groups: list[DuplicateGroup] = []
    for indices in members.values():
        if len(indices) < 2:
            continue
        group_names = [names[index] for index in indices]
        distance = 0
        for position, left in enumerate(indices):
            for right in indices[position + 1 :]:
                distance = max(distance, hamming(int(values[left]), int(values[right])))
        groups.append(
            DuplicateGroup(
                names=tuple(sorted(group_names)),
                splits=tuple(
                    sorted({splits[name] for name in group_names}) if splits else ()
                ),
                max_distance=distance,
            )
        )
    groups.sort(key=lambda group: (-group.max_distance, -len(group.names), group.names))
    if logger is not None:
        logger.info(
            "duplicates: %d image(s) hashed, %d group(s) at Hamming <= %d, %d crossing a split",
            len(names),
            len(groups),
            threshold,
            sum(1 for group in groups if group.cross_split),
        )
    return groups


@dataclass(frozen=True)
class DuplicateGroup:
    """One picture under several names."""

    names: tuple[str, ...]
    splits: tuple[str, ...] = ()
    max_distance: int = 0

    @property
    def cross_split(self) -> bool:
        """Whether the names of this group live in more than one split."""
        return len(self.splits) > 1

    def describe(self) -> str:
        """One line, naming every member and the split it sits in."""
        if self.splits:
            return (
                f"{', '.join(self.names)} ({'/'.join(self.splits)}), "
                f"{self.max_distance} bit(s) apart"
            )
        return f"{', '.join(self.names)}, {self.max_distance} bit(s) apart"

    def as_dict(self) -> dict[str, object]:
        return {
            "names": list(self.names),
            "splits": list(self.splits),
            "max_distance": self.max_distance,
            "cross_split": self.cross_split,
        }


def summarize(groups: Sequence[DuplicateGroup], threshold: int) -> str:
    """The sentence a verification report carries for these groups."""
    crossing = [group for group in groups if group.cross_split]
    detail = (
        f"{len(groups)} duplicate group(s) at Hamming <= {threshold} bit(s) of 64; "
        f"{len(crossing)} cross a split boundary"
    )
    if crossing:
        detail += ": " + "; ".join(group.describe() for group in crossing[:6])
    return detail


@dataclass(frozen=True)
class DuplicateScan:
    """What one run of :func:`scan_duplicates` found, with the numbers it used."""

    groups: tuple[DuplicateGroup, ...]
    threshold: int
    min_similarity: float
    candidate_pairs: int
    confirmed_pairs: int

    @property
    def crossing(self) -> list[DuplicateGroup]:
        """Groups whose members do not all live in one split."""
        return [group for group in self.groups if group.cross_split]

    @property
    def rejected_pairs(self) -> int:
        """Candidates the hash nominated and the pixels did not support."""
        return self.candidate_pairs - self.confirmed_pairs

    def describe(self) -> str:
        """The sentence a verification report carries: method, numbers, and the pairs."""
        detail = (
            f"{self.confirmed_pairs} duplicate pair(s) confirmed out of "
            f"{self.candidate_pairs} candidate(s) within Hamming <= {self.threshold} of 64 bits "
            f"and normalised pixel correlation >= {self.min_similarity}; "
            f"{len(self.crossing)} cross a split boundary"
        )
        if self.crossing:
            detail += ": " + "; ".join(group.describe() for group in self.crossing)
        return detail


def scan_duplicates(
    paths: Sequence[Path],
    splits: Mapping[str, str] | None = None,
    *,
    threshold: int = DUPLICATE_THRESHOLD,
    min_similarity: float = VERIFY_SIMILARITY,
    logger: logging.Logger | None = None,
) -> DuplicateScan:
    """Hash every frame, nominate near-hash pairs, then confirm each one on pixels.

    This is the check the pipeline runs. :func:`find_duplicates` alone is not enough
    on this dataset: near-black frames collide in a 64-bit hash, so twelve of the 33
    pairs at Hamming 0 are different photographs. A pair is only kept here when the
    pixels agree as well.

    Args:
        paths: Image files to scan.
        splits: File name -> split name, for the cross-split flag. Optional.
        threshold: Hamming distance that nominates a candidate pair.
        min_similarity: Normalised correlation two candidates must reach.
        logger: Optional logger for one line about the scan.

    Returns:
        The scan, carrying the groups and the numbers it was run with.
    """
    if min_similarity <= -1.0 or min_similarity > 1.0:
        raise ValueError(f"a correlation threshold must be in (-1, 1], got {min_similarity}")
    hashes = hash_images(paths)
    names = sorted(hashes)
    by_name = {path.name: path for path in paths}
    if len(names) < 2:
        return DuplicateScan((), threshold, min_similarity, 0, 0)

    values = np.array([hashes[name] for name in names], dtype=np.uint64)
    pairs = candidate_pairs(names, values, threshold)

    thumbnails: dict[str, np.ndarray] = {}

    def thumb(name: str) -> np.ndarray:
        if name not in thumbnails:
            thumbnails[name] = thumbnail(by_name[name])
        return thumbnails[name]

    parent = list(range(len(names)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    confirmed = 0
    for left, right in pairs:
        left_name, right_name = names[left], names[right]
        if similarity(thumb(left_name), thumb(right_name)) < min_similarity:
            continue
        confirmed += 1
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    members: dict[int, list[int]] = {}
    for index in range(len(names)):
        members.setdefault(find(index), []).append(index)

    groups: list[DuplicateGroup] = []
    for indices in members.values():
        if len(indices) < 2:
            continue
        group_names = [names[index] for index in indices]
        distance = 0
        for position, left in enumerate(indices):
            for right in indices[position + 1 :]:
                distance = max(distance, hamming(int(values[left]), int(values[right])))
        groups.append(
            DuplicateGroup(
                names=tuple(sorted(group_names)),
                splits=tuple(sorted({splits[name] for name in group_names}) if splits else ()),
                max_distance=distance,
            )
        )
    groups.sort(key=lambda group: (-len(group.names), group.names))
    scan = DuplicateScan(
        groups=tuple(groups),
        threshold=threshold,
        min_similarity=min_similarity,
        candidate_pairs=len(pairs),
        confirmed_pairs=confirmed,
    )
    if logger is not None:
        logger.info(
            "duplicates: %d image(s) hashed, %d candidate pair(s) within %d bit(s), "
            "%d confirmed at correlation >= %.2f, %d group(s), %d crossing a split",
            len(names),
            len(pairs),
            threshold,
            confirmed,
            min_similarity,
            len(groups),
            len(scan.crossing),
        )
    return scan
