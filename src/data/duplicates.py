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

The threshold is a number, not a verdict. :data:`DUPLICATE_THRESHOLD` is 2 of 64
bits, which is what this dataset was measured at: 12 byte-identical groups hash at
distance 0, the one re-encoded pair hashes at distance 0 as well, and a pair that
shares dimensions, object count and every luma statistic (``2015_03854`` /
``2015_01214``, which a statistic-only rule flags) hashes 27 bits apart, so it is
correctly not a duplicate. :func:`find_duplicates` takes the threshold as an
argument and every caller reports the value it used, so a stricter or looser run
can be compared rather than believed.

What this does not catch: a crop, a flip or a colour re-grade of the same frame
survives neither dHash nor a pixel comparison, and no threshold in this module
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
    "DuplicateGroup",
    "dhash",
    "find_duplicates",
    "hamming",
    "hash_images",
]

#: Bits of a 64-bit dHash two frames may differ by and still count as one picture.
DUPLICATE_THRESHOLD = 2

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

    return Image.BILINEAR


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

    lookup = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)
    for start in range(0, len(names), _CHUNK):
        block = values[start : start + _CHUNK]
        differences = np.bitwise_xor(block[:, None], values[None, :])
        bit_counts = lookup[differences.view(np.uint8).reshape(len(block), len(names), 8)].sum(axis=2)
        rows, columns = np.where(bit_counts <= threshold)
        for row, column in zip(rows.tolist(), columns.tolist()):
            left, right = start + row, column
            if left < right:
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
