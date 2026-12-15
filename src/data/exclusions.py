"""The ExDark frames taken out of a split because they duplicate a frame in another.

Ten pairs of ExDark images are the same photograph filed under two names, and the
official split put the two copies in different splits. The scan in
``src/data/duplicates.py`` confirms a pair on pixels, and ``DEFECTS.md`` D56 records
what was done about it: the copy in the less-protected split leaves its split, the
other copy stays.

The list is a committed file (``configs/exdark_excluded_images.json``), applied by
the converter, the verifier and the data card. Editing the downloaded
``imageclasslist.txt`` instead would put the change outside version control: the
next download would silently undo it, and no diff would say what had been dropped.

What an exclusion is not:

* It is not a deletion. The image stays in the raw tree and in every count of the
  download; it only stops being a member of the split it was assigned to.
* It is not a filter on the whole dataset. Each entry names one image and the split
  it leaves, and the entry is refused if the official list puts that image in a
  different split - which is how a wrong side of a duplicate pair gets caught
  instead of quietly deleting a training frame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

if TYPE_CHECKING:
    from src.config import Config

__all__ = [
    "Exclusion",
    "ExclusionError",
    "apply_exclusions",
    "configured_split_sizes",
    "count_splits",
    "describe_exclusions",
    "load_configured_exclusions",
    "load_exclusions",
    "split_frame_stems",
    "split_membership",
]

#: Splits an exclusion may name.
SPLITS: tuple[str, ...] = ("train", "val", "test")


class ExclusionError(ValueError):
    """The exclusion list cannot be trusted, so nothing may be dropped with it."""


@dataclass(frozen=True)
class Exclusion:
    """One image leaving one split, and the copy that stays."""

    image: str
    split: str
    duplicate_of: str
    duplicate_split: str

    def describe(self) -> dict[str, str]:
        return {
            "image": self.image,
            "split": self.split,
            "duplicate_of": self.duplicate_of,
            "duplicate_split": self.duplicate_split,
        }


def load_exclusions(path: Path) -> tuple[Exclusion, ...]:
    """Read the committed exclusion list.

    Args:
        path: The JSON file. A missing file is an error rather than an empty list:
            silently excluding nothing would report the split as clean.

    Raises:
        ExclusionError: when the file is missing, malformed, names an unknown split,
            lists the same image twice, or keeps and drops the same image.
    """
    path = Path(path)
    if not path.is_file():
        raise ExclusionError(f"the exclusion list {path} does not exist")
    document = json.loads(path.read_text(encoding="utf-8"))
    entries = document.get("excluded")
    if not isinstance(entries, list) or not entries:
        raise ExclusionError(f"{path}: 'excluded' must be a non-empty list")
    exclusions: list[Exclusion] = []
    problems: list[str] = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            problems.append(f"entry {index}: not an object")
            continue
        try:
            exclusion = Exclusion(
                image=str(entry["image"]),
                split=str(entry["split"]),
                duplicate_of=str(entry["duplicate_of"]),
                duplicate_split=str(entry["duplicate_split"]),
            )
        except KeyError as exc:
            problems.append(f"entry {index}: missing {exc.args[0]!r}")
            continue
        for field in ("split", "duplicate_split"):
            if getattr(exclusion, field) not in SPLITS:
                problems.append(
                    f"entry {index}: {field} {getattr(exclusion, field)!r} is not one of {SPLITS}"
                )
        if exclusion.split == exclusion.duplicate_split:
            problems.append(
                f"entry {index}: {exclusion.image} and its copy are both in "
                f"{exclusion.split!r}, so the pair does not cross a split"
            )
        exclusions.append(exclusion)
    if problems:
        raise ExclusionError(f"{path} cannot be used:\n  " + "\n  ".join(problems))

    images = [exclusion.image for exclusion in exclusions]
    repeated = sorted({name for name in images if images.count(name) > 1})
    if repeated:
        raise ExclusionError(f"{path}: {repeated[:5]} listed more than once")
    kept = {exclusion.duplicate_of for exclusion in exclusions}
    both = sorted(set(images) & kept)
    if both:
        raise ExclusionError(
            f"{path}: {both[:5]} is dropped in one entry and kept in another, so the pair "
            "would lose both copies or neither"
        )
    return tuple(exclusions)


def load_configured_exclusions(project_root: Path, configured: str) -> tuple[Exclusion, ...]:
    """The exclusions a configuration names, resolved against the project root.

    An empty configured path means the project runs with no exclusions, which is a
    deliberate choice and not a default: every configuration in this repository names
    the committed list.
    """
    if not configured:
        return ()
    return load_exclusions(Path(project_root) / configured)


def apply_exclusions(
    classlist: Mapping[str, str], exclusions: Sequence[Exclusion]
) -> tuple[dict[str, str], list[Exclusion]]:
    """Return the membership with the excluded images removed, and what was dropped.

    The official list decides which split an image is in, and the exclusion has to
    agree with it. A disagreement is refused rather than resolved: dropping the image
    from the split the file claims would remove a frame the official split keeps,
    which is how the reversed side of a duplicate pair used to be deleted.

    Args:
        classlist: Official file name -> split name.
        exclusions: The committed exclusions.

    Returns:
        ``(kept, dropped)``: the membership without the dropped images, and the
        exclusions that were applied.

    Raises:
        ExclusionError: when an excluded image is not in the list, is in another
            split than the entry claims, or when the copy that should stay is gone.
    """
    kept = dict(classlist)
    dropped: list[Exclusion] = []
    problems: list[str] = []
    for exclusion in exclusions:
        actual = classlist.get(exclusion.image)
        if actual is None:
            problems.append(f"{exclusion.image} is not in the official split list")
            continue
        if actual != exclusion.split:
            problems.append(
                f"{exclusion.image} is in {actual!r} in the official list, not "
                f"{exclusion.split!r} as the exclusion says"
            )
            continue
        if exclusion.duplicate_of not in classlist:
            problems.append(
                f"{exclusion.image} is dropped as a copy of {exclusion.duplicate_of}, "
                "which is not in the official split list either"
            )
            continue
        kept.pop(exclusion.image, None)
        dropped.append(exclusion)
    if problems:
        raise ExclusionError(
            "the exclusion list does not match the official split list:\n  "
            + "\n  ".join(problems)
        )
    return kept, dropped


def count_splits(membership: Mapping[str, str]) -> dict[str, int]:
    """How many frames each split holds in this membership.

    The count every caller needs when it asks "how many frames does a run on this split
    measure". It is here rather than in each caller because the answer has to be the
    same one: the verifier compares these numbers with the published totals, and a
    check that expects a different number fails a correct run.

    Args:
        membership: File name -> split name, exclusions already applied.

    Returns:
        Frames per split, every split present even when it is empty.
    """
    sizes = {split: 0 for split in SPLITS}
    for split in membership.values():
        sizes[split] += 1
    return sizes


def split_membership(
    classlist_path: Path,
    split_map: Mapping[int, str],
    project_root: Path,
    exclusions_file: str,
) -> tuple[dict[str, str], list[Exclusion]]:
    """The official split, read and then narrowed by the committed exclusions.

    One function for the converter, the verifier and the data card, so the three
    cannot disagree about which frames are in which split: every count downstream of
    this call is a count of the membership a training run would see.
    """
    from src.data.exdark_to_yolo import load_classlist

    classlist = load_classlist(Path(classlist_path), split_map)
    return apply_exclusions(classlist, load_configured_exclusions(project_root, exclusions_file))


def split_frame_stems(
    classlist_path: Path,
    split_map: Mapping[int, str],
    project_root: Path,
    exclusions_file: str,
) -> dict[str, set[str]]:
    """The frame names each split holds, exclusions applied, for callers that walk a tree.

    :func:`split_membership` keys by file name, which is what a reader of
    ``imageclasslist.txt`` has. A caller counting a converted tree has a path, and its
    ``stem`` is the name without the extension the converter may have written. Both are
    the same frame, so the comparison belongs here rather than in each walker.

    Args:
        classlist_path: ``imageclasslist.txt`` from the dataset repository.
        split_map: Split column value -> split name.
        project_root: Project root the exclusion list is resolved against.
        exclusions_file: Committed exclusion list, relative to the project root.

    Returns:
        Split name -> the set of frame stems in it.
    """
    membership, _ = split_membership(classlist_path, split_map, project_root, exclusions_file)
    stems: dict[str, set[str]] = {split: set() for split in SPLITS}
    for file_name, split in membership.items():
        stems.setdefault(split, set()).add(Path(file_name).stem)
    return stems


def configured_split_sizes(cfg: "Config") -> dict[str, int]:
    """The frames each split holds for this configuration, exclusions applied.

    The membership a run measures, counted: it reads the official split list and the
    committed exclusions exactly as the converter, the verifier and the data card do,
    so a check built on it cannot be left behind by a new exclusion. It is *not*
    ``data.exdark.expected.test_images``: that is the download's total before the
    exclusions, and no run measures that many frames. A check that expected the
    download's total failed every correct pass over the split, which is what happened
    to the notebook's baseline check after the ten duplicate frames left theirs.

    Args:
        cfg: Effective configuration, for the raw root, the split map and the
            exclusion list.

    Returns:
        Frames per split, every split present even when it is empty.
    """
    exdark = cfg.data.exdark
    kept, _ = split_membership(
        Path(cfg.paths.exdark_raw) / exdark.classlist_filename,
        cfg.data.split_map,
        cfg.project_root,
        exdark.exclusions_file,
    )
    return count_splits(kept)


def describe_exclusions(exclusions: Sequence[Exclusion]) -> dict[str, object]:
    """What a run summary or a verification file records about the exclusions."""
    per_split: dict[str, int] = {split: 0 for split in SPLITS}
    for exclusion in exclusions:
        per_split[exclusion.split] += 1
    return {
        "count": len(exclusions),
        "per_split": per_split,
        "images": [exclusion.describe() for exclusion in exclusions],
    }
