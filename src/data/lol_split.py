"""The train / validation split of the 485 LOL pairs, and why it exists.

LOL ships 485 pairs for training and 15 for testing. Using the 15 test frames to
choose the best epoch - which is what `val_split: eval15` did - is model
selection on the test set: the number reported afterwards would be the best of
many looks at the same 15 frames, not an estimate of how the model does on frames
it has never seen. A viva examiner finds that in one question.

So the 485 are split once, deterministically:

* **440 train** - what the generator sees.
* **45 validation** - what early-stopping-style decisions and the best-checkpoint
  record look at. Never trained on.
* **eval15** - untouched during training. Scored exactly once per trained model,
  by ``scripts/evaluate_stage2.py``, and that is the test number.

The split is a function of the sorted stem list and a seed, so it is identical on
every machine and in every clone; ``configs/lol_split_440_45.json`` records the
result for the standard release so a reader can check it without running
anything. If the data on disk is not the standard release, the file no longer
matches and the split is regenerated deterministically with a warning - the
result is still the same function of the same names, so no two machines can
disagree.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

__all__ = [
    "LolSplit",
    "SPLIT_SEED",
    "VAL_COUNT",
    "build_split",
    "describe_split",
    "load_split_file",
    "check_split_document",
    "resolve_split",
    "write_split_file",
]

#: Seed of the shuffle that assigns validation pairs. Not a training seed: it is
#: fixed so the split can never move, whatever a run's seed is.
SPLIT_SEED = 20261212

#: Validation pairs taken out of the 485. About 9 percent, which keeps 45 frames
#: for a metric whose spread on 15 frames would be dominated by which 15 they are.
VAL_COUNT = 45


@dataclass(frozen=True)
class LolSplit:
    """The two halves of the training pairs, and where they came from."""

    train: tuple[str, ...]
    val: tuple[str, ...]
    seed: int = SPLIT_SEED
    source: str = "generated"

    @property
    def counts(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val)}

    def fingerprint(self) -> str:
        """SHA-256 of the sorted lists, so two splits can be compared in one line."""
        payload = json.dumps({"train": sorted(self.train), "val": sorted(self.val)}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_split(
    stems: Sequence[str],
    *,
    val_count: int = VAL_COUNT,
    seed: int = SPLIT_SEED,
) -> LolSplit:
    """Split a set of stems into train and validation, deterministically.

    The shuffle is seeded by ``seed`` alone (not by a run's seed), and it is done
    over the sorted stems, so the split does not depend on the order the file
    system happened to return.

    Args:
        stems: Every available stem, in any order.
        val_count: How many to hold out for validation.
        seed: Seed of the shuffle.

    Returns:
        The split, with both halves sorted.

    Raises:
        ValueError: when there are not enough stems to hold out ``val_count``
            while leaving at least one for training.
    """
    import random

    unique = sorted(set(stems))
    if val_count < 1:
        raise ValueError(f"val_count must be at least 1, got {val_count}")
    if len(unique) - val_count < 1:
        raise ValueError(
            f"cannot hold out {val_count} of {len(unique)} pairs and still have a training set"
        )
    shuffled = list(unique)
    random.Random(seed).shuffle(shuffled)
    validation = sorted(shuffled[:val_count])
    training = sorted(shuffled[val_count:])
    return LolSplit(train=tuple(training), val=tuple(validation), seed=seed)


def write_split_file(path: Path, split: LolSplit, *, notes: str = "") -> Path:
    """Write the split as JSON, with the counts and a fingerprint a reader can check."""
    payload = {
        "generated_by": "scripts/make_lol_split.py",
        "source_split": "our485",
        "seed": split.seed,
        "counts": split.counts,
        "fingerprint": split.fingerprint(),
        "notes": notes
        or (
            "The 485 LOL training pairs split once into 440 train / 45 validation. "
            "eval15 is the test set and is not in this file on purpose."
        ),
        "train": list(split.train),
        "val": list(split.val),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_split_file(path: Path) -> dict:
    """Read a split file and check its shape before anything trusts it."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("train", "val"):
        if not isinstance(document.get(key), list) or not document[key]:
            raise ValueError(f"{path}: {key!r} must be a non-empty list of stems")
    overlap = set(document["train"]) & set(document["val"])
    if overlap:
        raise ValueError(
            f"{path}: {len(overlap)} stem(s) are in both halves, for example {sorted(overlap)[:5]}"
        )
    return document


def check_split_document(
    document: dict, stems: Sequence[str], *, val_count: int = VAL_COUNT, seed: int = SPLIT_SEED
) -> list[str]:
    """Problems with a committed split, found by recomputing it, not by comparing unions.

    A pair swapped between train and val leaves the union of stems unchanged, so the
    union is not a check. This rebuilds the split from the stems and the seed, compares
    the actual assignment, and recomputes the fingerprint from the recorded lists
    rather than trusting the one written beside them. An empty list means it matches.
    """
    problems: list[str] = []
    expected = build_split(sorted(set(stems)), val_count=val_count, seed=seed)
    if set(document["train"]) | set(document["val"]) != set(stems):
        problems.append("the recorded stems are not the stems on disk")
    if sorted(document["val"]) != list(expected.val):
        moved = sorted(set(document["val"]) ^ set(expected.val))
        problems.append(
            f"the validation half differs from the split recomputed from seed {seed}: "
            f"{len(moved)} stem(s) disagree, for example {moved[:3]}"
        )
    computed = LolSplit(train=tuple(document["train"]), val=tuple(document["val"])).fingerprint()
    if document.get("fingerprint") != computed:
        problems.append(
            f"the recorded fingerprint {str(document.get('fingerprint'))[:12]} is not the "
            f"fingerprint of the recorded lists {computed[:12]}"
        )
    return problems


def resolve_split(
    stems: Sequence[str],
    *,
    split_file: Path | None,
    val_count: int = VAL_COUNT,
    seed: int = SPLIT_SEED,
) -> tuple[LolSplit, str]:
    """The split for the data on disk, preferring the committed file when it fits.

    A committed file is trusted only after it is checked, not because its union of
    stems happens to match the disk: a pair moved from train to validation leaves the
    union unchanged, so the union is not a check. :func:`check_split_document`
    recomputes the validation half from the file's own seed and re-derives the
    fingerprint from the recorded lists, and a file that fails it raises rather than
    being trained on. The check lives here so every caller gets it, the trainer
    included; preflight runs it too, earlier and with a friendlier message.

    Args:
        stems: Every stem available in the training split on disk.
        split_file: The committed file, or ``None`` to generate.
        val_count: Used when the split has to be generated, and when the file records
            no count of its own.
        seed: Used when the split has to be generated, and when the file records no
            seed of its own.

    Returns:
        ``(split, source)`` where ``source`` says which of the two paths was
        taken: ``"file"`` or ``"generated"``.

    Raises:
        ValueError: when the committed file describes this data but is not the split
            its own seed produces, or its fingerprint is not the fingerprint of its
            own lists. Regenerate it with ``scripts/make_lol_split.py``.
    """
    available = set(stems)
    if split_file is not None and Path(split_file).is_file():
        document = load_split_file(Path(split_file))
        recorded = set(document["train"]) | set(document["val"])
        if recorded == available:
            problems = check_split_document(
                document,
                sorted(available),
                val_count=int((document.get("counts") or {}).get("val", val_count)),
                seed=int(document.get("seed", seed)),
            )
            if problems:
                raise ValueError(
                    f"{split_file} describes this data but is not a split of it: "
                    + "; ".join(problems)
                    + ". Regenerate it with scripts/make_lol_split.py before training: a "
                    "file edited by hand keeps the union of stems while moving pairs "
                    "between train and validation, which no other check would notice."
                )
            return (
                LolSplit(
                    train=tuple(sorted(document["train"])),
                    val=tuple(sorted(document["val"])),
                    seed=int(document.get("seed", seed)),
                    source="file",
                ),
                "file",
            )
        # The file describes a different set of frames: regenerate rather than
        # train on a split that does not match the data. Deterministic, so every
        # machine that sees the same stems gets the same halves.
        return build_split(sorted(available), val_count=val_count, seed=seed), "generated"
    return build_split(sorted(available), val_count=val_count, seed=seed), "generated"


def describe_split(split: LolSplit, source: str) -> dict:
    """The split as it goes into the run's results and log."""
    return {
        "counts": split.counts,
        "seed": split.seed,
        "source": source,
        "fingerprint": split.fingerprint(),
    }
