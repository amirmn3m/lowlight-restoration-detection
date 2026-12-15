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
anything.

The seed lives in the configuration (``stage2.restoration.data.split_seed``) and
is recorded in every run summary, and this module keeps no seed of its own: a
second copy of the number is a second place for it to move.

A run never regenerates the split. When a split file is configured it is read,
and a file that is missing, or that describes a different set of pairs than the
data on disk, stops the run with the command that rewrites it. Regenerating
quietly would train a run on pairs nobody recorded, and a resume would then
continue a run on frames its earlier epochs never saw.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from src.logging_utils import write_json

__all__ = [
    "LolSplit",
    "VAL_COUNT",
    "build_split",
    "describe_split",
    "load_split_file",
    "check_split_document",
    "resolve_split",
    "write_split_file",
]

#: Validation pairs taken out of the 485 when the split has to be generated. The
#: configured ``stage2.restoration.data.val_count`` is what a run actually uses; this
#: is the documented default for callers that hold no configuration. About 9 percent, which keeps 45 frames
#: for a metric whose spread on 15 frames would be dominated by which 15 they are.
VAL_COUNT = 45


@dataclass(frozen=True)
class LolSplit:
    """The two halves of the training pairs, and where they came from."""

    train: tuple[str, ...]
    val: tuple[str, ...]
    #: The split seed the halves were drawn with, from the configuration.
    seed: int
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
    seed: int,
    val_count: int = VAL_COUNT,
) -> LolSplit:
    """Split a set of stems into train and validation, deterministically.

    The shuffle is seeded by ``seed`` alone (not by a run's seed), and it is done
    over the sorted stems, so the split does not depend on the order the file
    system happened to return.

    Args:
        stems: Every available stem, in any order.
        seed: Seed of the shuffle, from ``stage2.restoration.data.split_seed``.
        val_count: How many to hold out for validation.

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
    write_json(path, payload)
    return path


def load_split_file(path: Path) -> dict:
    """Read a split file and check its shape before anything trusts it."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path} cannot be read as JSON ({exc}). A file like this is an interrupted write: "
            "delete it and rewrite it with `python scripts/make_lol_split.py`."
        ) from exc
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
    document: dict, stems: Sequence[str], *, seed: int, val_count: int = VAL_COUNT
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
    computed = LolSplit(
        train=tuple(document["train"]), val=tuple(document["val"]), seed=seed
    ).fingerprint()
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
    seed: int,
    val_count: int = VAL_COUNT,
) -> tuple[LolSplit, str]:
    """The split for the data on disk: the committed file when one is configured.

    A committed file is trusted only after it is checked, not because its union of
    stems happens to match the disk: a pair moved from train to validation leaves the
    union unchanged, so the union is not a check. :func:`check_split_document`
    recomputes the validation half from the file's own seed and re-derives the
    fingerprint from the recorded lists, and a file that fails it raises rather than
    being trained on. The check lives here so every caller gets it, the trainer
    included; preflight runs it too, earlier and with a friendlier message.

    Nothing here regenerates a configured file. ``split_file=None`` is the explicit
    way to ask for a generated split (a synthetic tree, a smoke run); a configured
    file that is missing, or that lists different pairs than the disk, raises and
    names ``scripts/make_lol_split.py``, which is the one command that rewrites it.

    Args:
        stems: Every stem available in the training split on disk.
        split_file: The committed file, or ``None`` to generate the split instead.
        seed: Seed of the shuffle, from ``stage2.restoration.data.split_seed``.
        val_count: Used when the split has to be generated, and when the file records
            no count of its own.

    Returns:
        ``(split, source)`` where ``source`` says which of the two paths was
        taken: ``"file"`` or ``"generated"``.

    Raises:
        ValueError: when the configured file is missing, lists different pairs than
            the disk, is not the split its own seed produces, or records a
            fingerprint that is not the fingerprint of its own lists. Regenerate it
            with ``scripts/make_lol_split.py``.
    """
    available = set(stems)
    if split_file is None:
        return build_split(sorted(available), seed=seed, val_count=val_count), "generated"

    path = Path(split_file)
    if not path.is_file():
        raise ValueError(
            f"the configured split file {path} does not exist. This run will not invent a "
            "split in its place: a generated split is in no file, so nothing records which "
            "pairs were held out. Run scripts/make_lol_split.py to write it, or set "
            "stage2.restoration.data.split_file empty to generate the split on purpose."
        )
    document = load_split_file(path)
    recorded = set(document["train"]) | set(document["val"])
    if recorded != available:
        on_disk = sorted(available - recorded)
        in_file = sorted(recorded - available)
        raise ValueError(
            f"{path} lists {len(recorded)} pair(s), and the data on disk holds {len(available)}: "
            f"{len(on_disk)} pair(s) on disk are not in it (for example {on_disk[:3]}), and "
            f"{len(in_file)} pair(s) in it are not on disk (for example {in_file[:3]}). "
            "This run will not regenerate the file: a rewritten split changes which frames "
            "a run trains on and which frames chose its best epoch, and a resume would then "
            "continue on pairs the earlier epochs never saw. Run scripts/make_lol_split.py "
            "to rewrite it deliberately, and treat the runs made against the old split as "
            "belonging to that split."
        )
    problems = check_split_document(
        document,
        sorted(available),
        seed=int(document.get("seed", seed)),
        val_count=int((document.get("counts") or {}).get("val", val_count)),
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


def describe_split(split: LolSplit, source: str) -> dict:
    """The split as it goes into the run's results and log."""
    return {
        "counts": split.counts,
        "seed": split.seed,
        "source": source,
        "fingerprint": split.fingerprint(),
    }
