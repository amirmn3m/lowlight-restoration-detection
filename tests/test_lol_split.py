"""The 440 / 45 split: deterministic, disjoint, and never the test set.

The split is the thing that keeps the reported number honest, so it is tested as
a property rather than as a snapshot: the same stems always give the same halves,
the halves never overlap, and the test split is not in either of them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.lol_split import (
    SPLIT_SEED,
    VAL_COUNT,
    build_split,
    load_split_file,
    resolve_split,
    write_split_file,
)


def _stems(count: int = 485) -> list[str]:
    return [str(index) for index in range(1, count + 1)]


def test_the_split_is_440_train_and_45_validation() -> None:
    split = build_split(_stems())
    assert split.counts == {"train": 440, "val": 45}
    assert VAL_COUNT == 45
    assert not set(split.train) & set(split.val)
    assert set(split.train) | set(split.val) == set(_stems())


def test_the_split_is_the_same_every_time_and_does_not_depend_on_input_order() -> None:
    first = build_split(_stems())
    second = build_split(list(reversed(_stems())))
    assert first.train == second.train
    assert first.val == second.val
    assert first.fingerprint() == second.fingerprint()


def test_a_different_seed_gives_a_different_split() -> None:
    default = build_split(_stems())
    other = build_split(_stems(), seed=SPLIT_SEED + 1)
    assert default.val != other.val


def test_the_split_file_records_counts_and_fingerprint(tmp_path: Path) -> None:
    split = build_split(_stems())
    path = write_split_file(tmp_path / "split.json", split)
    document = load_split_file(path)
    assert document["counts"] == {"train": 440, "val": 45}
    assert document["fingerprint"] == split.fingerprint()
    assert document["seed"] == SPLIT_SEED
    assert len(document["train"]) == 440
    # The file covers the 485 training pairs and nothing else: eval15 is the test
    # set and is deliberately absent from both lists.
    assert set(document["train"]) | set(document["val"]) == set(_stems())


def test_a_split_file_that_overlaps_itself_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"train": ["1", "2"], "val": ["2"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="both halves"):
        load_split_file(path)


def test_the_committed_file_is_the_split_the_script_produces_from_its_own_stems() -> None:
    """The committed file is a record of the real download, so it is checked as one.

    The real LOL release is not numbered 1..485 - its 485 training pairs use the
    numbers the dataset happens to have, which is exactly why the split is a file
    rather than a formula. What can be asserted without the data is that the file
    is self-consistent: 440 / 45, disjoint, and exactly the split the generator
    produces from the stems it records.
    """
    path = Path(__file__).resolve().parents[1] / "configs" / "lol_split_440_45.json"
    document = load_split_file(path)
    assert document["counts"] == {"train": 440, "val": 45}
    assert not set(document["train"]) & set(document["val"])
    recorded = sorted(document["train"]) + sorted(document["val"])
    regenerated = build_split(recorded, val_count=45, seed=document["seed"])
    assert list(regenerated.train) == sorted(document["train"])
    assert list(regenerated.val) == sorted(document["val"])
    assert document["fingerprint"] == regenerated.fingerprint()


def test_the_committed_file_is_preferred_when_it_fits(tmp_path: Path) -> None:
    split = build_split(_stems())
    path = write_split_file(tmp_path / "split.json", split)
    resolved, source = resolve_split(_stems(), split_file=path)
    assert source == "file"
    assert resolved.train == split.train


def test_a_split_file_for_other_data_is_regenerated_not_trusted(tmp_path: Path) -> None:
    path = write_split_file(tmp_path / "split.json", build_split(_stems()))
    resolved, source = resolve_split(["1", "2", "3", "4"], split_file=path, val_count=1)
    assert source == "generated"
    assert resolved.counts == {"train": 3, "val": 1}


def test_a_file_edited_without_changing_its_union_is_refused(tmp_path: Path) -> None:
    """A pair moved between train and val keeps the union, which is why the union is not the check.

    ``resolve_split`` is where training starts, so the check has to be there and not only in
    preflight: a file that describes this data but is not the split its own seed produces is
    refused rather than trained on.
    """
    path = write_split_file(tmp_path / "split.json", build_split(_stems()))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["val"].append(document["train"].pop(0))
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="not a split of it"):
        resolve_split(_stems(), split_file=path)


def test_too_few_pairs_to_hold_out_are_refused() -> None:
    with pytest.raises(ValueError, match="cannot hold out"):
        build_split(["1", "2"], val_count=2)


def test_a_swapped_pair_is_caught_by_the_check() -> None:
    """The audit's reproduction: a pair moved between train and val keeps the union."""
    from src.data.lol_split import build_split, check_split_document

    stems = [f"{i}" for i in range(1, 60)]
    split = build_split(stems, val_count=9, seed=7)
    document = {"train": list(split.train), "val": list(split.val), "fingerprint": split.fingerprint()}
    assert check_split_document(document, stems, val_count=9, seed=7) == []
    swapped_train = list(document["train"]); swapped_val = list(document["val"])
    a, b = swapped_train.pop(0), swapped_val.pop(0)
    swapped_train.append(b); swapped_val.append(a)
    tampered = dict(document, train=swapped_train, val=swapped_val)
    problems = check_split_document(tampered, stems, val_count=9, seed=7)
    assert problems and any("validation half differs" in p for p in problems)
    # and a rewritten fingerprint that does not match the lists is caught on its own
    forged = dict(document, fingerprint="0" * 64)
    assert any("fingerprint" in p for p in check_split_document(forged, stems, val_count=9, seed=7))
