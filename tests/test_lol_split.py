"""The 440 / 45 split: deterministic, disjoint, and never the test set.

The split is the thing that keeps the reported number honest, so it is tested as
a property rather than as a snapshot: the same stems always give the same halves,
the halves never overlap, the test split is not in either of them, and the seed
that decides the halves lives in the configuration rather than in this module.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.config import RestorationDataConfig
from src.data.lol_split import (
    VAL_COUNT,
    build_split,
    load_split_file,
    resolve_split,
    write_split_file,
)

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / RestorationDataConfig().split_file
CHILD = ROOT / "tests" / "split_child.py"

#: The configured seed. The split's seed is a configuration value, so the tests read it
#: from there instead of holding a second copy that could drift from the first.
SEED = RestorationDataConfig().split_seed


def _stems(count: int = 485) -> list[str]:
    return [str(index) for index in range(1, count + 1)]


def test_the_split_is_440_train_and_45_validation() -> None:
    split = build_split(_stems(), seed=SEED)
    assert split.counts == {"train": 440, "val": 45}
    assert VAL_COUNT == 45
    assert not set(split.train) & set(split.val)
    assert set(split.train) | set(split.val) == set(_stems())


def test_the_split_is_the_same_every_time_and_does_not_depend_on_input_order() -> None:
    first = build_split(_stems(), seed=SEED)
    second = build_split(list(reversed(_stems())), seed=SEED)
    assert first.train == second.train
    assert first.val == second.val
    assert first.fingerprint() == second.fingerprint()


def test_a_different_seed_gives_a_different_split() -> None:
    default = build_split(_stems(), seed=SEED)
    other = build_split(_stems(), seed=SEED + 1)
    assert default.val != other.val


def test_the_split_file_records_counts_and_fingerprint(tmp_path: Path) -> None:
    split = build_split(_stems(), seed=SEED)
    path = write_split_file(tmp_path / "split.json", split)
    document = load_split_file(path)
    assert document["counts"] == {"train": 440, "val": 45}
    assert document["fingerprint"] == split.fingerprint()
    assert document["seed"] == SEED
    assert len(document["train"]) == 440
    # The file covers the 485 training pairs and nothing else: eval15 is the test
    # set and is deliberately absent from both lists.
    assert set(document["train"]) | set(document["val"]) == set(_stems())


def test_a_split_file_that_overlaps_itself_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"train": ["1", "2"], "val": ["2"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="both halves"):
        load_split_file(path)


def test_a_half_written_split_file_names_itself(tmp_path: Path) -> None:
    """A crash mid-write leaves half a JSON document, and a bare json.loads names nothing.

    The split file is written once and read by every run that configures it, so a reader that
    raises a JSONDecodeError with no file in it sends the next person to the wrong place.
    """
    path = tmp_path / "half.json"
    path.write_text('{"train": ["1", "2"], "val": [', encoding="utf-8")
    with pytest.raises(ValueError, match=r"half\.json cannot be read as JSON"):
        load_split_file(path)


def test_the_committed_file_is_the_split_the_script_produces_from_its_own_stems() -> None:
    """The committed file is a record of the real download, so it is checked as one.

    The real LOL release is not numbered 1..485 - its 485 training pairs use the
    numbers the dataset happens to have, which is exactly why the split is a file
    rather than a formula. What can be asserted without the data is that the file
    is self-consistent: 440 / 45, disjoint, and exactly the split the generator
    produces from the stems it records.
    """
    document = load_split_file(COMMITTED)
    assert document["counts"] == {"train": 440, "val": 45}
    assert document["seed"] == SEED
    assert not set(document["train"]) & set(document["val"])
    recorded = sorted(document["train"]) + sorted(document["val"])
    regenerated = build_split(recorded, seed=SEED, val_count=45)
    assert list(regenerated.train) == sorted(document["train"])
    assert list(regenerated.val) == sorted(document["val"])
    assert document["fingerprint"] == regenerated.fingerprint()


def test_the_splitter_is_byte_identical_in_two_fresh_processes() -> None:
    """Two interpreters, two hash seeds, one split.

    The in-process tests above cannot see a dependency on the interpreter: a hash
    order or a global RNG seeded at import would give the same answer twice inside
    one process and a different one on the next machine. The child prints the whole
    split, so this compares every stem and the fingerprint, not a summary of them.
    """
    outputs = []
    for hash_seed in ("0", "1"):
        environment = dict(os.environ, PYTHONHASHSEED=hash_seed)
        result = subprocess.run(
            [sys.executable, str(CHILD), str(COMMITTED)],
            check=True,
            capture_output=True,
            env=environment,
        )
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1], (
        "the splitter produced different bytes in two fresh processes, so it depends on "
        "something outside its arguments"
    )


def test_the_committed_file_is_what_the_splitter_produces_in_a_fresh_process() -> None:
    """The pipeline's splitter, in its own interpreter, reproduces the committed file.

    This is the check that the file a run reads is the file this code generates: the
    same seed, the same stems, the same halves and the same fingerprint, computed by
    the same function a training run calls.
    """
    document = load_split_file(COMMITTED)
    result = subprocess.run(
        [sys.executable, str(CHILD), str(COMMITTED)], check=True, capture_output=True
    )
    produced = json.loads(result.stdout)
    assert produced["train"] == sorted(document["train"])
    assert produced["val"] == sorted(document["val"])
    assert produced["fingerprint"] == document["fingerprint"]


def test_the_committed_file_is_preferred_when_it_fits(tmp_path: Path) -> None:
    split = build_split(_stems(), seed=SEED)
    path = write_split_file(tmp_path / "split.json", split)
    resolved, source = resolve_split(_stems(), split_file=path, seed=SEED)
    assert source == "file"
    assert resolved.train == split.train
    assert resolved.val == split.val
    assert resolved.seed == SEED


def test_a_split_file_for_other_data_is_refused_not_regenerated(tmp_path: Path) -> None:
    """A committed file is never rewritten by a run.

    Regenerating it here would train on pairs no file records, and a resume would
    then continue a run on frames its earlier epochs never saw. The run stops and
    names the one command that rewrites the file instead.
    """
    path = write_split_file(tmp_path / "split.json", build_split(_stems(), seed=SEED))
    with pytest.raises(ValueError, match="will not regenerate"):
        resolve_split(["1", "2", "3", "4"], split_file=path, seed=SEED, val_count=1)


def test_a_configured_split_file_that_is_missing_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        resolve_split(_stems(), split_file=tmp_path / "absent.json", seed=SEED)


def test_no_split_file_generates_the_split_on_purpose(tmp_path: Path) -> None:
    """An empty ``split_file`` is the explicit way to ask for a generated split."""
    resolved, source = resolve_split(_stems(), split_file=None, seed=SEED)
    assert source == "generated"
    assert resolved.counts == {"train": 440, "val": 45}
    assert resolved.fingerprint() == build_split(_stems(), seed=SEED).fingerprint()


def test_a_file_edited_without_changing_its_union_is_refused(tmp_path: Path) -> None:
    """A pair moved between train and val keeps the union, which is why the union is not the check.

    ``resolve_split`` is where training starts, so the check has to be there and not only in
    preflight: a file that describes this data but is not the split its own seed produces is
    refused rather than trained on.
    """
    path = write_split_file(tmp_path / "split.json", build_split(_stems(), seed=SEED))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["val"].append(document["train"].pop(0))
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="not a split of it"):
        resolve_split(_stems(), split_file=path, seed=SEED)


def test_too_few_pairs_to_hold_out_are_refused() -> None:
    with pytest.raises(ValueError, match="cannot hold out"):
        build_split(["1", "2"], seed=SEED, val_count=2)


def test_a_swapped_pair_is_caught_by_the_check() -> None:
    """The audit's reproduction: a pair moved between train and val keeps the union."""
    from src.data.lol_split import check_split_document

    stems = [f"{i}" for i in range(1, 60)]
    split = build_split(stems, seed=7, val_count=9)
    document = {
        "train": list(split.train),
        "val": list(split.val),
        "fingerprint": split.fingerprint(),
    }
    assert check_split_document(document, stems, seed=7, val_count=9) == []
    swapped_train = list(document["train"])
    swapped_val = list(document["val"])
    a, b = swapped_train.pop(0), swapped_val.pop(0)
    swapped_train.append(b)
    swapped_val.append(a)
    tampered = dict(document, train=swapped_train, val=swapped_val)
    problems = check_split_document(tampered, stems, seed=7, val_count=9)
    assert problems and any("validation half differs" in p for p in problems)
    # and a rewritten fingerprint that does not match the lists is caught on its own
    forged = dict(document, fingerprint="0" * 64)
    assert any("fingerprint" in p for p in check_split_document(forged, stems, seed=7, val_count=9))


def test_a_split_half_that_is_not_a_list_is_refused(tmp_path: Path) -> None:
    """A wrong type is not an empty half.

    ``load_split_file`` reads ``not isinstance(document.get(key), list) or not document[key]``,
    and no test handed it a non-list, so the type half of that check was never exercised.
    """
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train": "0001", "val": ["0002"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty list of stems"):
        load_split_file(path)
