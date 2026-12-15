"""What a resumed run keeps, and how it writes the file it rewrites every epoch.

Two defects this covers, both found by reading a run directory rather than the code:

* A run that resumed from another directory's ``last.pt`` had no ``best.pt`` of its own, and if
  the remaining epochs never beat the loaded best, the loop never wrote one - while
  ``results.json`` and ``summary.md`` named it.
* ``history.csv`` was rewritten in place every epoch, so anything reading the run directory at
  that moment could copy it empty or half a line long.
"""

from __future__ import annotations

import json
from pathlib import Path

import src.logging_utils
from src.logging_utils import get_logger
from src.train import train_family

from tests import test_stage2

#: The Stage 2 config fixture, re-exported under the name these tests ask for. It is bound
#: by assignment rather than by ``from tests.test_stage2 import stage2_config``: an import of
#: that name made each of the four test arguments below a redefinition of it (four F811
#: warnings), and the import needed a ``noqa: F401`` that would have hidden a real unused
#: import. The object keeps pytest's fixture marker, so it is still the one definition.
stage2_config = test_stage2.stage2_config


def test_a_resumed_run_keeps_the_best_checkpoint_its_results_name(
    stage2_config, tmp_path: Path
) -> None:
    first = tmp_path / "first"
    train_family("ae", 0, stage2_config, get_logger("test"), first, epochs=1)
    assert (first / "best.pt").is_file()

    # A different directory, continuing from the first one's last.pt: it has no best.pt of its
    # own, and one more epoch is not certain to improve on the loaded best.
    second = tmp_path / "second"
    result = train_family(
        "ae", 0, stage2_config, get_logger("test"), second, resume=first / "last.pt", epochs=2
    )

    assert (second / "best.pt").is_file(), "the directory results.json names must hold a best.pt"
    assert Path(result["checkpoints"]["best"]).is_file()
    assert Path(result["best_by_validation"]["checkpoint"]).is_file()
    written = json.loads((second / "results.json").read_text(encoding="utf-8"))
    assert Path(written["best_by_validation"]["checkpoint"]).is_file()
    assert "not in this directory" not in (second / "summary.md").read_text(encoding="utf-8")


def test_the_history_is_rewritten_through_a_temporary(stage2_config, tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "run"
    renamed: list[tuple[str, str]] = []
    real_replace = src.logging_utils.os.replace

    def recording_replace(source, target):
        renamed.append((Path(source).name, Path(target).name))
        return real_replace(source, target)

    monkeypatch.setattr(src.logging_utils.os, "replace", recording_replace)
    train_family("ae", 0, stage2_config, get_logger("test"), run_dir, epochs=2)

    # Written every epoch, so the rename is what keeps a reader from catching it half-written.
    assert ("history.csv.part", "history.csv") in renamed, renamed
    assert ("history.json.part", "history.json") in renamed, renamed
    assert not list(run_dir.glob("*.part")), "no temporary may be left behind"
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    lines = (run_dir / "history.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(history) + 1, "a header and one line per epoch"
    assert len(history) == 2


def test_the_rng_state_is_restored_on_the_cpu(stage2_config, tmp_path: Path, monkeypatch) -> None:
    """The setters take a CPU byte tensor, and the load maps every tensor to the run's device.

    ``torch.load(..., map_location=<run device>)`` moves the state tensors along with the
    weights, so on a GPU run they arrive on the GPU. ``torch.set_rng_state`` goes through
    ``at::detail::check_rng_state``, which accepts only a strided CPU byte tensor, so a
    resume on a GPU raised there instead of continuing the run. This test cannot build a
    GPU run, so it pins what the setter is handed.
    """
    import torch

    from src.train import _cpu_byte_state

    first = tmp_path / "first"
    train_family("ae", 0, stage2_config, get_logger("test"), first, epochs=1)

    handed: list[torch.Tensor] = []
    real_set_rng_state = torch.set_rng_state

    def recording_set_rng_state(state):
        handed.append(state)
        return real_set_rng_state(state)

    monkeypatch.setattr(torch, "set_rng_state", recording_set_rng_state)
    second = tmp_path / "second"
    train_family(
        "ae", 0, stage2_config, get_logger("test"), second, resume=first / "last.pt", epochs=2
    )

    assert handed, "the resume never restored the CPU RNG state"
    for state in handed:
        assert state.device.type == "cpu", state.device
        assert state.dtype == torch.uint8, state.dtype
        assert state.is_contiguous()

    # An int64 state, as a checkpoint written on another device or by another torch build
    # could carry, comes back as the byte tensor the setter requires.
    normalised = _cpu_byte_state(torch.arange(16, dtype=torch.int64))
    assert normalised.dtype == torch.uint8 and normalised.device.type == "cpu"


def _weights_digest(model) -> str:
    """Every parameter and buffer, in name order, as one hash."""
    import hashlib

    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _history_without_the_clock(history: list[dict]) -> list[dict]:
    """History rows with the one column that measures the machine removed.

    ``seconds`` is wall-clock time per epoch; it is in the history on purpose and it
    cannot be equal between two runs. ``nan`` is normalised because ``nan != nan`` in
    Python, and a run with LPIPS off records NaN for it.
    """
    return [
        {
            key: ("nan" if isinstance(value, float) and value != value else value)
            for key, value in row.items()
            if key != "seconds"
        }
        for row in history
    ]


def test_a_resumed_run_ends_where_an_uninterrupted_one_ends(
    stage2_config, tmp_path: Path
) -> None:
    """The claim the resume path makes, checked end to end rather than in pieces.

    Three defects were fixed one at a time today (the epoch handed to the loader, the
    CUDA RNG state moved to the CPU, the split fingerprint), and each has its own test.
    None of them says the thing a reader of the paper needs: that a session that dies at
    epoch 1 and resumes produces the same weights and the same epoch history as a
    session that was never interrupted. That is what this checks, with a real trainer, a
    real checkpoint and the real RNG restore, on a run whose interruption is simulated
    the way a dead session looks: the checkpoint is written and the process stops.
    """
    import pytest

    from src.config import load_config
    from src.train import _Trainer

    config = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "stage2.yaml",
        [
            f"paths.data_root={tmp_path / 'data'}",
            "device=cpu",
            "num_workers=0",
            "stage2.restoration.batch=2",
            "stage2.restoration.eval_batch=2",
            "stage2.restoration.data.patch_size=64",
            "stage2.restoration.data.split_file=\"\"",
            "stage2.restoration.data.val_count=2",
            "stage2.restoration.preview_images=0",
            "stage2.restoration.epochs=3",
            "stage2.restoration.loss.perceptual_pretrained=false",
            "stage2.restoration.eval_lpips=false",
        ],
    )

    straight = _Trainer("ae", 0, config, get_logger("resume"), tmp_path / "straight", epochs=3, limit_batches=2)
    straight.run()
    expected_hash = _weights_digest(straight.model)
    expected_history = _history_without_the_clock(straight.state.history)

    class SessionDied(RuntimeError):
        """Stands in for the Colab runtime dropping the connection mid-run."""

    interrupted = _Trainer("ae", 0, config, get_logger("resume"), tmp_path / "broken", epochs=3, limit_batches=2)
    write = interrupted.save_checkpoint

    def write_then_die(path, *, metrics=None):
        written = write(path, metrics=metrics)
        if interrupted.state.epoch == 1:
            raise SessionDied("after epoch 1")
        return written

    interrupted.save_checkpoint = write_then_die
    with pytest.raises(SessionDied):
        interrupted.run()
    assert (tmp_path / "broken" / "last.pt").is_file()

    resumed = _Trainer("ae", 0, config, get_logger("resume"), tmp_path / "broken", epochs=3, limit_batches=2)
    resumed.run(resume=tmp_path / "broken" / "last.pt")

    assert _weights_digest(resumed.model) == expected_hash, (
        "the resumed run ended on different weights from the uninterrupted one: something "
        "the checkpoint does not carry (an RNG stream, the epoch counter, the loader order) "
        "is being rebuilt instead of restored"
    )
    assert _history_without_the_clock(resumed.state.history) == expected_history, (
        "the resumed run's epoch history differs from the uninterrupted run's, so its "
        "per-epoch numbers are not the numbers that run would have produced"
    )
