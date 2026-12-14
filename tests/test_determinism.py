"""Determinism: the same seed has to give the same weights and the same history.

Two levels, because they catch different leaks. The in-process pair catches a trainer
that draws from a global RNG left over from a previous run. The two-process pair catches
anything that depends on the interpreter: a hash seed, an unseeded library, an
environment variable set on the way in.

If a component cannot be made identical, this file is where that is stated, with the
reason, rather than being weakened quietly.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from src.config import config_fingerprint, load_config
from src.data.synthetic import build_synthetic_lol
from src.logging_utils import get_logger
from src.train import _Trainer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "stage2.yaml"
CHILD = ROOT / "tests" / "determinism_child.py"


def _config(tmp_path: Path, *, determinism: bool = True):
    data_root = tmp_path / "data"
    build_synthetic_lol(data_root / "raw" / "lol" / "lol_dataset", train_pairs=6, val_pairs=3, size=(96, 64))
    return load_config(
        CONFIG,
        [
            f"paths.data_root={data_root}",
            "device=cpu",
            "num_workers=0",
            "stage2.restoration.batch=2",
            "stage2.restoration.eval_batch=2",
            "stage2.restoration.data.patch_size=64",
            "stage2.restoration.data.split_file=\"\"",
            "stage2.restoration.data.val_count=2",
            "stage2.restoration.preview_images=0",
            "stage2.restoration.epochs=1",
            "stage2.restoration.loss.perceptual_pretrained=false",
            "stage2.restoration.eval_lpips=false",
            f"stage2.restoration.determinism={str(determinism).lower()}",
        ],
    )


def _state_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


#: Wall-clock seconds per epoch are in the history and are the one column that cannot be
#: identical between two runs: they measure the machine, not the model. Everything else
#: in a history row has to match to the bit.
EXCLUDED_FROM_COMPARISON = {"seconds"}


def _comparable(history: list[dict]) -> list[dict]:
    """History rows with the clock removed and NaN normalised.

    ``nan != nan`` in Python, and a run with LPIPS disabled records NaN for it, so a
    literal comparison would fail on two identical runs for a reason that has nothing to
    do with determinism. The value is mapped to the string "nan", which keeps "both are
    missing" distinguishable from "different numbers".
    """
    rows = []
    for row in history:
        cleaned = {}
        for key, value in row.items():
            if key in EXCLUDED_FROM_COMPARISON:
                continue
            cleaned[key] = "nan" if isinstance(value, float) and math.isnan(value) else value
        rows.append(cleaned)
    return rows


def _train_once(cfg, run_dir: Path) -> tuple[str, list[dict]]:
    trainer = _Trainer("ae", 0, cfg, get_logger("determinism"), run_dir, epochs=1, limit_batches=2)
    trainer.run()
    return _state_hash(trainer.model), _comparable(trainer.state.history)


def test_two_runs_in_one_process_are_identical(tmp_path: Path) -> None:
    first_hash, first_history = _train_once(_config(tmp_path), tmp_path / "run-a")
    second_hash, second_history = _train_once(_config(tmp_path), tmp_path / "run-b")
    assert first_hash == second_hash, "the same seed gave different weights inside one process"
    assert first_history == second_history, "the same seed gave a different history inside one process"


def test_two_runs_in_fresh_processes_are_identical(tmp_path: Path) -> None:
    outputs = []
    for index in ("a", "b"):
        data_root = tmp_path / f"data-{index}"
        finished = subprocess.run(
            [sys.executable, str(CHILD), str(data_root), str(tmp_path / f"child-{index}")],
            capture_output=True, text=True, cwd=str(ROOT), check=True,
        )
        payload = json.loads(finished.stdout.strip().splitlines()[-1])
        payload["history"] = _comparable(payload["history"])
        outputs.append(payload)
    assert outputs[0]["state"] == outputs[1]["state"], (
        "two fresh processes with the same seed produced different weights: something in "
        "the process is not seeded"
    )
    assert outputs[0]["history"] == outputs[1]["history"], (
        "two fresh processes with the same seed produced different epoch history"
    )


def test_the_run_records_everything_needed_to_reproduce_it(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    trainer = _Trainer("ae", 0, cfg, get_logger("determinism"), tmp_path / "run", epochs=1, limit_batches=1)
    recorded = trainer.describe()["determinism"]
    assert recorded["seeds"]["run"] == 0
    assert recorded["seeds"]["dataloader"] == 0
    assert recorded["config_sha256"] == config_fingerprint(cfg)
    assert recorded["config_sha256"] == config_fingerprint(_config(tmp_path)), (
        "the config fingerprint has to be a function of the configuration, not of the path"
    )
    assert recorded["torch"] and recorded["device_name"]
    assert recorded["cudnn_deterministic"] is True
    assert recorded["cudnn_benchmark"] is False
    assert torch.are_deterministic_algorithms_enabled()


def test_the_cpu_cost_of_strict_determinism_is_measured(tmp_path: Path) -> None:
    """Report what determinism costs on this machine. Not a budget, a measurement.

    The numbers are printed so a report can quote them; the assertion only says the
    cost is finite and recorded, because a wall-clock comparison on a shared CPU is
    noise-prone and a hard threshold here would fail on a busy machine.
    """
    timings = {}
    for label, enabled in (("on", True), ("off", False)):
        started = time.time()
        _train_once(_config(tmp_path, determinism=enabled), tmp_path / f"timed-{label}")
        timings[label] = time.time() - started
    print(f"CPU wall time, 1 epoch / 2 batches: on {timings['on']:.2f} s, off {timings['off']:.2f} s")
    assert timings["on"] > 0 and timings["off"] > 0
