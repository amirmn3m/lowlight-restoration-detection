"""LOL pairing and the paired dataset object."""

from __future__ import annotations

import pytest
import torch

from src.config import Config
from src.data.datamodule import LOLPairDataset, build_lol_loader
from src.data.verify import verify_lol
from src.logging_utils import get_logger

LOGGER = get_logger("tests.lol")


def test_pairs_are_matched_by_filename_not_by_index(config: Config) -> None:
    dataset = LOLPairDataset(config.paths.lol_root, "our485", image_size=32, augment=False)
    assert dataset.stems == ["1", "22", "493"]

    item = dataset[0]
    assert item["name"] == "1"
    assert item["low"].shape == (3, 32, 32)
    assert item["high"].shape == (3, 32, 32)
    assert float(item["low"].mean()) < float(item["high"].mean())


def test_os_clutter_is_ignored(config: Config) -> None:
    dataset = LOLPairDataset(config.paths.lol_root, "our485", image_size=None, augment=False)
    assert len(dataset) == 3
    assert all(".DS_Store" not in stem for stem in dataset.stems)


def test_a_missing_bright_frame_is_reported(config: Config) -> None:
    (config.paths.lol_root / "eval15" / "high" / "748.png").unlink()
    with pytest.raises(ValueError, match="no counterpart"):
        LOLPairDataset(config.paths.lol_root, "eval15", image_size=None, augment=False)


def test_verify_lol_passes_on_a_complete_split(config: Config) -> None:
    checks = verify_lol(config, LOGGER)
    assert checks
    assert all(check.ok for check in checks), [check for check in checks if not check.ok]


def test_verify_lol_fails_when_a_pair_is_missing(config: Config) -> None:
    (config.paths.lol_root / "our485" / "low" / "22.png").unlink()
    checks = verify_lol(config, LOGGER)
    failed = [check for check in checks if not check.ok]
    assert failed
    assert any("low_count" in check.name for check in failed)


def test_loader_returns_a_batch_in_unit_range(config: Config) -> None:
    loader = build_lol_loader(config, "our485", batch_size=2, image_size=32, shuffle=False)
    batch = next(iter(loader))
    assert batch["low"].dtype == torch.float32
    assert batch["low"].shape == (2, 3, 32, 32)
    assert 0.0 <= float(batch["low"].min()) and float(batch["low"].max()) <= 1.0
    assert len(batch["name"]) == 2
