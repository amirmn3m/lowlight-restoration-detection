"""The smoke run must not inherit the real exclusion list.

``run_grid.py --smoke`` builds four synthetic ExDark frames and then converts them. The
committed exclusion list names ten frames of the real download, and
``src/data/exclusions.py`` refuses a list whose frames are not in the split instead of
applying the half it recognises - so a smoke run that inherited the list stopped at the
conversion step with an ``ExclusionError``. These tests hold the override in place.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

import run_grid
from src.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _smoke_args() -> argparse.Namespace:
    return argparse.Namespace(smoke=True, data_root=None, device="cpu")


def test_the_smoke_overrides_name_no_exclusion_list() -> None:
    """A smoke run's overrides say "no list", and say it only once."""
    items = run_grid.overrides(_smoke_args())
    named = [item for item in items if item.startswith("data.exdark.exclusions_file=")]
    assert named == ['data.exdark.exclusions_file=""']


def test_the_override_leaves_the_stage1_config_with_no_exclusions() -> None:
    """The key path is real: the override reaches the field the converter reads."""
    cfg = load_config(ROOT / "configs" / "stage1.yaml", ['data.exdark.exclusions_file=""'])
    assert cfg.data.exdark.exclusions_file == ""


def test_the_stage1_config_otherwise_names_the_committed_list() -> None:
    """And without the override the same config still names the list the real run applies."""
    cfg = load_config(ROOT / "configs" / "stage1.yaml", [])
    assert cfg.data.exdark.exclusions_file == "configs/exdark_excluded_images.json"
    assert (ROOT / cfg.data.exdark.exclusions_file).is_file()
