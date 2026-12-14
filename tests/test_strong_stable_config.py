"""The stabilised recipe must keep the comparison and drop the unstable knob."""
from __future__ import annotations

from pathlib import Path

from src.config import load_config

ROOT = Path(__file__).resolve().parents[1]
STABLE = ROOT / "configs" / "stage2_strong_stable.yaml"
BASE = ROOT / "configs" / "stage2.yaml"


def test_the_stabilised_recipe_loads_and_drops_dropout() -> None:
    stable = load_config(STABLE).stage2.restoration
    base = load_config(BASE).stage2.restoration
    assert stable.dropout == 0.0
    assert base.dropout == 0.0
    assert stable.optimizer.grad_clip_norm < base.optimizer.grad_clip_norm
    assert stable.data.contrast < 0.2 and stable.data.colour < 0.05
    assert stable.data.rotate > 0 and stable.data.scale > 0


def test_the_stabilised_recipe_keeps_everything_that_defines_the_comparison() -> None:
    stable = load_config(STABLE).stage2.restoration
    base = load_config(BASE).stage2.restoration
    assert stable.epochs == base.epochs == 100
    assert stable.optimizer.ema == base.optimizer.ema is True
    assert stable.optimizer.ema_decay == base.optimizer.ema_decay
    assert stable.optimizer.lr0 == base.optimizer.lr0
    assert stable.optimizer.weight_decay > base.optimizer.weight_decay
    assert stable.data.split_file == base.data.split_file
    assert stable.data.test_split == base.data.test_split
    assert stable.param_tolerance == base.param_tolerance
    assert stable.loss == base.loss
    assert stable.discriminator == base.discriminator
    assert stable.families == base.families
