"""The alpha dose response: a row per alpha, and the alpha is part of its identity.

Why the sweep exists at all: a restored row either helps the detector or destroys
it, and one number cannot say which of two different things happened - this
restorer's output is wrong, or any change to the frame hurts this detector. Showing
the detector ``alpha * restored + (1 - alpha) * raw`` for several alphas turns that
binary into a curve.

What has to be true for those rows to mean anything, and is tested here:

* ``alpha == 1.0`` is the plain restored row, bit for bit - not a weighted sum that
  happens to equal it - and it keeps the plain row's name, so a sweep cannot put two
  entries in the table for one measurement;
* ``alpha == 0`` is refused everywhere, because that row is the baseline and Stage 1
  already measured it;
* each alpha has its own cache fingerprint and its own directory, so one alpha's
  detections can never be served to another;
* the row records how many frames the detector saw changed, which is the effective n
  of that row.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import ConfigError, load_config
from src.models.unet import RestorerOutput
from src.stage3 import (
    BlendTransform,
    RestorerTransform,
    aggregate_table,
    blend_label,
    cache_fingerprint,
    row_label,
    table_markdown,
)

ROOT = Path(__file__).resolve().parents[1]


class _Offset(torch.nn.Module):
    """A restorer that brightens by a fixed amount, so the blend is arithmetic we know."""

    GLOBAL_CONTEXT = False

    def forward(self, x: torch.Tensor) -> RestorerOutput:
        return RestorerOutput(restored=(x + 0.25).clamp(0.0, 1.0))


def _frame(value: int = 40, size: int = 16) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.uint8)


def test_alpha_one_is_the_plain_row_bit_for_bit() -> None:
    """The top of the sweep is the headline row, not a second row that resembles it."""
    transform = RestorerTransform(_Offset(), "cpu", amp=False)
    image = _frame(40)
    plain = RestorerTransform(_Offset(), "cpu", amp=False)(image)
    blended = BlendTransform(RestorerTransform(_Offset(), "cpu", amp=False), 1.0)(image)
    assert np.array_equal(plain, blended)
    assert blend_label("ae", 0, 1.0) == row_label("ae", 0) == "ae(seed=0)"


def test_alpha_zero_is_refused_because_that_row_is_the_baseline() -> None:
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        BlendTransform(RestorerTransform(_Offset(), "cpu", amp=False), 0.0)


def test_a_half_blend_is_the_midpoint_of_the_raw_and_restored_frames() -> None:
    image = _frame(40)
    transform = BlendTransform(RestorerTransform(_Offset(), "cpu", amp=False), 0.5)
    blended = transform(image)
    # The restorer maps 40/255 to 40/255 + 0.25; the midpoint rounds to 72.
    assert blended[0, 0].tolist() == [72, 72, 72]
    assert transform.changed == 1


def test_a_frame_the_restorer_left_alone_is_not_counted_as_changed() -> None:
    """The effective n counts pixels that moved, not images that were processed."""

    class _Identity(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> RestorerOutput:
            return RestorerOutput(restored=x)

    transform = BlendTransform(RestorerTransform(_Identity(), "cpu", amp=False), 0.5)
    transform(_frame(40))
    assert transform.images == 1 and transform.changed == 0


def test_the_transform_reports_the_restorer_it_wraps() -> None:
    model = _Offset()
    transform = BlendTransform(RestorerTransform(model, "cpu", amp=False), 0.5)
    assert transform.model is model
    assert transform.tiled == 0 and transform.images == 0


def test_the_label_carries_the_alpha() -> None:
    assert blend_label("vae", 2, 0.25) == "vae(seed=2,alpha=0.25)"
    assert blend_label("vae", 2, 0.5) == "vae(seed=2,alpha=0.5)"


def test_each_alpha_gets_its_own_cache() -> None:
    """Two alphas are two pixel paths; sharing a cache would serve one to the other."""
    cfg = load_config(ROOT / "configs" / "stage3.yaml", [])

    class _Checkpoint:
        weights_sha256 = "a" * 64
        family = "ae"
        seed = 0
        which = "last"
        epoch = 100
        weights = "ema"

    spec = cfg.baseline.models[0]
    plain = cache_fingerprint(cfg, spec, _Checkpoint(), 512, 0, gt_sha256="g")
    also_plain = cache_fingerprint(cfg, spec, _Checkpoint(), 512, 0, gt_sha256="g", alpha=1.0)
    half = cache_fingerprint(cfg, spec, _Checkpoint(), 512, 0, gt_sha256="g", alpha=0.5)
    assert plain == also_plain, "alpha 1.0 must be the plain fingerprint, not a new one"
    assert half["blend_alpha"] == 0.5 and plain["blend_alpha"] == 1.0
    assert half != plain


def test_each_alpha_gets_its_own_row_directory(tmp_path: Path) -> None:
    script = ROOT / "scripts" / "run_stage3.py"
    spec = importlib.util.spec_from_file_location("_run_stage3", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    args = argparse.Namespace(no_cache=False, cache_dir=tmp_path)
    run_dir = tmp_path / "20261213-000000_stage2-ae-seed0"
    plain = module._row_dir(args, run_dir, "yolo26s", "last", tmp_path, 1.0)
    half = module._row_dir(args, run_dir, "yolo26s", "last", tmp_path, 0.5)
    assert plain.name == "yolo26s__last"
    assert half.name == "yolo26s__last__alpha0.5"
    assert plain != half


def test_the_config_refuses_alphas_that_would_duplicate_or_hide_a_row() -> None:
    path = ROOT / "configs" / "stage3.yaml"
    assert load_config(path, []).stage3.blend_alphas == (0.25, 0.5, 0.75, 1.0)
    with pytest.raises(ConfigError, match="repeated"):
        load_config(path, ["stage3.blend_alphas=[0.5, 0.5]"])
    with pytest.raises(ConfigError, match="ascending"):
        load_config(path, ["stage3.blend_alphas=[0.75, 0.25]"])
    with pytest.raises(ConfigError, match=r"\(0, 1\]"):
        load_config(path, ["stage3.blend_alphas=[0.0, 1.0]"])
    with pytest.raises(ConfigError, match=r"\(0, 1\]"):
        load_config(path, ["stage3.blend_alphas=[1.5]"])


def test_a_blended_row_is_not_folded_into_the_family_mean() -> None:
    """The headline number is alpha 1.0; the curve is a separate table."""
    base = {
        "model": "yolo26s",
        "family": "ae",
        "seed": 0,
        "checkpoint_epoch": 100,
        "reported_weights": "ema",
        "map50_95": 0.15,
        "restore_ms": 10.0,
        "images": 2563,
        "subset": False,
        "restore_tiled_frames": 0,
    }
    plain = dict(base, map50=0.30, blend_alpha=1.0, blend_changed_frames=2563)
    half = dict(base, map50=0.60, blend_alpha=0.5, blend_changed_frames=2500)
    table = aggregate_table([plain, half])
    assert len(table["families"]) == 2
    by_alpha = {entry["alpha"]: entry for entry in table["families"]}
    assert by_alpha[1.0]["map50"]["mean"] == pytest.approx(0.30)
    assert by_alpha[0.5]["map50"]["mean"] == pytest.approx(0.60)
    assert by_alpha[0.5]["changed_frames"] == 2500

    markdown = table_markdown(table)
    assert "## Alpha dose response" in markdown
    assert "| yolo26s | ae | 0.5 | 0 | 0.6000 |" in markdown
    assert "2500 of 2563" in markdown
    # The headline line must be the plain row, not an average of the two.
    assert "| yolo26s | ae | 0 | 0.3000 |" in markdown
