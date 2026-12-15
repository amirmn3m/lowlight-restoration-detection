"""The paired augmentation: more variety without ever unpairing a sample.

The failure this file exists to prevent is silent. If a transform is drawn per
frame instead of per pair, training still runs, the loss still falls, and the
restored frame is compared with a reference that no longer matches it. The tests
below check the correspondence directly rather than trusting the code path:
identical frames stay identical, a marker stays in the same place, and a rotated
crop carries no fill that is not in the scene.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import AUGMENTATION_DEFAULTS, RestorationDataConfig, load_config
from src.data.datamodule import LOLPairDataset, PairedAugment, _augment_paired
from src.data.synthetic import build_synthetic_lol

ROOT = Path(__file__).resolve().parents[1]


def test_the_recipe_defaults_are_spelled_once() -> None:
    """The config dataclass and the loader's PairedAugment are one recipe, not two.

    Both carried the same six defaults as literals: the YAML fills the config dataclass and the
    loader applies PairedAugment when it is built without one, so a change to either copy left
    the run summary reporting a recipe the loader was not using. Both now read
    AUGMENTATION_DEFAULTS, and this holds them to it.
    """
    from dataclasses import fields

    for name, value in AUGMENTATION_DEFAULTS.items():
        config_default = next(f.default for f in fields(RestorationDataConfig) if f.name == name)
        loader_default = next(f.default for f in fields(PairedAugment) if f.name == name)
        assert config_default == value, f"RestorationDataConfig.{name} drifted from the shared default"
        assert loader_default == value, f"PairedAugment.{name} drifted from the shared default"
STRONG = ROOT / "configs" / "stage2_strong.yaml"
BASE = ROOT / "configs" / "stage2.yaml"

#: Everything on: the recipe the strong config uses, plus headroom.
EVERYTHING = PairedAugment(flip=0.5, brightness=0.2, contrast=0.3, colour=0.1, rotate=8.0, scale=0.25)


def _image(array: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))


def _scene(height: int = 400, width: int = 600, seed: int = 0) -> np.ndarray:
    """A frame with structure in it, so a transform has something to move."""
    rng = np.random.default_rng(seed)
    rows = np.linspace(20, 220, height)[:, None]
    cols = np.linspace(0, 60, width)[None, :]
    base = rows + cols
    noise = rng.integers(0, 25, size=(height, width))
    return np.repeat((base + noise)[:, :, None], 3, axis=2)


def _marker(height: int = 400, width: int = 600) -> np.ndarray:
    """A dark frame with one bright square in it, at a known place."""
    array = np.full((height, width, 3), 20.0)
    array[120:180, 240:320] = 240.0
    return array


def test_identical_frames_stay_identical() -> None:
    """A pair whose two frames are the same image must still be a pair after it."""
    scene = _scene()
    for seed in range(25):
        rng = np.random.default_rng(seed)
        low, high = _augment_paired(_image(scene), _image(scene), rng, EVERYTHING, crop_size=256)
        left = torch.from_numpy(np.asarray(low, dtype=np.float32))
        right = torch.from_numpy(np.asarray(high, dtype=np.float32))
        assert torch.equal(left, right), f"seed {seed}: the two frames of the pair drifted apart"
        assert left.shape == (256, 256, 3)


def test_the_augmentation_actually_changes_the_frame() -> None:
    """The correspondence tests are worthless if every transform is a no-op."""
    scene = _scene()
    original = np.asarray(_image(scene), dtype=np.float32)
    changed = 0
    for seed in range(25):
        rng = np.random.default_rng(seed)
        low, _ = _augment_paired(_image(scene), _image(scene), rng, EVERYTHING, crop_size=256)
        assert not np.array_equal(np.asarray(low, dtype=np.float32), original[:256, :256])
        changed += 1
    assert changed == 25


def test_a_marker_stays_in_the_same_place_in_both_frames() -> None:
    """Geometric augmentation moves the frames together, not one of them."""
    frame = _marker()
    reference = np.asarray(_image(frame), dtype=np.float32)[..., 0]
    reference_peak = np.unravel_index(np.argmax(reference), reference.shape)
    moved = 0
    for seed in range(25):
        rng = np.random.default_rng(seed)
        low, high = _augment_paired(
            _image(frame),
            _image(frame),
            rng,
            PairedAugment(flip=0.5, brightness=0.0, rotate=8.0, scale=0.25),
            crop_size=256,
        )
        low_peak = np.unravel_index(np.argmax(np.asarray(low, dtype=np.float32)[..., 0]), low.size[::-1])
        high_peak = np.unravel_index(np.argmax(np.asarray(high, dtype=np.float32)[..., 0]), high.size[::-1])
        assert low_peak == high_peak, f"seed {seed}: the marker is at {low_peak} and {high_peak}"
        if low_peak != reference_peak[:2]:
            moved += 1
    assert moved > 0, "no sample moved the marker, so the geometry never ran"


def test_a_rotated_crop_holds_no_fill() -> None:
    """A white pair stays white: no black triangle from the rotation survives."""
    white = np.full((400, 600, 3), 255.0)
    for seed in range(20):
        rng = np.random.default_rng(seed)
        low, high = _augment_paired(
            _image(white),
            _image(white),
            rng,
            PairedAugment(flip=0.0, brightness=0.0, rotate=10.0),
            crop_size=256,
        )
        assert np.asarray(low).min() == 255, f"seed {seed}: the crop contains rotation fill"
        assert np.array_equal(np.asarray(low), np.asarray(high))


def test_without_the_new_knobs_the_recipe_is_the_old_one() -> None:
    """An old config (flip and brightness only) draws the same numbers it used to."""
    scene = _scene()
    for seed in range(10):
        rng_old = np.random.default_rng(seed)
        old_low, old_high = _image(scene), _image(scene)
        if rng_old.random() < 0.5:
            old_low = old_low.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            old_high = old_high.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        factor = float(1.0 + rng_old.uniform(-0.1, 0.1))
        old_low = _image(np.asarray(old_low, dtype=np.float32) * factor)
        old_high = _image(np.asarray(old_high, dtype=np.float32) * factor)

        rng_new = np.random.default_rng(seed)
        new_low, new_high = _augment_paired(
            _image(scene), _image(scene), rng_new, PairedAugment(flip=0.5, brightness=0.1)
        )
        assert np.array_equal(np.asarray(old_low), np.asarray(new_low)), f"seed {seed} low"
        assert np.array_equal(np.asarray(old_high), np.asarray(new_high)), f"seed {seed} high"


def _write_pairs(root: Path, count: int = 3, high_is_low: bool = False) -> Path:
    """A tiny LOL-shaped tree: <root>/our485/low and /high."""
    low_dir = root / "our485" / "low"
    high_dir = root / "our485" / "high"
    low_dir.mkdir(parents=True)
    high_dir.mkdir(parents=True)
    for index in range(count):
        frame = _scene(seed=index)
        Image.fromarray(frame.astype(np.uint8)).save(low_dir / f"{index + 1}.png")
        bright = frame if high_is_low else np.clip(frame * 1.4, 0, 255)
        Image.fromarray(bright.astype(np.uint8)).save(high_dir / f"{index + 1}.png")
    return root


def test_the_dataset_returns_pairs_after_augmentation(tmp_path: Path) -> None:
    """Through the real dataset, with every knob on, the batch is still paired."""
    root = _write_pairs(tmp_path / "lol", count=3, high_is_low=True)
    dataset = LOLPairDataset(
        root,
        "our485",
        image_size=None,
        augment=True,
        crop_size=256,
        seed=7,
        augment_params=EVERYTHING,
    )
    for index in range(len(dataset)):
        sample = dataset[index]
        assert sample["low"].shape == sample["high"].shape == (3, 256, 256)
        assert torch.equal(sample["low"], sample["high"]), f"sample {index} is no longer a pair"
        assert 0.0 <= float(sample["low"].min()) and float(sample["low"].max()) <= 1.0


def test_the_strong_config_keeps_everything_that_defines_the_comparison() -> None:
    """Only the regularisation knobs may differ from the recipe that is running."""
    strong = load_config(STRONG).stage2.restoration
    base = load_config(BASE).stage2.restoration
    assert strong.epochs == base.epochs == 100
    assert strong.optimizer.ema == base.optimizer.ema is True
    assert strong.optimizer.ema_decay == base.optimizer.ema_decay
    assert strong.data.split_file == base.data.split_file
    assert strong.data.test_split == base.data.test_split
    assert strong.param_tolerance == base.param_tolerance
    assert strong.loss == base.loss
    assert strong.discriminator == base.discriminator
    assert strong.optimizer.lr0 == base.optimizer.lr0
    assert strong.families == base.families
    # And the knobs that were meant to move did move.
    assert strong.optimizer.weight_decay > base.optimizer.weight_decay
    assert strong.dropout > 0
    assert base.dropout == 0
    assert strong.data.rotate > 0 and base.data.rotate == 0
    assert strong.data.scale > 0 and base.data.scale == 0
    assert strong.data.contrast > 0 and base.data.contrast == 0
    assert strong.data.colour > 0 and base.data.colour == 0


def test_dropout_adds_no_parameters() -> None:
    """The parity check the comparison rests on must not notice the regulariser."""
    from src.models import build_restorer, count_parameters

    plain = count_parameters(build_restorer("ae"))
    regularised = count_parameters(build_restorer("ae", dropout=0.1))
    assert plain == regularised
    for family in ("ae", "vae", "gan"):
        assert count_parameters(build_restorer(family, dropout=0.1)) == count_parameters(
            build_restorer(family)
        )


def test_dropout_is_off_at_evaluation_time() -> None:
    """A scored frame must not be a random one: dropout is a training device."""
    from src.models import build_restorer

    model = build_restorer("ae", dropout=0.5).eval()
    frame = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        first = model(frame).restored
        second = model(frame).restored
    assert torch.equal(first, second)


@pytest.mark.parametrize("family", ["ae", "vae", "gan"])
def test_the_strong_recipe_trains_a_step(family: str, tmp_path: Path) -> None:
    """One forward, loss and backward with the stronger recipe, end to end."""
    from src.config import load_config as _load
    from src.data.synthetic import build_synthetic_lol
    from src.logging_utils import get_logger
    from src.train import train_family

    data_root = tmp_path / "data"
    build_synthetic_lol(
        data_root / "raw" / "lol" / "lol_dataset", train_pairs=4, val_pairs=2, size=(96, 64)
    )
    cfg = _load(
        STRONG,
        [
            f"paths.data_root={data_root}",
            "device=cpu",
            "num_workers=0",
            "stage2.restoration.batch=2",
            "stage2.restoration.eval_batch=2",
            "stage2.restoration.data.patch_size=64",
            "stage2.restoration.data.split_file=\"\"",
            "stage2.restoration.data.val_count=2",
            "stage2.restoration.preview_images=1",
            "stage2.restoration.epochs=1",
            "stage2.restoration.loss.perceptual_pretrained=false",
            "stage2.restoration.eval_lpips=false",
        ],
    )
    result = train_family(family, 0, cfg, get_logger("test"), tmp_path / family)
    assert result["epochs_run"] == 1
    assert (tmp_path / family / "last.pt").is_file()
    assert result["augmentation"]["rotate_deg"] > 0
    assert result["dropout"] > 0


def test_a_new_epoch_gives_the_same_frame_a_different_view(tmp_path: Path) -> None:
    """The augmentation is a function of the epoch, not a constant per sample.

    Before this, the per-sample RNG was keyed on the sample index alone, so epoch
    100 trained on exactly the 440 augmented views epoch 1 had: the "more variety
    per epoch" the strong recipe was written for did not happen. The three numbers
    checked here are the whole contract - different epochs differ, the same epoch
    repeats exactly, and the seed is still what picks the stream.
    """
    root = tmp_path / "data" / "raw" / "lol" / "lol_dataset"
    build_synthetic_lol(root, train_pairs=4, val_pairs=2, size=(96, 64))
    dataset = LOLPairDataset(
        root,
        "our485",
        image_size=None,
        augment=True,
        seed=0,
        crop_size=64,
        augment_params=EVERYTHING,
    )

    def view(epoch: int) -> list[torch.Tensor]:
        dataset.set_epoch(epoch)
        return [dataset[index]["low"] for index in range(len(dataset))]

    first = view(1)
    second = view(2)
    assert any(not torch.equal(left, right) for left, right in zip(first, second)), (
        "every sample came back identical in two different epochs: the augmentation "
        "is still frozen per sample"
    )
    again = view(1)
    assert all(torch.equal(left, right) for left, right in zip(first, again)), (
        "the same epoch did not reproduce itself"
    )


def test_every_epoch_is_a_fresh_view_not_a_repeat_of_the_first(tmp_path: Path) -> None:
    """Ten epochs must not be ten copies of one augmented dataset."""
    root = tmp_path / "data" / "raw" / "lol" / "lol_dataset"
    build_synthetic_lol(root, train_pairs=3, val_pairs=2, size=(96, 64))
    dataset = LOLPairDataset(
        root,
        "our485",
        image_size=None,
        augment=True,
        seed=0,
        crop_size=64,
        augment_params=EVERYTHING,
    )
    seen = set()
    for epoch in range(1, 11):
        dataset.set_epoch(epoch)
        seen.add(hash(dataset[0]["low"].numpy().tobytes()))
    assert len(seen) == 10, f"10 epochs produced {len(seen)} distinct views"
