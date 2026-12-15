"""Datasets and loaders for the restoration networks (Stage 2).

Stage 1 does not train anything, but the data objects live here so Stage 2 does
not have to re-invent them, and so the smoke test can prove that images actually
load into tensors with the right shape and range.

Two datasets:

* :class:`LOLPairDataset` - a dark frame with its bright reference. Used for the
  paired training and for PSNR/SSIM.
* :class:`ExDarkImageDataset` - a single low-light frame, no reference. Used for
  the unsupervised training, which is what makes the three families comparable
  on real night images.

Augmentation follows the proposal: horizontal flip with probability 0.5 and a
brightness shift of at most 10 percent, applied identically to the two frames of
a pair.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from src.config import AUGMENTATION_DEFAULTS, Config
from src.constants import IMAGE_EXTENSIONS, IGNORED_FILENAMES
from src.imaging import open_image

__all__ = [
    "EpochRandomSampler",
    "ExDarkImageDataset",
    "LOLPairDataset",
    "PairedAugment",
    "build_exdark_loader",
    "build_lol_loader",
    "epoch_seed",
    "set_loader_epoch",
]


def epoch_seed(base_seed: int, epoch: int) -> int:
    """The seed everything an epoch draws is keyed on: ``(run seed, epoch)``.

    Two strides, both prime and far apart, so no ``(seed, epoch)`` pair can collide with
    another one. The per-sample augmentation and the shuffle order are mixed from this
    one number, which is what makes an epoch reproducible from the two values a
    checkpoint stores rather than from how many draws happened to come before it.
    """
    return int(base_seed) * 1_000_003 + int(epoch) * 104_729


class EpochRandomSampler(Sampler[int]):
    """A shuffle order that is a function of ``(run seed, epoch)``, not of history.

    ``torch.utils.data.RandomSampler`` draws the next permutation from a generator that
    advances once per epoch, so it hands the first permutation to whichever epoch asks
    first. A run resumed at epoch 60 therefore drew the order epoch 1 would have drawn:
    same seed, same crops, different order of batches, and so a different run from the
    one an uninterrupted session produced. Seeding a fresh generator from
    :func:`epoch_seed` makes the order reproducible from the epoch number alone, which
    is the one thing the checkpoint stores.

    Args:
        data_source: The dataset, read for its length.
        base_seed: The run's seed.
    """

    def __init__(self, data_source: Sequence[Any], base_seed: int) -> None:
        self.num_samples = len(data_source)
        self.base_seed = int(base_seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Choose which epoch's order :meth:`__iter__` hands out."""
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(epoch_seed(self.base_seed, self.epoch))
        yield from torch.randperm(self.num_samples, generator=generator).tolist()

    def __len__(self) -> int:
        return self.num_samples


def set_loader_epoch(loader: DataLoader, epoch: int) -> None:
    """Point a loader at one epoch: its augmentation and its shuffle order together.

    Both are keyed on the epoch, so a caller that sets one and not the other trains
    epoch N's crops in epoch M's order. The trainer and the tests both come through
    here so the two can never be set apart.
    """
    for holder in (getattr(loader, "dataset", None), getattr(loader, "sampler", None)):
        set_epoch = getattr(holder, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"image directory not found: {directory}")
    files = [
        path
        for path in sorted(directory.iterdir())
        if path.is_file()
        and path.name not in IGNORED_FILENAMES
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not files:
        raise FileNotFoundError(f"no images found in {directory}")
    return files


def _to_tensor(image: Image.Image, size: int | None) -> torch.Tensor:
    """Convert a PIL image to a float32 ``C x H x W`` tensor in ``[0, 1]``."""
    if size is not None and image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _random_crop(
    low: Image.Image,
    high: Image.Image | None,
    size: int,
    rng: np.random.Generator,
) -> tuple[Image.Image, Image.Image | None]:
    """Cut the same random square out of both frames of a pair.

    A crop rather than a resize, because resizing 600x400 to a square squashes
    the frame and a detector run on the restored image would then see a
    distorted scene. The crop keeps the aspect ratio and the pixel scale.
    """
    width, height = low.size
    # Equal is fine: a frame exactly as wide as the crop still gets cut, to a
    # square. Only a frame smaller than the crop is left alone, which the caller
    # has already prevented by resizing it up.
    if size > min(width, height):
        return low, high
    left = int(rng.integers(0, width - size + 1))
    top = int(rng.integers(0, height - size + 1))
    box = (left, top, left + size, top + size)
    cropped_high = high.crop(box) if high is not None else None
    return low.crop(box), cropped_high


@dataclass(frozen=True)
class PairedAugment:
    """The augmentation a pair is allowed to see, and nothing that breaks the pair.

    Every knob here is one transform applied once to the dark frame and once, the
    same way, to its bright reference. Nothing is drawn per frame, so a pair stays
    a pair: the restored frame is still compared with the frame it belongs to.

    Attributes:
        flip: Probability of a horizontal flip.
        brightness: Maximum relative change of the overall level, 0.1 = 10 percent.
        contrast: Maximum relative change of the contrast around the dark frame's
            own mean, applied with that same mean to both frames.
        colour: Maximum relative per-channel gain, drawn once for the pair. This is
            the colour jitter: the three channels move together in both frames.
        rotate: Maximum rotation in degrees, either direction.
        scale: Maximum relative scale change, either direction, drawn once.
    """

    flip: float = AUGMENTATION_DEFAULTS["flip"]
    brightness: float = AUGMENTATION_DEFAULTS["brightness"]
    contrast: float = AUGMENTATION_DEFAULTS["contrast"]
    colour: float = AUGMENTATION_DEFAULTS["colour"]
    rotate: float = AUGMENTATION_DEFAULTS["rotate"]
    scale: float = AUGMENTATION_DEFAULTS["scale"]

    def describe(self) -> dict[str, float]:
        """The recipe, as the run summary records it."""
        return {
            "flip": self.flip,
            "brightness": self.brightness,
            "contrast": self.contrast,
            "colour": self.colour,
            "rotate_deg": self.rotate,
            "scale": self.scale,
        }

    @classmethod
    def from_data_config(cls, data: Any) -> "PairedAugment":
        """Build from ``stage2.restoration.data``.

        The two knobs that have always existed (``flip``, ``brightness``) keep
        their names; the stronger ones are read when the config names them, so a
        config written before they existed behaves exactly as it did.
        """
        return cls(
            flip=float(getattr(data, "flip", 0.5)),
            brightness=float(getattr(data, "brightness", 0.1)),
            contrast=float(getattr(data, "contrast", 0.0)),
            colour=float(getattr(data, "colour", 0.0)),
            rotate=float(getattr(data, "rotate", 0.0)),
            scale=float(getattr(data, "scale", 0.0)),
        )


def _largest_free_angle(width: int, height: int, side: int) -> float:
    """The largest rotation, in degrees, that still leaves a ``side`` square uncovered.

    A rotated frame has triangles of fill in its corners. Rather than pad and
    crop blindly, the angle is capped so the fill-free centre rectangle still
    holds the training crop: past that cap the sample is simply not rotated that
    far, instead of the crop quietly eating black corners that are not in the
    scene.
    """
    # Two pixels of margin per axis, because the pads below are rounded up: the
    # cap has to leave room for that rounding, or the free rectangle comes out a
    # couple of pixels short of the crop and the batch stops being rectangular.
    if side <= 0 or width < side + 4 or height < side + 4:
        return 0.0
    # Horizontal fill after rotating by a is height*sin(a)/2 per side, and the
    # free width is width - height*sin(a); the same with the axes swapped.
    limit = min((width - side - 2) / height, (height - side - 2) / width, 1.0)
    return math.degrees(math.asin(max(0.0, limit)))


def _rotate_pair(
    low: Image.Image,
    high: Image.Image | None,
    rng: np.random.Generator,
    max_angle: float,
    side: int,
) -> tuple[Image.Image, Image.Image | None]:
    """Rotate both frames by the same angle and cut the fill away."""
    width, height = low.size
    angle = float(rng.uniform(-max_angle, max_angle))
    allowed = _largest_free_angle(width, height, side)
    angle = float(np.clip(angle, -allowed, allowed))
    if abs(angle) < 1e-6:
        return low, high
    low = low.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)
    if high is not None:
        high = high.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)
    # The fill-free centre rectangle, in the same box for both frames.
    pad_x = int(math.ceil(height * abs(math.sin(math.radians(angle))) / 2.0)) + 1
    pad_y = int(math.ceil(width * abs(math.sin(math.radians(angle))) / 2.0)) + 1
    box = (pad_x, pad_y, width - pad_x, height - pad_y)
    return low.crop(box), (high.crop(box) if high is not None else None)


def _scale_pair(
    low: Image.Image,
    high: Image.Image | None,
    rng: np.random.Generator,
    max_scale: float,
    side: int,
) -> tuple[Image.Image, Image.Image | None]:
    """Resize both frames by the same factor, never below the crop side."""
    factor = float(1.0 + rng.uniform(-max_scale, max_scale))
    width, height = low.size
    smallest = min(width, height)
    if side > 0:
        factor = max(factor, side / smallest)
    if abs(factor - 1.0) < 1e-6:
        return low, high
    size = (max(1, int(round(width * factor))), max(1, int(round(height * factor))))
    return low.resize(size, Image.Resampling.BILINEAR), (
        high.resize(size, Image.Resampling.BILINEAR) if high is not None else None
    )


def _photometric(
    low: Image.Image,
    high: Image.Image | None,
    rng: np.random.Generator,
    aug: PairedAugment,
) -> tuple[Image.Image, Image.Image | None]:
    """One per-channel affine, drawn once, applied to both frames.

    The contrast pivot is the dark frame's own mean and it is used for the bright
    frame too: taking each frame's own mean would move the two frames apart and
    turn a paired sample into a semi-unpaired one.
    """
    low_array = np.asarray(low, dtype=np.float32)
    mean = low_array.reshape(-1, low_array.shape[-1]).mean(axis=0)
    contrast = 1.0 + float(rng.uniform(-aug.contrast, aug.contrast)) if aug.contrast > 0 else 1.0
    brightness = 1.0 + float(rng.uniform(-aug.brightness, aug.brightness)) if aug.brightness > 0 else 1.0
    if aug.colour > 0:
        gains = 1.0 + rng.uniform(-aug.colour, aug.colour, size=mean.shape).astype(np.float32)
    else:
        gains = np.ones_like(mean)
    scale = (contrast * brightness * gains).astype(np.float32)
    shift = (mean * (1.0 - contrast) * brightness * gains).astype(np.float32)

    def apply(image: Image.Image) -> Image.Image:
        array = np.asarray(image, dtype=np.float32)
        out = array * scale + shift
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    return apply(low), (apply(high) if high is not None else None)


def _augment_paired(
    low: Image.Image,
    high: Image.Image | None,
    rng: np.random.Generator,
    aug: PairedAugment,
    crop_size: int | None = None,
) -> tuple[Image.Image, Image.Image | None]:
    """Scale, rotate, crop, flip, then one photometric transform, for both frames.

    Geometric first so the photometric parameters are drawn from pixels that will
    actually be trained on, and every draw is made once per sample rather than
    once per frame.
    """
    side = int(crop_size or 0)
    if aug.scale > 0:
        low, high = _scale_pair(low, high, rng, aug.scale, side)
    if aug.rotate > 0:
        low, high = _rotate_pair(low, high, rng, aug.rotate, side)
    if crop_size is not None:
        # A fixed crop is what makes a batch a rectangle. If the geometry above
        # left the frame smaller than that in either direction, bring it back up
        # rather than handing the collate function two different shapes.
        smallest = min(low.size)
        if smallest < crop_size:
            factor = crop_size / smallest
            size = (max(crop_size, int(round(low.size[0] * factor))), max(crop_size, int(round(low.size[1] * factor))))
            low = low.resize(size, Image.Resampling.BILINEAR)
            if high is not None:
                high = high.resize(size, Image.Resampling.BILINEAR)
        low, high = _random_crop(low, high, crop_size, rng)
    if aug.flip > 0 and rng.random() < aug.flip:
        low = low.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if high is not None:
            high = high.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if aug.brightness > 0 or aug.contrast > 0 or aug.colour > 0:
        low, high = _photometric(low, high, rng, aug)
    return low, high


def _augment(
    low: Image.Image,
    high: Image.Image | None,
    rng: np.random.Generator,
    flip_probability: float,
    brightness_range: float,
) -> tuple[Image.Image, Image.Image | None]:
    """The single-image case: flip and brightness only, no geometry."""
    return _augment_paired(
        low,
        high,
        rng,
        PairedAugment(flip=flip_probability, brightness=brightness_range),
        crop_size=None,
    )


class LOLPairDataset(Dataset):
    """Dark/bright pairs from LOL.

    Args:
        root: Directory holding ``<split>/low`` and ``<split>/high``.
        split: ``our485`` or ``eval15``.
        image_size: Square side to resize to, or ``None`` for native size.
        augment: Apply flip and brightness jitter.
        flip_probability: Probability of a horizontal flip.
        brightness_range: Maximum relative brightness change (0.1 = 10 percent).
        seed: Base seed; the sample index is mixed in, so the jitter is
            reproducible and independent of the loader's worker count.
        crop_size: Side of a random square crop taken from the native frame,
            applied to both frames of the pair. ``None`` keeps the whole frame.
            Stage 2 trains on crops, so a 600x400 frame is not squashed into a
            square and the pixel scale the detector will see is preserved.
        stems: Restrict the dataset to these stems, in this order. This is how the
            440/45 split is applied: the directory holds all 485 pairs, and the
            dataset is handed the half it is allowed to see.
    """

    def __init__(
        self,
        root: Path,
        split: str,
        image_size: int | None = 256,
        augment: bool = True,
        flip_probability: float = 0.5,
        brightness_range: float = 0.1,
        seed: int = 0,
        crop_size: int | None = None,
        stems: Sequence[str] | None = None,
        augment_params: "PairedAugment | None" = None,
    ) -> None:
        self.low_dir = root / split / "low"
        self.high_dir = root / split / "high"
        self.image_size = image_size
        self.crop_size = crop_size
        self.augment = augment
        self.flip_probability = flip_probability
        self.brightness_range = brightness_range
        self.augment_params = augment_params or PairedAugment(
            flip=flip_probability, brightness=brightness_range
        )
        self.seed = seed
        self.requested_stems = None if stems is None else tuple(stems)
        #: Which epoch's augmentation this dataset hands out. The per-sample RNG is
        #: keyed on the seed, the sample index and this counter, so the same frame is
        #: a different crop in every epoch, and every family training the same epoch
        #: sees the same crop. The trainer sets it at the start of each epoch.
        self.epoch = 0

        low_files = {path.stem: path for path in _list_images(self.low_dir)}
        high_files = {path.stem: path for path in _list_images(self.high_dir)}
        common = sorted(set(low_files) & set(high_files))
        if not common:
            raise ValueError(f"no dark/bright pair matches in {root / split}")
        missing = sorted(set(low_files) ^ set(high_files))
        if missing:
            raise ValueError(
                f"{len(missing)} file(s) in {root / split} have no counterpart, "
                f"for example {missing[:5]}"
            )
        if self.requested_stems is not None:
            wanted = set(self.requested_stems)
            missing = sorted(wanted - set(common))
            if missing:
                raise ValueError(
                    f"{len(missing)} requested stem(s) are not in {root / split}, "
                    f"for example {missing[:5]}. The train/validation split file does not "
                    "match the data on disk; regenerate it with scripts/make_lol_split.py."
                )
            common = [stem for stem in common if stem in wanted]
            if not common:
                raise ValueError(f"the requested stems leave {root / split} empty")
        self.stems: list[str] = common
        self._low_files = low_files
        self._high_files = high_files

    def __len__(self) -> int:
        return len(self.stems)

    def set_epoch(self, epoch: int) -> None:
        """Choose which epoch's augmentation this dataset hands out.

        Args:
            epoch: The epoch about to be trained, as the trainer counts it.

        The draws are a function of ``(seed, sample index, epoch)``, so changing the
        epoch changes the crop, the rotation, the scale, the flip and the photometric
        parameters of every sample, while two runs given the same epoch and seed get
        identical batches. Without this the augmentation was a constant per sample:
        epoch 100 trained on the same 440 augmented views as epoch 1.
        """
        self.epoch = int(epoch)

    def _rng(self, index: int) -> np.random.Generator:
        """The per-sample generator, distinct per sample and per epoch.

        The three strides are distinct primes so that no (index, epoch) pair can
        collide with another one, which an additive mix without them can do.
        """
        return np.random.default_rng(epoch_seed(self.seed, self.epoch) + index * 7_919)

    def __getitem__(self, index: int) -> dict[str, Any]:
        stem = self.stems[index]
        with open_image(self._low_files[stem], mode="RGB") as low_image, open_image(
            self._high_files[stem], mode="RGB"
        ) as high_image:
            low = low_image.convert("RGB")
            high = high_image.convert("RGB")
            if self.crop_size is not None or self.augment:
                rng = self._rng(index)
                if self.augment:
                    low, high = _augment_paired(
                        low, high, rng, self.augment_params, crop_size=self.crop_size
                    )
                elif self.crop_size is not None:
                    low, high = _random_crop(low, high, self.crop_size, rng)
            return {
                "low": _to_tensor(low, self.image_size),
                "high": _to_tensor(high, self.image_size),
                "name": stem,
            }


class ExDarkImageDataset(Dataset):
    """Unpaired low-light images from a converted ExDark split.

    Args:
        root: Converted dataset root (holds ``images/<split>``).
        split: ``train``, ``val`` or ``test``.
        image_size: Square side to resize to, or ``None`` for native size.
        augment: Apply flip and brightness jitter.
    """

    def __init__(
        self,
        root: Path,
        split: str = "train",
        image_size: int | None = 256,
        augment: bool = True,
        flip_probability: float = 0.5,
        brightness_range: float = 0.1,
        seed: int = 0,
    ) -> None:
        self.files = _list_images(root / "images" / split)
        self.image_size = image_size
        self.augment = augment
        self.flip_probability = flip_probability
        self.brightness_range = brightness_range
        self.seed = seed
        #: The same epoch counter as :class:`LOLPairDataset`, so an unpaired run is
        #: not stuck on one fixed augmentation either.
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.files)

    def set_epoch(self, epoch: int) -> None:
        """Choose which epoch's augmentation this dataset hands out."""
        self.epoch = int(epoch)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.files[index]
        with open_image(path, mode="RGB") as image:
            picture = image
            if self.augment:
                rng = np.random.default_rng(epoch_seed(self.seed, self.epoch) + index * 7_919)
                picture, _ = _augment(
                    picture, None, rng, self.flip_probability, self.brightness_range
                )
            return {"image": _to_tensor(picture, self.image_size), "name": path.stem}


class _SeedWorkers:
    """Seed each loader worker deterministically from the run's seed and the worker id.

    A class rather than a closure, because ``worker_init_fn`` is handed to every worker process
    and a process that is started by ``spawn`` - which is the default on Windows, the machine
    this project runs on - has to be able to pickle it. A closure cannot be pickled, so with
    ``num_workers: 2`` the loader failed at its first batch with "Can't pickle local object
    '_worker_init.<locals>.initialise'". Under ``fork`` nothing is pickled, which is why a
    Linux test suite never saw it.
    """

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)

    def __call__(self, worker_id: int) -> None:
        import random

        worker_seed = self.seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)


def _worker_init(seed: int) -> Callable[[int], None]:
    """Seed each worker deterministically (matters on Windows, where workers spawn)."""
    return _SeedWorkers(seed)


def build_lol_loader(
    cfg: Config,
    split: str = "our485",
    *,
    batch_size: int = 8,
    image_size: int | None = 256,
    shuffle: bool = True,
    augment: bool = True,
    logger: logging.Logger | None = None,
    crop_size: int | None = None,
    seed: int | None = None,
    stems: Sequence[str] | None = None,
    augment_params: PairedAugment | None = None,
) -> DataLoader:
    """Build a DataLoader over LOL pairs.

    ``crop_size`` takes a random square crop from each frame instead of resizing
    it; ``seed`` overrides ``cfg.seed`` as the base seed of the augmentation, so
    a Stage 2 run's seed also controls its jitter; ``stems`` restricts the
    dataset to one half of the train/validation split.
    """
    dataset = LOLPairDataset(
        cfg.paths.lol_root,
        split,
        image_size=image_size,
        augment=augment,
        seed=cfg.seed if seed is None else seed,
        crop_size=crop_size,
        stems=stems,
        augment_params=augment_params,
    )
    if logger is not None:
        logger.info("LOL %s: %d pairs", split, len(dataset))
    base_seed = cfg.seed if seed is None else seed
    # The shuffle order is a function of (seed, epoch) and of nothing else, so it does not
    # depend on how many draws the augmentation happened to make first, on how many
    # workers there are, or on how many epochs an earlier session already ran. That last
    # one is what makes a resumed run the same run: see EpochRandomSampler.
    sampler = EpochRandomSampler(dataset, base_seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_worker_init(base_seed),
        drop_last=False,
    )


def build_exdark_loader(
    cfg: Config,
    split: str = "train",
    *,
    batch_size: int = 8,
    image_size: int | None = 256,
    shuffle: bool = True,
    augment: bool = True,
    logger: logging.Logger | None = None,
) -> DataLoader:
    """Build a DataLoader over unpaired ExDark images."""
    dataset = ExDarkImageDataset(
        cfg.paths.exdark_yolo,
        split,
        image_size=image_size,
        augment=augment,
        seed=cfg.seed,
    )
    if logger is not None:
        logger.info("ExDark %s: %d images", split, len(dataset))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=EpochRandomSampler(dataset, cfg.seed) if shuffle else None,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_worker_init(cfg.seed),
        drop_last=False,
    )
