"""Configuration loading.

The pipeline is driven by two YAML files: ``configs/base.yaml`` (machine-wide
settings) and a stage file such as ``configs/stage1.yaml`` that extends it.

Design rules:

* Every key is validated. An unknown key raises :class:`ConfigError`, so a typo
  in a YAML file can never be silently ignored and quietly change a result.
* Relative paths are resolved against the project root, never against the
  current working directory, so a script behaves the same from VS Code, from
  PowerShell and from Git Bash.
* Any value can be overridden from the command line with
  ``--override section.key=value``, which keeps experiments reproducible: the
  effective configuration is written into every run directory.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Union, get_args, get_origin, get_type_hints

import yaml
from src.constants import FAMILIES

__all__ = [
    "ArchiveSpec",
    "BaselineConfig",
    "Config",
    "ConfigError",
    "ConversionConfig",
    "DataCardConfig",
    "DataConfig",
    "ExdarkConfig",
    "ExpectedTotals",
    "LoggingConfig",
    "LolConfig",
    "ModelSpec",
    "EvaluationConfig",
    "OutputsConfig",
    "PathsConfig",
    "PreprocessSpec",
    "AugmentationConfig",
    "BenchmarkConfig",
    "EarlyStoppingConfig",
    "OptimizerConfig",
    "Stage2Config",
    "Stage3Config",
    "Stage4Config",
    "AblationConfig",
    "DiscriminatorConfig",
    "GuardConfig",
    "RestorationConfig",
    "RestorationDataConfig",
    "RestorationLossConfig",
    "RestorationOptimizerConfig",
    "FigureConfig",
    "load_config",
]


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or incomplete."""


@dataclass(frozen=True)
class LoggingConfig:
    """How much the scripts print and whether they print to the console."""

    level: str
    console: bool


@dataclass(frozen=True)
class OutputsConfig:
    """Where results are written."""

    root: Path
    runs_subdir: str

    @property
    def runs_root(self) -> Path:
        return self.root / self.runs_subdir


@dataclass(frozen=True)
class PathsConfig:
    """One knob, everything else derived, so a single override relocates all data."""

    data_root: Path

    @property
    def lol_root(self) -> Path:
        """Directory holding ``our485/`` and ``eval15/`` after extraction."""
        return self.data_root / "raw" / "lol" / "lol_dataset"

    @property
    def exdark_raw(self) -> Path:
        """Root of the downloaded ExDark mirror (holds ``JPEGImages/``)."""
        return self.data_root / "raw" / "exdark"

    @property
    def manifest(self) -> Path:
        """SHA-256 manifest of the downloaded data (written by scripts/make_manifest.py)."""
        return self.data_root / "manifest.json"

    @property
    def exdark_yolo(self) -> Path:
        """YOLO-format ExDark in the 12-class ExDark label space."""
        return self.data_root / "processed" / "exdark_yolo"

    @property
    def exdark_coco(self) -> Path:
        """The same images with labels remapped into COCO-80 space."""
        return self.data_root / "processed" / "exdark_yolo_coco80"


@dataclass(frozen=True)
class ExpectedTotals:
    """Official ExDark totals that verification compares the download against."""

    images: int
    boxes: int
    train_images: int
    val_images: int
    test_images: int
    per_class_images: dict[str, int]


@dataclass(frozen=True)
class LolConfig:
    """Where LOL comes from and how many pairs to expect."""

    hf_repo: str
    hf_repo_type: str
    zip_filename: str
    expected_pairs: dict[str, int]


@dataclass(frozen=True)
class ArchiveSpec:
    """One downloadable copy of the authors' ExDark annotation archive.

    ``md5`` and ``size`` are checked after the download, so a page that returns
    an error document, a truncated file or a different release cannot pass for
    the annotations the thesis claims to use.
    """

    url: str
    filename: str
    md5: str
    size: int


@dataclass(frozen=True)
class ExdarkConfig:
    """Where ExDark comes from, and what the download must contain."""

    hf_repo: str
    hf_repo_type: str
    hf_fallback_repos: tuple[str, ...]
    images_subdir: str
    annotation_files: dict[str, str]
    classlist_url: str
    classlist_filename: str
    expected: ExpectedTotals
    #: ``auto`` uses the authors' release when it is present and the mirror
    #: otherwise; ``official`` and ``mirror`` force one of the two.
    annotations_source: str = "auto"
    #: Folder the authors' ``ExDark_Annno`` tree is extracted into, below the raw root.
    official_annotations_subdir: str = "ExDark_Annno"
    #: Tried in order when the official archive has to be fetched.
    official_archives: tuple[ArchiveSpec, ...] = ()
    #: Committed list of frames taken out of one split because they duplicate a frame in
    #: another (``src/data/exclusions.py``). Relative to the project root; empty means no
    #: exclusions, which is not what this repository's configurations use.
    exclusions_file: str = "configs/exdark_excluded_images.json"


@dataclass(frozen=True)
class DataConfig:
    """Dataset vocabulary and locations within the raw data."""

    classes: tuple[str, ...]
    coco_class_map: dict[str, str]
    split_map: dict[int, str]
    lol: LolConfig
    exdark: ExdarkConfig


@dataclass(frozen=True)
class ConversionConfig:
    """How ExDark annotations are turned into YOLO label files."""

    clip_boxes: bool
    image_mode: str
    sample_count: int
    sample_seed: int


@dataclass(frozen=True)
class DataCardConfig:
    """Sampling for the descriptive statistics."""

    sample_size: int
    brightness_bins: int


@dataclass(frozen=True)
class ModelSpec:
    """One detector to evaluate."""

    name: str
    weights: str
    role: str


@dataclass(frozen=True)
class BaselineConfig:
    """Protocol A: a frozen COCO-pretrained detector on raw ExDark."""

    split: str
    imgsz: int
    conf: float
    iou: float
    batch: int
    models: tuple[ModelSpec, ...]
    #: Detections kept per image. Defaults to 1000, which is what the protocol uses,
    #: so a config written before this key existed still loads and behaves the same.
    max_det: int = 1000


@dataclass(frozen=True)
class PreprocessSpec:
    """One preprocessing variant applied before detection.

    Only ``name`` is required; the other values are used by the variant that
    needs them, so ``- name: none`` stays a one-word entry in the configuration.
    """

    name: str
    gamma: float = 0.6
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8


@dataclass(frozen=True)
class EvaluationConfig:
    """How the baseline is scored: uncertainty, strata and preprocessing variants."""

    preprocessing: tuple[PreprocessSpec, ...]
    bootstrap_iterations: int
    bootstrap_confidence: float
    bootstrap_seed: int
    brightness_bins: tuple[float, ...]
    size_bins: tuple[float, ...]
    cross_check_tolerance: float
    confusion_confidence: float = 0.25
    strata_bootstrap_iterations: int = 100

    @property
    def variant_names(self) -> tuple[str, ...]:
        """The configured preprocessing names, in order."""
        return tuple(spec.name for spec in self.preprocessing)


@dataclass(frozen=True)
class EarlyStoppingConfig:
    """Stop when the validation metric stops improving.

    Patience is counted in epochs without an improvement larger than
    ``min_delta``. The metric is the validation number the run is judged on, not
    the training loss, because a detector can keep lowering its training loss long
    after its validation mAP has peaked.
    """

    enabled: bool = True
    patience: int = 15
    min_delta: float = 0.001
    metric: str = "map50_95"


@dataclass(frozen=True)
class OptimizerConfig:
    """Optimiser, schedule and the regularisers that fight overfitting."""

    name: str = "AdamW"
    lr0: float = 0.001
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: float = 3.0
    schedule: str = "cosine"
    ema: bool = True
    ema_decay: float = 0.9999
    grad_clip_norm: float = 10.0


@dataclass(frozen=True)
class AugmentationConfig:
    """The augmentation block, named rather than left to library defaults."""

    mosaic: float = 1.0
    mixup: float = 0.1
    scale: float = 0.5
    translate: float = 0.1
    fliplr: float = 0.5
    flipud: float = 0.0
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4


@dataclass(frozen=True)
class RestorationLossConfig:
    """The weights of the three objectives. One block, read per family.

    ``ae`` uses ``l1`` and ``ssim``; ``vae`` adds ``beta_kl``; ``gan`` uses the same
    ``l1`` and ``ssim`` and adds ``perceptual`` and ``adversarial``. The reconstruction
    term is not optional for any family - the GAN's objective is nested inside the
    autoencoder's - and a weight a family does not use is ignored, so the block stays
    one place to look rather than three that can drift.
    """

    l1: float = 1.0
    ssim: float = 1.0
    #: Weight of the KL term (VAE only), on a KL summed over the latent dimensions.
    #: 1.5e-4 puts the KL at about 10 percent of the loss at initialisation on this
    #: latent (128 x 32 x 32 elements); ``configs/stage2.yaml`` carries the
    #: measurement, and every run records the share it actually got.
    beta_kl: float = 0.00015
    perceptual: float = 0.1
    adversarial: float = 0.1
    perceptual_pretrained: bool = True
    perceptual_layers: tuple[str, ...] = ("relu1_2", "relu2_2", "relu3_3", "relu4_3")


@dataclass(frozen=True)
class DiscriminatorConfig:
    """The PatchGAN of the GAN family. Not part of the parameter budget."""

    patch: int = 70
    channels: tuple[int, ...] = (64, 128, 256, 512)
    layers: int = 3


#: The paired-augmentation defaults, in one place. ``RestorationDataConfig`` here and
#: ``PairedAugment`` in src/data/datamodule.py describe the same recipe: the config dataclass is
#: what the YAML fills, and PairedAugment is what the loader applies when it is built without one.
#: Two copies of these defaults means the recipe depends on which object was built, and a change
#: to one of them would leave the other reporting the old recipe in the run summary.
AUGMENTATION_DEFAULTS: dict[str, float] = {
    "flip": 0.5,
    "brightness": 0.1,
    "contrast": 0.0,
    "colour": 0.0,
    "rotate": 0.0,
    "scale": 0.0,
}


@dataclass(frozen=True)
class RestorationDataConfig:
    """Where the restoration training reads its pairs from.

    The 485 pairs are split once into train and validation by
    ``configs/lol_split_440_45.json``; ``eval15`` is the test set and is named
    here only so the trainer can check that it never opens it.
    """

    #: Directory the split is taken from: all 485 pairs live here.
    train_split: str = "our485"
    #: The same directory. The two halves are separated by ``split_file``, not by
    #: two different folders, because LOL ships one training folder.
    val_split: str = "our485"
    #: The committed 440/45 split. Empty means "generate deterministically".
    split_file: str = "configs/lol_split_440_45.json"
    #: Pairs held out for validation when the split has to be generated.
    val_count: int = 45
    #: Seed of the split. Fixed, and deliberately not a training seed. This is the only
    #: copy of the number: ``src/data/lol_split.py`` takes it as an argument, and the run
    #: summary records the seed and the fingerprint of the halves it produced.
    split_seed: int = 20261212
    #: The held-out test set. Read only by scripts/evaluate_stage2.py.
    test_split: str = "eval15"
    patch_size: int = 256
    #: Side to resize the validation frames to, or 0 for their native size. Native
    #: is the default because PSNR on a resized frame is not the number the LOL
    #: papers report.
    eval_size: int = 0
    flip: float = AUGMENTATION_DEFAULTS["flip"]
    brightness: float = AUGMENTATION_DEFAULTS["brightness"]
    #: The stronger paired augmentation. Every one of these is applied once per
    #: pair and identically to both frames, so the correspondence survives; they
    #: default to 0, which is the recipe ``configs/stage2.yaml`` still uses.
    contrast: float = AUGMENTATION_DEFAULTS["contrast"]
    colour: float = AUGMENTATION_DEFAULTS["colour"]
    rotate: float = AUGMENTATION_DEFAULTS["rotate"]
    scale: float = AUGMENTATION_DEFAULTS["scale"]


@dataclass(frozen=True)
class RestorationOptimizerConfig:
    """Optimiser and schedule for the restoration training.

    Separate from :class:`OptimizerConfig` because the numbers are different: the
    proposal fixes a peak learning rate of 1e-4 for the restoration networks,
    while the detection-training block in the same file is written for a
    detector's head. Sharing one block would mean one of the two stages silently
    inherits the other's learning rate.
    """

    name: str = "AdamW"
    lr0: float = 0.0001
    lrf: float = 0.01
    weight_decay: float = 0.0001
    warmup_epochs: float = 1.0
    schedule: str = "cosine"
    ema: bool = True
    ema_decay: float = 0.999
    grad_clip_norm: float = 1.0


@dataclass(frozen=True)
class GuardConfig:
    """The divergence guard: stop a run only when it has gone wrong.

    This is deliberately **not** early stopping on a plateau. The comparison
    between the three families is only fair if every one of them is trained for
    the same number of epochs, so the reported checkpoint is the last one of the
    configured budget, not the best one of a run that happened to stop early.
    The guard exists for the runs that are not results: a NaN loss, a loss that
    explodes, or a validation metric that collapses and stays collapsed. When it
    fires the run is marked incomplete and its numbers are not comparable.
    """

    enabled: bool = True
    #: Stop after this many consecutive epochs with a non-finite loss.
    nonfinite_patience: int = 2
    #: Stop when the training loss exceeds this multiple of its best value.
    explosion_factor: float = 10.0
    #: Consecutive epochs the validation PSNR may sit this many dB below its best
    #: before the run counts as collapsed.
    collapse_drop_db: float = 5.0
    collapse_patience: int = 10


@dataclass(frozen=True)
class AblationConfig:
    """Configured-but-not-run variants, so an ablation is a flag and not a fork."""

    #: KL weights for the VAE ablation. The first entry is the one the comparison
    #: uses; the other two are a factor of five down and up, run only when asked for
    #: with --beta-kl.
    beta_kl: tuple[float, ...] = (0.00015, 0.00003, 0.00075)


@dataclass(frozen=True)
class RestorationConfig:
    """Everything the restoration trainer reads. Stage 1 does not use it."""

    families: tuple[str, ...] = FAMILIES
    seeds: tuple[int, ...] = (0, 1, 2)
    epochs: int = 100
    batch: int = 8
    eval_batch: int = 8
    channels: tuple[int, ...] = (32, 64, 128)
    attention: bool = True
    #: Spatial dropout on the shared bottleneck, 0 for off. It adds no parameters,
    #: so the three families stay inside the same parity budget, and it is in the
    #: trunk they all share, so no family gets a different regulariser.
    dropout: float = 0.0
    param_tolerance: float = 0.05
    #: Mixed precision. False by default: on a T4 it cost the run its stability
    #: (gradient norms 21 to 253 against 0.65 to 1.21 in fp32) and bought no
    #: measurable time (epochs within noise of each other). See configs/stage2.yaml.
    amp: bool = False
    #: Ask PyTorch for reproducible kernels and seed every worker from the run
    #: seed. On by default: a paper's numbers have to survive a re-run.
    determinism: bool = True
    eval_lpips: bool = True
    lpips_net: str = "alex"
    preview_images: int = 4
    data: RestorationDataConfig = field(default_factory=RestorationDataConfig)
    optimizer: RestorationOptimizerConfig = field(default_factory=RestorationOptimizerConfig)
    #: The metric the best-by-validation checkpoint is recorded against. It never
    #: decides how long a run is; see :class:`GuardConfig`.
    selection_metric: str = "psnr"
    guard: GuardConfig = field(default_factory=GuardConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)
    loss: RestorationLossConfig = field(default_factory=RestorationLossConfig)
    discriminator: DiscriminatorConfig = field(default_factory=DiscriminatorConfig)


@dataclass(frozen=True)
class Stage2Config:
    """Everything Stage 2 training will read. Stage 1 does not use it."""

    epochs: int = 100
    batch: int = 8
    imgsz: int = 640
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    #: The restoration training (this stage). The block above is the
    #: detector-training recipe that the later detector-aware stage reuses.
    restoration: RestorationConfig = field(default_factory=RestorationConfig)


@dataclass(frozen=True)
class Stage3Config:
    """Everything Stage 3 reads: the frozen detector on restored ExDark frames.

    The detector's own settings are deliberately not here. They come from
    ``baseline``, the block Stage 1 measured with, so a restored row cannot be
    produced at a different image size, confidence threshold or detection cap than
    the raw row it is compared against.
    """

    #: Which checkpoint of a Stage 2 run to measure: ``last`` (the primary result,
    #: the end of the fixed epoch budget) or ``best`` (best by validation PSNR).
    checkpoint: str = "last"
    #: Images per cached chunk. A chunk is the unit of resume: a session that dies
    #: loses at most the chunk it was in, and a chunk that exists is never redone.
    chunk_images: int = 512
    #: Reuse the cached chunks of an earlier attempt instead of recomputing them.
    resume: bool = True
    #: Largest frame, in pixels, the restoration network is run on at native
    #: resolution. ExDark holds a few frames far larger than the 640x480 majority
    #: (3000x4000, 3264x2448), and a U-Net forward pass at 12 megapixels needs
    #: several gigabytes that a free GPU session does not have. A frame above this
    #: limit is restored at native resolution in overlapping tiles (never downscaled),
    #: so every frame is scored through the same pixel path; the count is reported in
    #: every row. 4 MP is 2048x2048. 0 disables tiling.
    max_restore_pixels: int = 4194304
    #: Longest side a frame may keep before it is preprocessed or restored, in pixels.
    #: One documented size for every frame in every arm, so a row never mixes restorations
    #: made at different scales. Frames above it are **downscaled, never cropped**, and the
    #: ground-truth boxes are scaled by the same factor. 640 is the detector's own ``imgsz``,
    #: which is the size the frame would be letterboxed to anyway. 0 keeps native sizes,
    #: which is what every Stage 1 and baseline call does.
    working_size: int = 640
    #: Alpha values for the dose-response rows. The detector is shown
    #: ``alpha * restored + (1 - alpha) * raw``, so the sweep turns a binary "did
    #: restoration help" into a curve and separates "this restorer's output is wrong"
    #: from "any change to the frame hurts". ``1.0`` is the plain restored row and is
    #: measured as that row, never as a second one, so a sweep cannot duplicate the
    #: headline. Ascending, no duplicates, each in ``(0, 1]``; empty disables the sweep.
    blend_alphas: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    #: Mixed precision for the restoration pass on a GPU, as in Stage 2 training.
    #: Recorded in every row, because it is part of the recipe.
    amp: bool = False
    #: Re-score the row's own detections with Ultralytics' matcher and AP code, so
    #: a restored row shows it was scored exactly as the baseline rows were.
    metric_cross_check: bool = True


@dataclass(frozen=True)
class Stage4Config:
    """Everything Stage 4/5 reads: the statistics on the measured rows.

    Nothing here touches the data or the detector. These are the numbers the analysis
    is allowed to use, kept in a file so a reported interval can be reproduced from the
    configuration rather than from memory.
    """

    #: Bootstrap resamples behind every interval. The proposal asks for 1,000.
    iterations: int = 1000
    #: Coverage of those intervals.
    confidence: float = 0.95
    #: Two-sided level the Holm-adjusted p-values are judged against.
    alpha: float = 0.05
    #: Fewest paired units a signed-rank test is run on. Six is the first count whose
    #: exact two-sided p can fall below 0.05; below that the analysis says so instead.
    min_pairs: int = 6
    #: Fewest points a transfer-coefficient slope is reported for. Three families at
    #: one seed each is the smallest set that can be a slope at all.
    transfer_min_points: int = 3


@dataclass(frozen=True)
class Stage6Config:
    """Protocol B: the detector trained on ExDark, once per arm and per detector.

    Everything about the training itself - epochs, batch, image size, patience, weight
    decay, augmentation - comes from ``stage2``'s detector block, which was written for
    this stage. What lives here is only the run set and the few choices the restoration
    stages never had to make.
    """

    #: Which arms train the detector. ``none`` is the original frames; ``gamma`` and
    #: ``clahe`` are the two training-free brightenings, available but off by default:
    #: protocol A already answers the preprocessing question on a frozen detector, and
    #: each extra arm here is a full detector training run. A name must appear in
    #: ``evaluation.preprocessing``, so the same arm cannot mean two different recipes.
    arms: tuple[str, ...] = ("none",)
    #: Which restoration families train behind the detector. Each resolves to the newest
    #: finished Stage 2 run of that family at ``restoration_seed``. Empty trains the
    #: control arms only.
    families: tuple[str, ...] = FAMILIES
    #: Which Stage 2 seed's checkpoints the restoration arms are trained behind. One seed
    #: per family keeps protocol B's cost at one training run per family.
    restoration_seed: int = 0
    #: Which detectors to train, by name from ``baseline.models``. The grid trains the
    #: primary detector only; the reference detector is one entry away and doubles the cost.
    models: tuple[str, ...] = ("yolo26s",)
    #: Detector-training seeds. One fixed seed per run, recorded in that run's metadata.
    seeds: tuple[int, ...] = (0,)
    #: Which checkpoint of a trained run is evaluated on the test split: ``best`` (the
    #: epoch with the best validation mAP, which is what early stopping keeps) or ``last``
    #: (the epoch training stopped at).
    checkpoint: str = "best"
    #: Delete an arm's materialised frames once its detector has finished training. The
    #: tree is rebuilt from the source frames on the next attempt - a few minutes per
    #: restoration arm - and keeping every arm needs roughly 2 GB each at 640 px.
    keep_frames: bool = False
    #: Mixed precision for the detector's training pass, on a GPU.
    amp: bool = True
    #: cuDNN deterministic kernels and a fixed seed, as everywhere else in this project.
    determinism: bool = True


@dataclass(frozen=True)
class BenchmarkConfig:
    """How the latency benchmark runs.

    Batch 1 and a short warmup, because that is the setting the thesis reports and
    because a 6 GB laptop card cannot take a large batch at 640 px.
    """

    images: int = 50
    warmup: int = 3
    repeats: int = 3
    devices: tuple[str, ...] = ("cuda", "cpu")


@dataclass(frozen=True)
class FigureConfig:
    """Switches for the figures that need a detector run of their own."""

    detection_grid_scenes: int = 4
    detection_grid_confidence: float = 0.25
    detection_grid_seed: int = 0


@dataclass(frozen=True)
class Config:
    """The fully validated configuration for one run."""

    project_root: Path
    source_path: Path
    stage: str
    seed: int
    device: str
    num_workers: int
    logging: LoggingConfig
    outputs: OutputsConfig
    paths: PathsConfig
    data: DataConfig
    conversion: ConversionConfig
    data_card: DataCardConfig
    baseline: BaselineConfig
    evaluation: EvaluationConfig
    benchmark: BenchmarkConfig
    figures: FigureConfig
    stage2: Stage2Config
    stage3: Stage3Config
    stage4: Stage4Config
    stage6: Stage6Config
    merged: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serialisable snapshot of the effective config."""
        return _to_plain(self.merged)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - depends on user input
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level, got {type(loaded).__name__}")
    return loaded


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``override`` into ``base`` in place, recursing into nested mappings."""
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _apply_override(tree: dict[str, Any], item: str) -> None:
    """Apply one ``a.b.c=value`` override, parsing the value as YAML."""
    if "=" not in item:
        raise ConfigError(f"--override expects key=value, got {item!r}")
    dotted, _, raw_value = item.partition("=")
    keys = [part for part in dotted.strip().split(".") if part]
    if not keys:
        raise ConfigError(f"--override has an empty key: {item!r}")
    node = tree
    for key in keys[:-1]:
        child = node.get(key)
        if child is None:
            child = {}
            node[key] = child
        if not isinstance(child, dict):
            raise ConfigError(f"--override {item!r} goes through {key!r}, which is not a section")
        node = child
    try:
        node[keys[-1]] = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:
        raise ConfigError(f"--override {item!r} has an unparsable value: {exc}") from exc


def _coerce(value: Any, hint: Any, where: str) -> Any:
    """Convert a raw YAML value to the declared type, refusing anything ambiguous."""
    if dataclasses.is_dataclass(hint):
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}")
        return _build(hint, value, where)

    origin = get_origin(hint)

    if origin is tuple:
        item_hint = get_args(hint)[0]
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
        return tuple(_coerce(item, item_hint, f"{where}[{index}]") for index, item in enumerate(value))

    if origin is dict:
        key_hint, value_hint = get_args(hint)
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}")
        return {
            _coerce_key(key, key_hint, where): _coerce(item, value_hint, f"{where}.{key}")
            for key, item in value.items()
        }

    if origin in (Union, types.UnionType):
        options = [arg for arg in get_args(hint) if arg is not type(None)]
        if value is None:
            return None
        if len(options) != 1:  # pragma: no cover - only Optional is used here
            raise ConfigError(f"{where}: unsupported union type {hint!r}")
        return _coerce(value, options[0], where)

    if hint is Path:
        if not isinstance(value, (str, Path)):
            raise ConfigError(f"{where}: expected a path string, got {type(value).__name__}")
        return Path(value)

    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true/false, got {value!r}")
        return value

    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value

    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)

    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value

    return value


def _coerce_key(key: Any, hint: Any, where: str) -> Any:
    """Coerce a mapping key, accepting the string form of an integer key.

    YAML writes ``{1: train}`` and reads it back as ``{"1": "train"}``, so a
    configuration that was dumped into a run directory and reloaded from there
    would otherwise fail on every integer-keyed mapping. Only keys get this
    treatment: a value is still required to have the type it declares.
    """
    if hint is int and isinstance(key, str) and key.strip().lstrip("+-").isdigit():
        return int(key)
    return _coerce(key, hint, f"{where} (key {key!r})")


def _build(cls: type, data: Mapping[str, Any], where: str) -> Any:
    """Build a frozen dataclass from a mapping, rejecting unknown and missing keys."""
    hints = get_type_hints(cls)
    names = {spec.name for spec in dataclasses.fields(cls)}

    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(
            f"{where}: unknown key(s) {', '.join(unknown)}. "
            f"Valid keys are: {', '.join(sorted(names))}"
        )

    kwargs: dict[str, Any] = {}
    missing: list[str] = []
    for spec in dataclasses.fields(cls):
        if spec.name in data:
            kwargs[spec.name] = _coerce(data[spec.name], hints[spec.name], f"{where}.{spec.name}")
        elif spec.default is dataclasses.MISSING and spec.default_factory is dataclasses.MISSING:
            missing.append(spec.name)
        # Fields with defaults are left out and take their declared default.

    if missing:
        raise ConfigError(f"{where}: missing required key(s) {', '.join(sorted(missing))}")
    return cls(**kwargs)


def _resolve_paths(obj: Any, root: Path) -> Any:
    """Return a copy of ``obj`` with every relative Path made absolute under ``root``."""
    if not dataclasses.is_dataclass(obj):
        return obj
    changes: dict[str, Any] = {}
    for spec in dataclasses.fields(obj):
        value = getattr(obj, spec.name)
        if isinstance(value, Path):
            changes[spec.name] = value if value.is_absolute() else (root / value).resolve()
        elif dataclasses.is_dataclass(value):
            changes[spec.name] = _resolve_paths(value, root)
    return dataclasses.replace(obj, **changes) if changes else obj


def _to_plain(value: Any) -> Any:
    """Convert dataclasses and Paths into plain Python for YAML/JSON output."""
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return {spec.name: _to_plain(getattr(value, spec.name)) for spec in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    return value


_TOP_LEVEL_KEYS = {
    "extends",
    "stage",
    "seed",
    "device",
    "num_workers",
    "logging",
    "outputs",
    "paths",
    "data",
    "conversion",
    "data_card",
    "baseline",
    "evaluation",
    "training",
    "benchmark",
    "figures",
    "stage2",
    "stage3",
    "stage4",
    "stage6",
}


def _read_with_parents(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    """Read a YAML file and merge in everything it extends, recursively.

    Stage 2 extends Stage 1, which extends ``base.yaml``, so a single level would
    silently drop the machine settings. A cycle is an error rather than a hang.

    Args:
        path: YAML file to read.
        seen: Files already visited on this branch, used to detect cycles.

    Returns:
        The merged mapping.
    """
    seen = seen or set()
    resolved = path.resolve()
    if resolved in seen:
        raise ConfigError(f"configuration files extend each other in a cycle: {resolved}")
    seen.add(resolved)
    raw = _read_yaml(resolved)
    parent_name = raw.pop("extends", None)
    merged: dict[str, Any] = {}
    if parent_name is not None:
        if not isinstance(parent_name, str):
            raise ConfigError(f"{resolved}: 'extends' must be a file name")
        merged = _read_with_parents(resolved.parent / parent_name, seen)
    _deep_merge(merged, raw)
    return merged


def config_fingerprint(cfg: "Config") -> str:
    """A sha256 over the fully resolved configuration.

    Two runs with the same fingerprint were configured identically, whatever the
    file on disk looked like. It is recorded in every run summary so a number can
    always be traced to the exact settings that produced it.
    """
    payload = json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def recipe_fingerprint(cfg: "Config") -> str:
    """A sha256 over the training recipe alone, with no machine-specific paths in it.

    ``config_fingerprint`` covers the whole resolved file, data roots and device
    included, so the same recipe on two machines has two fingerprints. This one
    covers the Stage 2 section only - the numbers a run is made of - so a run can
    say which recipe produced it, a resume can refuse a checkpoint from another
    recipe, and the approved recipe can be compared by value instead of by a
    handful of keys and a filename.
    """
    payload = json.dumps(dataclasses.asdict(cfg.stage2), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_config(
    path: str | Path,
    overrides: tuple[str, ...] | list[str] = (),
    *,
    project_root: Path | None = None,
) -> Config:
    """Load, merge, validate and resolve a configuration.

    Args:
        path: Path to a stage YAML file such as ``configs/stage1.yaml``.
        overrides: ``key=value`` strings applied last, e.g.
            ``("device=cpu", "paths.data_root=D:/data")``.
        project_root: The root relative paths are resolved against. Defaults to
            the parent of the ``configs`` directory holding ``path``. Pass it
            explicitly for a run's ``config.yaml`` snapshot, which sits in
            ``outputs/runs/<run>/`` and is two levels deeper than a real config
            file: without it, ``data`` would resolve under ``outputs/runs``.

    Returns:
        A fully validated, path-resolved :class:`Config`.

    Raises:
        ConfigError: on a missing file, an unknown key, a wrong type or a
            missing required key.
    """
    source = Path(path).resolve()
    merged = _read_with_parents(source)

    for item in overrides:
        _apply_override(merged, item)

    unknown = sorted(set(merged) - _TOP_LEVEL_KEYS)
    if unknown:
        raise ConfigError(
            f"{source}: unknown top-level key(s) {', '.join(unknown)}. "
            f"Valid keys are: {', '.join(sorted(_TOP_LEVEL_KEYS))}"
        )

    if project_root is None:
        project_root = source.parent.parent
    project_root = Path(project_root).resolve()
    stage = merged.get("stage")
    if not isinstance(stage, str) or not stage:
        raise ConfigError(f"{source}: 'stage' must be a non-empty string")

    def section(name: str) -> Any:
        if name not in merged:
            raise ConfigError(f"{source}: missing required section '{name}'")
        return merged[name]

    config = Config(
        project_root=project_root,
        source_path=source,
        stage=stage,
        seed=_coerce(merged["seed"], int, "seed"),
        device=_coerce(merged["device"], str, "device"),
        num_workers=_coerce(merged["num_workers"], int, "num_workers"),
        logging=_build(LoggingConfig, section("logging"), "logging"),
        outputs=_build(OutputsConfig, section("outputs"), "outputs"),
        paths=_build(PathsConfig, section("paths"), "paths"),
        data=_build(DataConfig, section("data"), "data"),
        conversion=_build(ConversionConfig, section("conversion"), "conversion"),
        data_card=_build(DataCardConfig, section("data_card"), "data_card"),
        baseline=_build(BaselineConfig, section("baseline"), "baseline"),
        evaluation=_build(EvaluationConfig, section("evaluation"), "evaluation"),
        benchmark=_build(BenchmarkConfig, merged.get("benchmark", {}), "benchmark"),
        figures=_build(FigureConfig, merged.get("figures", {}), "figures"),
        stage2=_build(Stage2Config, merged.get("stage2", {}), "stage2"),
        stage3=_build(Stage3Config, merged.get("stage3", {}), "stage3"),
        stage4=_build(Stage4Config, merged.get("stage4", {}), "stage4"),
        stage6=_build(Stage6Config, merged.get("stage6", {}), "stage6"),
        merged=merged,
    )

    if config.device.lower() not in {"cpu"} and not config.device.lower().startswith("cuda"):
        raise ConfigError(
            f"device must be 'cuda', 'cuda:N' or 'cpu', got {config.device!r}"
        )
    if config.conversion.image_mode not in {"hardlink", "copy"}:
        raise ConfigError(
            f"conversion.image_mode must be 'hardlink' or 'copy', got {config.conversion.image_mode!r}"
        )
    if config.stage3.checkpoint not in {"last", "best"}:
        raise ConfigError(
            f"stage3.checkpoint must be 'last' or 'best', got {config.stage3.checkpoint!r}"
        )
    if config.stage3.working_size != 0 and config.stage3.working_size < 640:
        raise ConfigError(
            "stage3.working_size must be 0 (native) or at least 640 px, got "
            f"{config.stage3.working_size}. The detector letterboxes every frame to a square "
            f"{config.baseline.imgsz} with scaleup on, so a working size below that would be "
            "downscaled here and upscaled straight back by the detector: the invented-pixel "
            "path the working size exists to avoid, plus one resample of detail lost for "
            "nothing."
        )
    if config.stage3.max_restore_pixels < 0:
        raise ConfigError(
            "stage3.max_restore_pixels must be 0 or positive, got "
            f"{config.stage3.max_restore_pixels}"
        )
    alphas = tuple(float(alpha) for alpha in config.stage3.blend_alphas)
    if len(set(alphas)) != len(alphas):
        raise ConfigError(f"stage3.blend_alphas has a repeated value: {alphas}")
    if list(alphas) != sorted(alphas):
        raise ConfigError(f"stage3.blend_alphas must be ascending, got {alphas}")
    for alpha in alphas:
        if not 0.0 < alpha <= 1.0:
            raise ConfigError(
                f"stage3.blend_alphas must all be in (0, 1], got {alpha}. 0 would be the "
                "raw frame, which the baseline rows already measure."
            )
    if config.stage3.chunk_images < 1:
        raise ConfigError(
            f"stage3.chunk_images must be at least 1, got {config.stage3.chunk_images}"
        )
    if config.stage4.iterations < 100:
        raise ConfigError(
            f"stage4.iterations must be at least 100, got {config.stage4.iterations}"
        )
    if not 0.5 < config.stage4.confidence < 1.0:
        raise ConfigError(
            f"stage4.confidence must be between 0.5 and 1, got {config.stage4.confidence}"
        )
    if not 0.0 < config.stage4.alpha < 1.0:
        raise ConfigError(f"stage4.alpha must be between 0 and 1, got {config.stage4.alpha}")
    if config.stage4.min_pairs < 2:
        raise ConfigError(f"stage4.min_pairs must be at least 2, got {config.stage4.min_pairs}")
    if config.stage4.transfer_min_points < 2:
        raise ConfigError(
            "stage4.transfer_min_points must be at least 2, got "
            f"{config.stage4.transfer_min_points}"
        )
    # Protocol B's run set is two lists in the config, so a mistake in one of them is a
    # run of the wrong arms rather than an error at the end of a day of training. Each
    # name is checked against the block it is resolved through, which is what makes the
    # check meaningful: a control arm names a preprocessing recipe, a family names a
    # Stage 2 family, a model names a detector the baseline already configured.
    known_arms = {spec.name for spec in config.evaluation.preprocessing}
    unknown_arms = [name for name in config.stage6.arms if name not in known_arms]
    if unknown_arms:
        raise ConfigError(
            f"stage6.arms names {', '.join(unknown_arms)}, which evaluation.preprocessing "
            f"does not define (it defines {', '.join(sorted(known_arms))}). A control arm "
            "is a preprocessing recipe, so an arm nothing can build is refused here rather "
            "than after its frames were materialised."
        )
    unknown_families = [name for name in config.stage6.families if name not in FAMILIES]
    if unknown_families:
        raise ConfigError(
            f"stage6.families names {', '.join(unknown_families)}, which this project does "
            f"not train (it trains {', '.join(FAMILIES)})."
        )
    known_models = {spec.name for spec in config.baseline.models}
    unknown_models = [name for name in config.stage6.models if name not in known_models]
    if unknown_models:
        raise ConfigError(
            f"stage6.models names {', '.join(unknown_models)}, which baseline.models does "
            f"not configure (it configures {', '.join(sorted(known_models))}). A trained "
            "detector has to be one the baseline already pinned, or its weights are not "
            "hash-verified before training starts."
        )
    if not config.stage6.models:
        raise ConfigError("stage6.models is empty, so no detector would be trained")
    if not config.stage6.seeds:
        raise ConfigError("stage6.seeds is empty, so no run would have a seed to record")
    if config.stage6.checkpoint not in {"best", "last"}:
        raise ConfigError(
            f"stage6.checkpoint must be 'best' or 'last', got {config.stage6.checkpoint!r}"
        )
    # The restoration trainer builds one optimiser and one schedule whatever the config says
    # (src/train.py builds torch.optim.AdamW, and its rate function is linear warmup into
    # cosine decay), while the config's names are what every run summary records as the
    # recipe. A name the trainer does not build would be written into that record while a
    # different optimiser ran, so it is refused here instead.
    restoration_optimiser = config.stage2.restoration.optimizer
    if restoration_optimiser.name != "AdamW":
        raise ConfigError(
            "stage2.restoration.optimizer.name must be 'AdamW', got "
            f"{restoration_optimiser.name!r}. src/train.py builds torch.optim.AdamW for the "
            "generator and the discriminator and has no other optimiser to build, so any "
            "other name would be recorded as the recipe while AdamW ran."
        )
    if restoration_optimiser.schedule != "cosine":
        raise ConfigError(
            "stage2.restoration.optimizer.schedule must be 'cosine', got "
            f"{restoration_optimiser.schedule!r}. src/train.py's learning-rate function is "
            "linear warmup into cosine decay, so any other name would be recorded as the "
            "recipe while cosine ran."
        )
    if config.data.classes != tuple(config.data.coco_class_map):
        raise ConfigError(
            "data.classes and data.coco_class_map must list the same classes in the same order"
        )
    # The ExDark-to-COCO map exists twice: the constants are what the labels and the
    # scoring use, and the YAML copy is what ``verify_data.py`` checks the annotation
    # categories against. Two copies of one mapping that nothing compares can drift, and
    # the drift would show up as a category the verification rejects (or accepts) while the
    # scored mapping stayed put. Compare the values, not just the keys.
    from src.constants import EXDARK_TO_COCO

    mismatched = {
        name: (value, EXDARK_TO_COCO[name])
        for name, value in config.data.coco_class_map.items()
        if name in EXDARK_TO_COCO and str(value) != EXDARK_TO_COCO[name]
    }
    if mismatched:
        detail = ", ".join(
            f"{name}: config says {value!r}, src/constants.py says {expected!r}"
            for name, (value, expected) in sorted(mismatched.items())
        )
        raise ConfigError(
            "data.coco_class_map disagrees with EXDARK_TO_COCO in src/constants.py "
            f"({detail}). The constants are what the labels and the scoring use, so the "
            "config copy has to say the same thing or the verification checks a different "
            "mapping from the one the numbers come from."
        )

    return _resolve_paths(config, project_root)
