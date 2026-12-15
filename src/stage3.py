"""Stage 3: the frozen detector on restored ExDark frames.

The question the thesis asks is whether a restoration network helps a detector.
Stage 1 measured the detector on raw ExDark and on two training-free brightenings;
Stage 2 trained three restoration families on LOL pairs. This module is the
measurement that puts those three families into the same table as those rows: for
one trained checkpoint it restores the ExDark test split, runs the detector on the
restored frames, and scores them.

What "the same table" means here, concretely:

* **The same detector run.** The frames go through
  :func:`src.evaluate._predict_records`, the function the baseline uses, so the
  weights, ``imgsz``, ``conf``, ``iou``, ``max_det``, batch size, the filtering to
  the twelve ExDark classes in COCO space and the per-image timings are identical.
* **The same scoring.** The predictions are scored by
  :func:`src.evaluate.score_records`, which is the code that produces a baseline
  row: one mAP implementation, one bootstrap, one set of strata, one per-class AP.
* **The same frame geometry.** A restored frame has exactly the width and height of
  the raw one, so object scale, aspect ratio and the letterbox the detector applies
  are unchanged. The restoration runs at the frame's native resolution, and the
  padding the network's three down stages need is cropped away again.
* **The same row.** The row is written in ``results.csv``'s own column layout
  (:data:`src.evaluate.RESULT_COLUMNS`), so a Stage 3 file concatenates with a
  Stage 1 file instead of merely looking similar.

The only thing that differs between a baseline row and a Stage 3 row is the pixels
that enter the detector. That difference is the measurement.

Cost and resumability: the split is processed in chunks
(``stage3.chunk_images``), and each chunk's per-image detections are cached next to
the checkpoint that produced them. A session that dies resumes at the chunk it was
in, not at image one, and re-scoring a fully cached row takes seconds. Nothing else
is cached, and no restored image is written to disk: the detector consumes each
restored frame in memory.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
import pandas as pd
import torch

from src.checkpoint import load_payload, verify_digest
from src.config import Config, PreprocessSpec
from src.imaging import image_size
from src.constants import EXDARK_TO_COCO_ID
from src.crosscheck import score_with_ultralytics
from src.evaluate import (
    GroundTruthIndex,
    VariantResult,
    _predict_records,
    results_frame,
    score_records,
    strata_frame as _strata_frame,
)
from src.evaluate_restoration import (
    CHECKPOINTS,
    _load_state,
    read_run_config,
)
from src.logging_utils import (
    read_json_or_none,
    write_frame_csv,
    write_json,
    write_json_atomic,
)
from src.metrics import COCO_IOU_THRESHOLDS, ImageRecord
from src.paths import record_path, resolve_recorded_path
from src.preprocess import describe as describe_preprocess
from src.models import build_restorer, count_parameters
from src.external import ExternalRestorer, detector_weights_digest, state_dict_sha256
from src.runtime import resolve_device

__all__ = [
    "BlendTransform",
    "QualityObserver",
    "RestorationCheckpoint",
    "RestorerTransform",
    "blend_label",
    "aggregate_table",
    "baseline_cache_dir",
    "baseline_fingerprint",
    "cache_fingerprint",
    "ground_truth_sha256",
    "frame_manifest",
    "PerImageCacheError",
    "read_row_records",
    "per_image_row_label",
    "state_dict_sha256",
    "detector_weights_digest",
    "collect_baseline_records",
    "collect_records",
    "compare_baseline_rows",
    "count_cached_frames",
    "per_image_index",
    "UnmeasurableArmsError",
    "discover_restoration_runs",
    "load_arms",
    "load_restoration",
    "measure_row",
    "read_baseline_rows",
    "reproduce_baseline_row",
    "require_same_geometry",
    "published_checkpoint",
    "result_frame",
    "row_label",
    "slice_ground_truth",
    "strata_frame",
    "table_markdown",
    "with_geometry",
    "write_row_outputs",
]

#: Side the frame is padded to before the restorer sees it. The shared backbone
#: halves the resolution three times and doubles it three times, so a side that is
#: not a multiple of eight would leave the decoder and a skip connection with
#: different shapes. ExDark's frames are 640x480 and need no padding; the pad is
#: there so an odd-sized frame fails at no one's convenience later.
SIZE_MULTIPLE = 8
#: Tiling for frames above ``stage3.max_restore_pixels``: core size and context, in pixels.
TILE_CORE = 1024
TILE_MARGIN = 128

#: Where a row's cache and outputs live inside the Stage 2 run it measures.
STAGE3_SUBDIR = "stage3"


def row_label(family: str, seed: int) -> str:
    """The name a Stage 3 row carries in the table's ``preprocessing`` column.

    The column says what happened to the frame before detection, and for these
    rows that is the restoration family and the seed of the run that trained it.
    """
    return f"{family}(seed={seed})"


def blend_label(family: str, seed: int, alpha: float) -> str:
    """The name a blended row carries: the plain label plus the alpha.

    ``alpha == 1.0`` is the plain restored row and keeps its plain name. That is not
    cosmetic: the sweep's top end and the headline row must be the same row, or the
    table would carry two entries for one measurement and the reader would have to
    work out which one the paper quotes.
    """
    if float(alpha) == 1.0:
        return row_label(family, seed)
    return f"{family}(seed={seed},alpha={float(alpha):g})"


# ---------------------------------------------------------------------------
# the checkpoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RestorationCheckpoint:
    """One trained restoration model, rebuilt from its own run directory."""

    family: str
    seed: int
    run_dir: Path
    which: str
    epoch: int
    weights: str
    parameters: int
    #: sha256 over every tensor of the weights the row is measured with. The cache is
    #: keyed on it, so a different model can never be served another model's chunks.
    weights_sha256: str = ""
    #: True for a published external checkpoint, which has no Stage 2 run behind it. Its
    #: seed is meaningless (``0`` by convention) and the row says so rather than implying a
    #: training draw that does not exist.
    published: bool = False
    #: The licence the weights and the code are published under, verbatim from the source.
    #: A published arm carries its licence into every row and into the table, because the
    #: Zero-DCE weights are CC BY-NC 4.0 and that is a condition of reporting them.
    licence: str = ""
    #: Fingerprint of the 440/45 split the Stage 2 run trained on, from its checkpoint.
    #: Two seeds of one family are only comparable when this matches: a family mean over
    #: seeds that saw different frames is a mean over different experiments. Empty for a
    #: published arm, which has no split of ours, and for a checkpoint written before the
    #: fingerprint was recorded.
    split_fingerprint: str = ""

    @property
    def label(self) -> str:
        """The row name, e.g. ``ae(seed=0)``."""
        return row_label(self.family, self.seed)


def published_checkpoint(family: str) -> RestorationCheckpoint:
    """The checkpoint record for one published external arm.

    There is no Stage 2 run behind it, so ``run_dir`` points at the weights cache and
    ``seed`` is 0 by convention - the row marks itself ``published`` so nobody reads that
    zero as a training draw.

    Raises:
        KeyError: for a family this project does not publish.
    """
    from src.external import EXTERNAL_WEIGHTS, weights_cache_dir

    spec = EXTERNAL_WEIGHTS[family]
    return RestorationCheckpoint(
        family=spec.family,
        seed=0,
        run_dir=weights_cache_dir(),
        which="published",
        epoch=0,
        weights="published",
        parameters=int(getattr(spec, "parameters", 0) or 0),
        weights_sha256=str(spec.sha256),
        published=True,
        licence=str(getattr(spec, "licence", "")),
    )


def load_restoration(
    run_dir: Path,
    which: str = "last",
    device: str | None = None,
    logger: Any = None,
    trusted: bool = False,
) -> tuple[torch.nn.Module, RestorationCheckpoint]:
    """Rebuild a trained restorer from a Stage 2 run directory.

    The architecture comes from the run's own ``config.yaml``, not from the current
    stage files, exactly as :func:`src.evaluate_restoration.evaluate_checkpoint`
    does it, and the weights are the ones that run reported (its EMA average when
    it kept one). A row is therefore measured with the same network the Stage 2
    table describes.

    Args:
        run_dir: A Stage 2 run directory (``results.json``, ``config.yaml``, ``*.pt``).
        which: ``last`` (the primary checkpoint) or ``best``.
        device: Override the run's device, e.g. ``cpu``.
        logger: Logger for the one line that says which weights were used.
        trusted: Allow ``weights_only=False`` for a checkpoint written before the RNG
            state was stored in plain form. Off by default: a checkpoint is code, and a
            run directory can arrive from another machine.

    Returns:
        The model in evaluation mode and the facts about the checkpoint.

    Raises:
        FileNotFoundError: when the run directory holds no such checkpoint.
        ValueError: when the checkpoint's family is not one the run's config lists.
    """
    run_dir = Path(run_dir)
    if which not in CHECKPOINTS:
        raise ValueError(f"unknown checkpoint {which!r}; expected one of {sorted(CHECKPOINTS)}")
    checkpoint_path = run_dir / CHECKPOINTS[which]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"{checkpoint_path} does not exist; has this Stage 2 run finished an epoch yet?"
        )

    run_config = read_run_config(run_dir)
    restoration = run_config.stage2.restoration
    resolved = resolve_device(device or run_config.device, logger)
    checkpoint = load_payload(checkpoint_path, device=resolved, trusted=trusted)
    verify_digest(run_dir, checkpoint_path.name, checkpoint_path, logger)
    family = str(checkpoint.get("family"))
    if family not in restoration.families:
        raise ValueError(
            f"{checkpoint_path} holds a {family!r} run, which that run's config does not list"
        )

    # Imported from Stage 2 rather than reimplemented: the row must be measured with
    # exactly the weights the Stage 2 table reports (EMA when the run kept one).
    state, weights = _load_state(checkpoint, "ema" if restoration.optimizer.ema else "raw")
    model = build_restorer(
        family, channels=restoration.channels, attention=restoration.attention
    ).to(resolved)
    model.load_state_dict(state)
    model.eval()
    # Counted before the parameters are frozen, because the count follows
    # ``requires_grad`` and a frozen network would report zero.
    parameters = count_parameters(model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    info = RestorationCheckpoint(
        family=family,
        seed=int(checkpoint.get("seed", 0)),
        run_dir=run_dir,
        which=which,
        epoch=int(checkpoint.get("epoch", 0)),
        weights=weights,
        parameters=parameters,
        weights_sha256=state_dict_sha256(model.state_dict()),
        split_fingerprint=str(checkpoint.get("split_fingerprint") or ""),
    )
    if logger is not None:
        logger.info(
            "restorer %s: %s seed %d, %s checkpoint at epoch %d, %s weights, %s parameters",
            info.label,
            family,
            info.seed,
            which,
            info.epoch,
            weights,
            f"{info.parameters:,}",
        )
    return model, info


class UnmeasurableArmsError(RuntimeError):
    """Raised when a Stage 2 run this pass was asked to measure cannot be loaded.

    A Stage 3 pass that quietly measures the arms it could load reports a table that reads
    exactly like a complete one: two families instead of three, or two seeds of one family,
    with the missing row simply absent. The arm is the treatment, so a table short of one is
    not a smaller result - it is a different experiment, and nothing in the table says so.
    """


def load_arms(
    runs: Sequence[Path],
    which: str,
    device: str | None,
    logger: Any,
    *,
    trusted: bool = False,
    loader: Callable[..., Any] | None = None,
) -> list[tuple[torch.nn.Module, RestorationCheckpoint]]:
    """Load every requested Stage 2 run, or raise naming each one that cannot be loaded.

    Args:
        runs: The run directories this pass was asked to measure.
        which: ``last`` or ``best``, the checkpoint to rebuild.
        device: Torch device string.
        logger: Logger; the failure is logged per run as well as raised.
        trusted: Allow ``weights_only=False`` for this project's older checkpoints.
        loader: The function that rebuilds one arm, :func:`load_restoration` by default. A
            caller passes its own so a test can stub the loading without the arm policy
            having to know it was stubbed.

    Returns:
        One ``(model, checkpoint)`` pair per run, in the order the runs were given.

    Raises:
        UnmeasurableArmsError: when any run cannot be loaded. Nothing is measured then: the
            caller stops before the first frame, so no partial table is written.
    """
    build = loader or load_restoration
    arms: list[tuple[torch.nn.Module, RestorationCheckpoint]] = []
    failed: list[str] = []
    for run_dir in runs:
        try:
            arms.append(build(run_dir, which, device, logger, trusted=trusted))
        except (FileNotFoundError, ValueError) as exc:
            if logger is not None:
                logger.error("%s cannot be measured: %s", Path(run_dir).name, exc)
            failed.append(f"{Path(run_dir).name}: {exc}")
    if failed:
        raise UnmeasurableArmsError(
            f"{len(failed)} of {len(runs)} run(s) this pass was asked to measure cannot be "
            "loaded, so its table would be missing an arm with nothing in it saying so. "
            + " | ".join(failed)
            + ". Fix the checkpoint, or pass --checkpoints with exactly the runs you mean to "
            "measure: a subset you chose is a result, a subset that failed to load is not."
        )
    return arms


# ---------------------------------------------------------------------------
# restoring a frame
# ---------------------------------------------------------------------------


def _pad_to_multiple(image: np.ndarray, multiple: int = SIZE_MULTIPLE) -> np.ndarray:
    """Pad the bottom and right edges so both sides divide by ``multiple``."""
    height, width = image.shape[:2]
    pad_height = (-height) % multiple
    pad_width = (-width) % multiple
    if pad_height == 0 and pad_width == 0:
        return image
    return cv2.copyMakeBorder(
        image, 0, pad_height, 0, pad_width, cv2.BORDER_REFLECT_101
    )


class RestorerTransform:
    """Turn one raw ExDark frame into the frame the detector will see.

    The callable takes the BGR ``uint8`` array the baseline reads and returns a BGR
    ``uint8`` array of the same width and height, so everything downstream - the
    detector's letterbox, the box coordinates, the ground truth - is untouched. The
    conversion follows Stage 2 exactly: RGB, ``float32`` in ``[0, 1]``, one frame at
    a time, the model in evaluation mode (so the VAE decodes the mean of its latent
    rather than a draw), and back to ``uint8`` by rounding.

    One frame at a time, not a batch: the detector batches itself, and a single
    frame at native resolution is what keeps a large image from deciding how much
    memory the run needs.

    Args:
        model: A restorer from :func:`load_restoration`.
        device: Where the forward pass runs.
        amp: Use fp16 autocast on a CUDA device. Ignored on the CPU.
        max_pixels: Largest frame, in pixels, restored in a single forward pass. A
            larger frame is restored at native resolution in overlapping tiles (core
            ``TILE_CORE`` px, ``TILE_MARGIN`` px of context on every interior side,
            the context discarded), never downscaled. Nothing is resampled, so every
            frame in the split goes through the same pixel path the baselines see; the
            tiles only bound memory. Tiling is exact except within the network's
            receptive field of a tile seam, which the margin covers; the difference
            from a single pass is measured in ``tests/test_stage3.py``. ``0`` disables
            tiling.

    Attributes:
        seconds: Total wall time spent restoring, so the row can report the cost.
        images: Frames restored, so the row can report the cost per frame.
        tiled: Frames restored in tiles because they exceeded ``max_pixels``.
        changed: Frames whose restored pixels differ from the raw frame at all. This is
            the effective n of a restored row: a restorer that returns its input leaves
            the detector looking at the baseline, so a row that changed nothing is not a
            measurement of anything. Counted here rather than only in
            :class:`BlendTransform` so a plain ``alpha == 1.0`` row records it too.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device,
        *,
        amp: bool = True,
        max_pixels: int = 0,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.amp = bool(amp) and self.device.type == "cuda"
        self.max_pixels = int(max_pixels)
        self.seconds = 0.0
        self.images = 0
        self.tiled = 0
        self.changed = 0

    def _restore_region(self, bgr: np.ndarray) -> np.ndarray:
        """One forward pass over a BGR region; returns RGB ``float32`` in ``[0, 1]``."""
        height, width = bgr.shape[:2]
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        # The in-house backbones downsample by 8, so their frame has to divide by it. The two
        # published arms do not: Zero-DCE is seven 3x3 convolutions with no stride and needs
        # nothing, and Retinexformer pads itself by the factor-4 reflection its own repository
        # uses. Padding them here gave them up to 7 px of reflected content their authors never
        # fed them - measured at 0.109 of the range at the edge of a 37x53 frame on Zero-DCE -
        # and the validation could not see it because its fixture is 96x64.
        padded = rgb if isinstance(self.model, ExternalRestorer) else _pad_to_multiple(
            rgb, SIZE_MULTIPLE
        )
        tensor = (
            torch.from_numpy(padded)
            .permute(2, 0, 1)
            .to(self.device, dtype=torch.float32)
            .div_(255.0)
            .unsqueeze(0)
        )
        with torch.inference_mode():
            if self.amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    restored = self.model(tensor).restored
                restored = restored.float()
            else:
                restored = self.model(tensor).restored
        array = restored[0].clamp(0.0, 1.0).permute(1, 2, 0).to("cpu").numpy()
        return array[:height, :width]

    def _restore_tiled(self, bgr: np.ndarray) -> np.ndarray:
        """Native-resolution restoration of a frame too large for one pass.

        Each core tile is restored with ``TILE_MARGIN`` px of real image around it
        (clipped at the frame edge, where the full-frame pass would also see padding),
        and only the core is kept.
        """
        height, width = bgr.shape[:2]
        out = np.empty((height, width, 3), dtype=np.float32)
        for y0 in range(0, height, TILE_CORE):
            y1 = min(y0 + TILE_CORE, height)
            for x0 in range(0, width, TILE_CORE):
                x1 = min(x0 + TILE_CORE, width)
                ey0, ey1 = max(0, y0 - TILE_MARGIN), min(height, y1 + TILE_MARGIN)
                ex0, ex1 = max(0, x0 - TILE_MARGIN), min(width, x1 + TILE_MARGIN)
                region = self._restore_region(np.ascontiguousarray(bgr[ey0:ey1, ex0:ex1]))
                out[y0:y1, x0:x1] = region[y0 - ey0 : y1 - ey0, x0 - ex0 : x1 - ex0]
        return out

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Restore one BGR ``uint8`` frame and return it as BGR ``uint8``.

        Raises:
            ValueError: when the frame is not a ``uint8`` colour image.
        """
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"expected a uint8 BGR frame, got {image.dtype} with shape {image.shape}"
            )
        started = time.perf_counter()
        height, width = image.shape[:2]

        if self.max_pixels and height * width > self.max_pixels:
            if getattr(self.model, "GLOBAL_CONTEXT", False):
                # An attention over the whole frame is not a local operator: a tile is
                # a different problem from the frame, so tiling would not approximate
                # the single pass, it would compute a different image for every frame
                # above the limit and report it as this restorer's output.
                raise ValueError(
                    f"{type(self.model).__name__} reads the whole frame at once, so a "
                    f"{height}x{width} frame cannot be restored in {TILE_CORE} px tiles: "
                    "tiling would change what is measured. Raise stage3.max_restore_pixels "
                    "or drop this arm's frames from the row."
                )
            array = self._restore_tiled(image)
            self.tiled += 1
        else:
            array = self._restore_region(image)
        restored_bgr = np.ascontiguousarray(np.rint(array * 255.0).astype(np.uint8)[:, :, ::-1])
        if not np.array_equal(restored_bgr, image):
            self.changed += 1

        self.seconds += time.perf_counter() - started
        self.images += 1
        return restored_bgr


class BlendTransform:
    """Show the detector ``alpha * restored + (1 - alpha) * raw``.

    Why this exists: a restored row either helps the detector or destroys it, and one
    number cannot say which of two very different things happened - the restorer's
    output is wrong, or any change to the frame hurts this detector. Sweeping alpha
    between the raw frame and the restored one separates them: a curve that rises from
    alpha 0 to a peak and falls again means the restorer is doing something right and
    the full-strength output overshoots; a curve that only falls means the change
    itself costs detections.

    ``alpha == 1.0`` returns the restorer's frame untouched, not a weighted sum that
    happens to equal it, so the top of the sweep is bit-identical to the plain row.
    ``alpha == 0.0`` is refused by the config: that row is the baseline, already
    measured in Stage 1.

    Attributes:
        transform: The :class:`RestorerTransform` doing the restoration.
        alpha: The weight on the restored frame.
        changed: Frames the detector saw changed from the raw frame. This is the
            effective n of a blended row: a frame the restorer left alone contributes
            nothing to the comparison, and a row that reports mAP without saying how
            many frames actually moved is hiding its own sample size.
    """

    def __init__(self, transform: RestorerTransform, alpha: float) -> None:
        alpha = float(alpha)
        if not 0.0 < alpha <= 1.0:
            raise ValueError(
                f"blend alpha must be in (0, 1], got {alpha}; 0 is the raw frame, which "
                "the baseline rows already measure"
            )
        self.transform = transform
        self.alpha = alpha
        self.changed = 0

    @property
    def model(self) -> torch.nn.Module | None:
        """The restorer, so a caller can ask it whether it can be tiled."""
        return getattr(self.transform, "model", None)

    @property
    def seconds(self) -> float:
        return self.transform.seconds

    @property
    def images(self) -> int:
        return self.transform.images

    @property
    def tiled(self) -> int:
        return self.transform.tiled

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Blend one frame; returns BGR ``uint8`` of the same size as the input."""
        raw = image
        restored = self.transform(image)
        if self.alpha == 1.0:
            blended = restored
        else:
            mixed = self.alpha * restored.astype(np.float32) + (1.0 - self.alpha) * raw.astype(
                np.float32
            )
            blended = np.ascontiguousarray(np.rint(np.clip(mixed, 0.0, 255.0)).astype(np.uint8))
        if not np.array_equal(blended, raw):
            self.changed += 1
        return blended


class QualityObserver:
    """Per-image quality of the raw and the restored frame, keyed by image id.

    Why keyed by id: the transfer coefficient pairs these scores against per-image detection
    scores, and a file that only carried a row order would let an accidental reordering
    produce a plausible slope. An id is the only thing that says two numbers are about the
    same frame.

    A frame BRISQUE cannot score - too small, or the pinned model files are missing - is
    recorded as a failure rather than raised, because the detection row is still a valid row
    and the coefficient refuses on the missing ids instead of on a crash.

    Attributes:
        axis: ``brisque``.
        rows: ``{image id: {"raw": score, "restored": score}}``.
        failures: ``"image id: reason"`` for the frames that could not be scored.
    """

    def __init__(
        self, axis: str = "brisque", measure_change: bool = True, lpips_net: str = "alex"
    ) -> None:
        self.axis = axis
        #: The network LPIPS is built on, taken from the run's config rather than hard-coded:
        #: two different backbones produce different distances under the same name.
        self.lpips_net = str(lpips_net)
        self.rows: dict[str, dict[str, float]] = {}
        self.failures: list[str] = []
        #: ``{image id: LPIPS(raw, restored)}`` - the secondary axis. This is an *amount of
        #: change*, not a quality score: it says how far the restorer moved the frame, and a
        #: large value is neither good nor bad on its own.
        self.change: dict[str, float] = {}
        self.change_failures: list[str] = []
        self.measure_change = measure_change
        self._lpips: Any = None
        self._lpips_error: str | None = None

    def __call__(self, image_id: str, raw: np.ndarray, restored: np.ndarray) -> None:
        from src.quality import brisque

        try:
            raw_score = brisque(raw)
            restored_score = brisque(restored)
        except Exception as error:  # noqa: BLE001 - recorded, and the coefficient refuses
            self.failures.append(f"{image_id}: {error}")
            return
        self.rows[str(image_id)] = {"raw": raw_score, "restored": restored_score}
        if self.measure_change:
            self._record_change(str(image_id), raw, restored)

    def _distance(self) -> Any:
        """The LPIPS network, built once, or ``None`` with the reason kept.

        ``lpips`` is pinned but it is a second heavyweight dependency; when it is absent the
        row keeps its BRISQUE scores and records the missing axis by name. An amount of change
        that quietly became zero would be worse than a missing one.
        """
        if self._lpips is not None or self._lpips_error is not None:
            return self._lpips
        try:
            import lpips
            import torch

            network = lpips.LPIPS(net=self.lpips_net, verbose=False)
            network.eval()
            for parameter in network.parameters():
                parameter.requires_grad_(False)
            self._lpips = (network, torch)
        except Exception as error:  # noqa: BLE001 - recorded as a failure of the axis
            self._lpips_error = f"lpips unavailable: {error}"
        return self._lpips

    def _record_change(self, image_id: str, raw: np.ndarray, restored: np.ndarray) -> None:
        pair = self._distance()
        if pair is None:
            self.change_failures.append(f"{image_id}: {self._lpips_error}")
            return
        network, torch = pair
        try:
            def tensor(frame: np.ndarray) -> Any:
                rgb = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_BGR2RGB)
                array = rgb.astype(np.float32) / 127.5 - 1.0
                return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)

            with torch.no_grad():
                distance = float(network(tensor(raw), tensor(restored)).item())
        except Exception as error:  # noqa: BLE001 - recorded per frame
            self.change_failures.append(f"{image_id}: {error}")
            return
        self.change[image_id] = distance

    def load(self, stored: Mapping[str, Any]) -> None:
        """Add a chunk's scores back, from the sidecar written beside that chunk."""
        for image_id, scores in (stored.get("rows") or {}).items():
            self.rows[str(image_id)] = {
                "raw": float(scores["raw"]),
                "restored": float(scores["restored"]),
            }
        for image_id, value in (stored.get("change") or {}).items():
            self.change[str(image_id)] = float(value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "unit": "image",
            "rows": self.rows,
            "failures": self.failures,
            "change": self.change,
            "change_axis": "lpips-delta",
            "change_failures": self.change_failures,
            "note": (
                "BRISQUE on the luma of the raw frame and of the frame the detector saw, per "
                "image id. Lower is better. The two numbers are about the same frame, which is "
                "why they are keyed by id rather than by position. `change` is LPIPS between "
                "the two frames: the amount of change the restorer made, which is not a "
                "quality score and is not read as one."
            ),
        }

    def write(self, path: Path) -> Path:
        path = Path(path)
        write_json(path, self.to_dict())
        return path


# ---------------------------------------------------------------------------
# the split, in resumable chunks
# ---------------------------------------------------------------------------


def slice_ground_truth(gt: GroundTruthIndex, start: int, stop: int) -> GroundTruthIndex:
    """The same ground truth restricted to ``[start, stop)``, order preserved."""
    return GroundTruthIndex(
        image_paths=gt.image_paths[start:stop],
        boxes=gt.boxes[start:stop],
        classes=gt.classes[start:stop],
        brightness=gt.brightness[start:stop],
        image_area=gt.image_area[start:stop],
    )


def _chunk_ranges(total: int, size: int) -> list[tuple[int, int]]:
    """``[start, stop)`` pairs covering ``total`` images, ``size`` at a time."""
    if size < 1:
        raise ValueError(f"chunk size must be at least 1, got {size}")
    return [(start, min(start + size, total)) for start in range(0, total, size)]


def _source_geometry(gt: Any, start: int, stop: int, working_size: int) -> tuple[int, float]:
    """How many of these frames a downscale would touch, and the largest source area.

    Read from the image headers rather than from the pixels: the question is the frame's size,
    and a reused chunk has no pixels in memory to ask. The numbers are the ones the restore
    path records for the same frames - a frame whose long side exceeds the working size is
    downscaled, and the area is the source area in pixels - so a row measured in two sessions
    reports one geometry, not two.
    """

    downscaled = 0
    largest = 0.0
    for index in range(start, stop):
        width, height = image_size(gt.image_paths[index])
        if working_size > 0 and max(width, height) > working_size:
            downscaled += 1
        largest = max(largest, float(width) * float(height))
    return downscaled, largest


def _save_records(path: Path, records: Sequence[ImageRecord]) -> None:
    """Write per-image detections as plain arrays, so a chunk needs no pickle."""
    def joined(values: list[np.ndarray], width: int) -> np.ndarray:
        stacked = [np.asarray(value, dtype=np.float64).reshape(-1, width) for value in values]
        return np.concatenate(stacked, axis=0) if stacked else np.zeros((0, width), dtype=np.float64)

    arrays = {
        "image_id": np.asarray([record.image_id for record in records], dtype=np.str_),
        "brightness": np.asarray([record.brightness for record in records], dtype=np.float64),
        "image_area": np.asarray([record.image_area for record in records], dtype=np.float64),
        "n_gt": np.asarray([len(record.gt_boxes) for record in records], dtype=np.int64),
        "n_pred": np.asarray([len(record.pred_boxes) for record in records], dtype=np.int64),
        "gt_boxes": joined([record.gt_boxes for record in records], 4),
        "gt_classes": np.concatenate(
            [record.gt_classes for record in records]
        ) if records else np.zeros(0, dtype=np.int64),
        "pred_boxes": joined([record.pred_boxes for record in records], 4),
        "pred_classes": np.concatenate(
            [record.pred_classes for record in records]
        ) if records else np.zeros(0, dtype=np.int64),
        "pred_scores": np.concatenate(
            [record.pred_scores for record in records]
        ) if records else np.zeros(0, dtype=np.float64),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # The half-written file is hidden, so no reader mistakes it for a chunk. Every consumer of
    # this cache finds chunks with ``glob("chunk_*.npz")``, and a name of
    # ``chunk_00000_00512.part.npz`` matches that pattern: a run killed mid-chunk left a file that
    # ``count_cached_frames`` counted as frames the row does not hold, that
    # ``read_cached_records`` tried to decode, and that ``restore_baseline_rows`` copied into the
    # restored cache - where the count then disagreed with the split and
    # ``discard_rows_not_covering`` deleted a whole 2,563-frame baseline row over it.
    temporary = path.parent / f".{path.stem}.part.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _load_records(path: Path) -> list[ImageRecord]:
    """Read a chunk written by :func:`_save_records` back into records.

    Each array is taken out of the ``NpzFile`` once, before the loop. Indexing the
    ``NpzFile`` per image re-opens and re-decompresses the whole array on every access,
    and the slice a record keeps is a view of it, so it pins that whole copy alive: one
    chunk of ``chunk_images`` frames cost ``chunk_images ** 2`` times the bytes per image,
    and a row paid that again. Measured on a 2,563-frame row with fifteen detections per
    image, reading it that way took 7.5 s and 1.3 GB of resident memory, against 0.0 s and
    nothing beyond the interpreter's own footprint this way. Eight such rows are what the
    statistics step holds at once, and the difference is whether that step fits on a
    twelve-gigabyte runtime at all.
    """
    with np.load(path) as chunk:
        arrays = {key: chunk[key] for key in chunk.files}
        gt_offsets = np.concatenate(([0], np.cumsum(arrays["n_gt"])))
        pred_offsets = np.concatenate(([0], np.cumsum(arrays["n_pred"])))
        records: list[ImageRecord] = []
        for index, image_id in enumerate(arrays["image_id"]):
            gt_start, gt_stop = int(gt_offsets[index]), int(gt_offsets[index + 1])
            pred_start, pred_stop = int(pred_offsets[index]), int(pred_offsets[index + 1])
            records.append(
                ImageRecord(
                    image_id=str(image_id),
                    gt_boxes=arrays["gt_boxes"][gt_start:gt_stop],
                    gt_classes=arrays["gt_classes"][gt_start:gt_stop],
                    pred_boxes=arrays["pred_boxes"][pred_start:pred_stop],
                    pred_classes=arrays["pred_classes"][pred_start:pred_stop],
                    pred_scores=arrays["pred_scores"][pred_start:pred_stop],
                    brightness=float(arrays["brightness"][index]),
                    image_area=float(arrays["image_area"][index]),
                )
            )
    return records


def frames_sha256(gt: "GroundTruthIndex", cfg: Config, logger: Any) -> str:
    """One sha256 over every frame in the split, so a cache cannot outlive the pictures.

    The fingerprints cover the labels, the checkpoint and every detector setting, but not
    the pixels the detections were made on. A tree re-converted from a re-downloaded or
    re-encoded source keeps its labels byte for byte, so its ground-truth hash is unchanged
    and the old chunks would be served for frames that were never scored, with nothing in
    the run saying so.

    The per-frame hashes are computed once per split and kept beside the outputs, and
    revalidated by a stat digest of the files (name, size, mtime): a re-conversion changes
    the mtimes and the manifest is rebuilt, while a run over an unchanged tree pays a stat
    pass per row instead of a second pass over the images.

    shortcut: a same-size, same-mtime rewrite is not noticed, hash the tree again if you
    suspect one.

    Args:
        gt: The ground truth being measured; its image paths say which directory to hash.
        cfg: Effective configuration, for where the manifest is kept.
        logger: Logger; a manifest that had to be rebuilt says so, with the frame count.

    Returns:
        A sha256 over the frames in name order, or ``""`` when the split has no frames.
    """
    if not gt.image_paths:
        return ""
    manifest = frame_manifest(Path(gt.image_paths[0]).parent, cfg, logger)
    return str(manifest["frames_sha256"])


def frame_manifest(frames_dir: Path, cfg: Config, logger: Any = None) -> dict[str, Any]:
    """Every frame in a split, each with its own sha256, and one digest over the set.

    A run recorded a count, a membership verdict and one combined ``frames_sha256``, so a
    reader could confirm how many frames were measured but not which ones: not whether the
    frame they care about was in the set, and not how one run's membership differs from
    another's. The per-frame hashes were already being computed and thrown away - the combined
    digest reads every byte of every frame - so keeping them costs one entry per frame in a
    file the run already writes.

    The result is cached beside the outputs and revalidated by a stat digest of the files
    (name, size, mtime), so a run over an unchanged tree pays a stat pass rather than a second
    pass over the images.

    shortcut: a same-size, same-mtime rewrite is not noticed, hash the tree again if you
    suspect one.

    Args:
        frames_dir: The directory holding the split's images.
        cfg: Effective configuration, for where the manifest is kept.
        logger: Logger; a manifest that had to be rebuilt says so, with the frame count.

    Returns:
        ``{"frames_sha256", "count", "frames": [{"frame", "bytes", "sha256"}, ...]}`` in name
        order, with an empty frame list when the directory holds no file.
    """
    import hashlib

    frames_dir = Path(frames_dir)
    files = sorted(path for path in frames_dir.iterdir() if path.is_file())
    empty = {"frames_sha256": "", "count": 0, "frames": []}
    if not files:
        return empty
    stat_digest = hashlib.sha256(
        "\n".join(
            f"{path.name}:{path.stat().st_size}:{path.stat().st_mtime_ns}" for path in files
        ).encode()
    ).hexdigest()
    cache_dir = Path(cfg.outputs.runs_root).parent / "cache" / FRAME_MANIFEST_FOLDER
    cache_path = cache_dir / f"{hashlib.sha256(str(frames_dir).encode()).hexdigest()[:12]}.json"
    stored = read_json_or_none(cache_path)
    if (
        isinstance(stored, dict)
        and stored.get("stat_digest") == stat_digest
        and isinstance(stored.get("frames"), list)
    ):
        return {
            "frames_sha256": str(stored.get("frames_sha256") or ""),
            "count": int(stored.get("count") or 0),
            "frames": list(stored["frames"]),
        }
    # One pass over the bytes feeds both digests: the combined one that goes into every cache
    # fingerprint (unchanged, so no cache is invalidated by this) and the per-frame ones.
    combined = hashlib.sha256()
    frames: list[dict[str, Any]] = []
    for path in files:
        single = hashlib.sha256()
        combined.update(path.name.encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                combined.update(block)
                single.update(block)
        frames.append(
            {"frame": path.name, "bytes": int(path.stat().st_size), "sha256": single.hexdigest()}
        )
    manifest = {"frames_sha256": combined.hexdigest(), "count": len(files), "frames": frames}
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(cache_path, {"stat_digest": stat_digest, **manifest})
    if logger is not None:
        logger.info("hashed %d frame(s) in %s for the cache fingerprint", len(files), frames_dir)
    return manifest


def ground_truth_sha256(gt: "GroundTruthIndex") -> str:
    """A sha256 over the labels the rows are scored against: names, boxes, classes.

    A single moved box changes it, so a cache computed against other labels is never
    reused. Boxes are hashed as float64 so the value does not depend on how they were
    stored.
    """
    import hashlib

    digest = hashlib.sha256()
    for path, boxes, classes in zip(gt.image_paths, gt.boxes, gt.classes):
        digest.update(Path(path).name.encode())
        digest.update(np.ascontiguousarray(np.asarray(boxes, dtype=np.float64)).tobytes())
        digest.update(np.ascontiguousarray(np.asarray(classes, dtype=np.int64)).tobytes())
    return digest.hexdigest()


#: Which pixel path a chunk was produced by. Bumped whenever the frame a restorer is handed
#: changes shape or content without the model, the weights or the settings changing: the
#: external arms stopped being padded to a multiple of 8, which changes their restored pixels,
#: and without this every chunk cached before that change would still be served as this row's.
FRAME_PATH_VERSION = 2


def cache_fingerprint(
    cfg: Config,
    spec: Any,
    checkpoint: RestorationCheckpoint,
    chunk_images: int,
    max_pixels: int = 0,
    *,
    gt_sha256: str,
    alpha: float = 1.0,
    quality: str | None = None,
    frames: str = "",
) -> dict[str, Any]:
    """Everything that would make an existing chunk wrong if it changed.

    That includes the weights themselves and the labels: family, seed and epoch say
    which model was meant, not which one was loaded, and an identity restorer and a
    brightening one at the same epoch used to share a cache.
    """
    if not checkpoint.weights_sha256:
        raise ValueError("a checkpoint without a weights hash cannot be cached")
    if not gt_sha256:
        raise ValueError("a cache fingerprint needs the hash of the labels it was scored against")
    return {
        "frame_path": FRAME_PATH_VERSION,
        "weights_sha256": checkpoint.weights_sha256,
        "ground_truth_sha256": gt_sha256,
        # The pixels, not only the labels. A re-converted tree whose labels are unchanged
        # keeps its ground-truth hash, so without this the old chunks would be served for
        # frames that were never scored and the row would look measured.
        "frames_sha256": str(frames),
        "detector": spec.name,
        "weights": spec.weights,
        "imgsz": int(cfg.baseline.imgsz),
        "conf": float(cfg.baseline.conf),
        "iou": float(cfg.baseline.iou),
        "max_det": int(getattr(cfg.baseline, "max_det", 0)),
        "batch": int(cfg.baseline.batch),
        "split": str(cfg.baseline.split),
        "chunk_images": int(chunk_images),
        "family": checkpoint.family,
        "seed": int(checkpoint.seed),
        "checkpoint": checkpoint.which,
        "checkpoint_epoch": int(checkpoint.epoch),
        "reported_weights": checkpoint.weights,
        "size_multiple": SIZE_MULTIPLE,
        # The size every frame in the row is reduced to. A chunk measured at native size cannot
        # serve a row measured at 640: the detections are on different pictures. The baseline
        # fingerprint carried this and this one did not, so a cache could survive a change of
        # working size and hand one geometry's detections to a row claiming the other.
        "working_size": int(getattr(cfg.stage3, "working_size", 0)),
        "max_restore_pixels": int(max_pixels),
        "restore_mode": f"native-tiled core={TILE_CORE} margin={TILE_MARGIN}",
        # The alpha is part of what the chunks are: two alphas on one checkpoint are
        # two different pixel paths, and sharing a cache between them would serve one
        # row's detections to the other.
        "blend_alpha": float(alpha),
        # What was measured alongside the detections. A chunk cached before the quality
        # axis existed cannot be reused for a row that now carries one: the frames are
        # needed to score them, and a cache hit skips them. Invalidating here costs a
        # re-detection of rows that predate the axis, and there are none in the wild yet.
        "quality_axis": str(quality or "none"),
        # Bumped by one when the row started recording how many frames the restorer
        # changed. A chunk cached before that carries no count in its timings sidecar, and
        # reusing it would report a row that changed nothing, so the old chunks are stale
        # by construction rather than by a guess about their age.
        "changed_frames_tracked": True,
    }


def collect_records(
    detector: Any,
    cfg: Config,
    gt: GroundTruthIndex,
    transform: RestorerTransform | None,
    device: str,
    logger: Any,
    *,
    cache_dir: Path | None = None,
    chunk_images: int = 512,
    resume: bool = True,
    fingerprint: dict[str, Any] | None = None,
    label: str | None = None,
    spec: PreprocessSpec | None = None,
    observer: Callable[[str, np.ndarray, np.ndarray], None] | None = None,
    working_size: int = 0,
) -> tuple[list[ImageRecord], dict[str, float], dict[str, int]]:
    """Detect on every image, one cached chunk at a time.

    Args:
        detector: Loaded detector.
        cfg: Effective configuration; the detection settings come from it.
        gt: Ground truth for the images to process, in order.
        transform: What turns a raw frame into the frame the detector sees, or
            ``None`` to apply ``spec`` exactly as the baseline does.
        device: Torch device string.
        logger: Logger.
        cache_dir: Where chunks are kept, or ``None`` to keep nothing on disk.
        chunk_images: Images per chunk.
        resume: Reuse chunks that are already on disk.
        label: Name for the progress line, e.g. ``ae(seed=0)``.
        spec: The preprocessing variant applied when ``transform`` is ``None``,
            which is how a baseline variant is measured through this same loop.
        fingerprint: What the chunks were computed with. A cache whose fingerprint
            differs is cleared rather than mixed into this row, because a chunk
            from another detector or another checkpoint is not this row's data.
        working_size: Longest side a frame may keep before it is preprocessed or restored.
            Applied here rather than in the transform so that every arm - restored, blended,
            baseline - hands the detector a frame of the same size; see
            :func:`src.evaluate.unify_frame`.
        observer: Called with ``(image id, raw frame, restored frame)`` for every frame
            the transform produced; see :class:`QualityObserver`. **A cache hit is not
            reused when an observer is given**, because the frames are what the observer
            measures and a reused chunk does not load them: the row would carry a
            partial quality file and look complete.

    Returns:
        The per-image records in image order, the mean detector timings over the
        chunks computed in this call, and the chunk counts.
    """
    def quality_sidecar(chunk_path: Path) -> Path:
        return chunk_path.with_suffix(".quality.json")
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        marker = cache_dir / "fingerprint.json"
        if fingerprint is not None:
            if resume and marker.is_file():
                stored = read_json_or_none(marker)
                # A truncated marker is not a different recipe and not a reason to stop: it is
                # an interrupted write, so the cache beside it is treated as stale and rebuilt.
                if stored is None:
                    logger.warning("the cache marker %s cannot be read; rebuilding", marker)
                    stored = {}
                if stored != fingerprint:
                    stale = sorted(cache_dir.glob("chunk_*.npz"))
                    logger.warning(
                        "the cache in %s was built with different settings; "
                        "discarding its %d chunk(s)",
                        cache_dir,
                        len(stale),
                    )
                    for path in stale:
                        path.unlink()
            write_json_atomic(marker, fingerprint)

    frame_spec = spec if spec is not None else cfg.evaluation.preprocessing[0]
    records: list[ImageRecord] = []
    timings: dict[str, list[float]] = {}
    counts = {"chunks": 0, "computed": 0, "reused": 0, "frames_downscaled": 0}
    geometry: dict[str, float] = {}
    for start, stop in _chunk_ranges(len(gt.image_paths), chunk_images):
        counts["chunks"] += 1
        path = None if cache_dir is None else cache_dir / f"chunk_{start:05d}_{stop:05d}.npz"
        # A chunk can be reused when it is on disk AND, if an observer is measuring, its
        # quality sidecar is there too. Without the sidecar a resumed row would carry scores
        # for whichever chunks it recomputed and none for the rest, and look complete.
        sidecar = None if path is None else quality_sidecar(path)
        reusable = path is not None and resume and path.is_file()
        stored_sidecar: dict[str, Any] | None = None
        if reusable and observer is not None:
            # A sidecar that is present but unparsable is an interrupted write, not a
            # measurement: the chunk is recomputed, which is what its absence would have meant.
            stored_sidecar = None if sidecar is None else read_json_or_none(sidecar)
            reusable = bool(stored_sidecar is not None)
            if not reusable:
                logger.info(
                    "chunk %d-%d: no usable quality sidecar beside %s, so it is recomputed",
                    start,
                    stop,
                    path.name,
                )
        if reusable:
            records.extend(_load_records(path))
            if observer is not None and stored_sidecar is not None:
                observer.load(stored_sidecar)
            # The geometry is a property of the source frames and the working size, so a
            # reused chunk has one too. Reading it only from the chunks computed in this call
            # made a fully resumed row report zero frames downscaled: the row then claimed
            # nothing had been resampled, which is the one thing the column exists to prevent.
            downscaled, largest = _source_geometry(gt, start, stop, int(working_size))
            geometry["frames_downscaled"] = geometry.get("frames_downscaled", 0.0) + downscaled
            geometry["largest_source_area_px"] = max(
                geometry.get("largest_source_area_px", 0.0), largest
            )
            counts["reused"] += 1
            logger.info("chunk %d-%d: reused from %s", start, stop, path.name)
            continue
        part, speed = _predict_records(
            detector,
            cfg,
            slice_ground_truth(gt, start, stop),
            frame_spec,
            device,
            logger,
            transform=transform,
            label=label,
            observer=observer,
            working_size=int(working_size),
            geometry=geometry,
        )
        records.extend(part)
        counts["computed"] += 1
        for key, value in speed.items():
            if isinstance(value, (int, float)) and value == value:
                timings.setdefault(key, []).append(float(value))
        if path is not None:
            _save_records(path, part)
            if observer is not None and sidecar is not None:
                # Exactly the frames this chunk scored, so a resumed run never has to guess
                # which entries belong to which chunk.
                write_json_atomic(
                    sidecar,
                    {
                        "rows": {
                            record.image_id: observer.rows[record.image_id]
                            for record in part
                            if record.image_id in observer.rows
                        },
                        "change": {
                            record.image_id: observer.change[record.image_id]
                            for record in part
                            if record.image_id in observer.change
                        },
                    },
                )
    counts["frames_downscaled"] = int(geometry.get("frames_downscaled", 0.0))
    counts["largest_source_area_px"] = int(geometry.get("largest_source_area_px", 0.0))
    mean_timings = {key: float(np.mean(values)) for key, values in timings.items()}
    # The detector's own per-image cost is measured by Ultralytics inside the chunk
    # that computed it, so a fully cached row would otherwise report no latency at
    # all. The numbers are kept beside the chunks and reused with them.
    sidecar = None if cache_dir is None else cache_dir / "timings.json"
    if mean_timings and transform is not None:
        mean_timings["restore_seconds"] = float(transform.seconds)
        mean_timings["restore_images"] = float(transform.images)
        # How many frames the restorer actually changed, so a row served from the cache
        # reports it as well. A resumed row never calls the transform, so a count that
        # only lived in this object would read as zero and mean "no frame changed".
        mean_timings["restore_changed"] = float(getattr(transform, "changed", 0))
        if sidecar is not None:
            write_json_atomic(sidecar, {"speed": mean_timings})
    elif sidecar is not None and sidecar.is_file():
        stored = (read_json_or_none(sidecar) or {}).get("speed") or {}
        mean_timings = {key: float(value) for key, value in stored.items()}
    return records, mean_timings, counts


# ---------------------------------------------------------------------------
# one row
# ---------------------------------------------------------------------------


def _metric_cross_check(
    records: Sequence[ImageRecord],
    result: VariantResult,
    cfg: Config,
    logger: Any,
) -> dict[str, Any]:
    """Re-score this row's own detections with Ultralytics' matcher and AP code.

    The detections are held fixed, so a difference can only come from the metric.
    On the same detections the two agree to about 5e-5, which is what makes a
    restored row's number trustworthy next to a baseline row's: both were scored by
    an implementation this row has now checked independently.

    Raises:
        RuntimeError: when the disagreement is far too large to be a rounding
            difference, which would mean the metric is wrong and the row worthless.
    """
    tolerance = float(cfg.evaluation.cross_check_tolerance)
    metric = score_with_ultralytics(
        records, list(EXDARK_TO_COCO_ID.values()), COCO_IOU_THRESHOLDS
    )
    own_map50 = float(result.map50)
    own_map95 = float(result.map50_95)
    their_map50 = float(metric["map50"])
    their_map95 = float(metric["map50_95"])
    # A nan on either side means nothing was compared, and ``nan > tolerance`` is False: the
    # comparison used to pass such a row silently and record ``within_tolerance`` False with no
    # reason, so it looked checked and was not. A row that cannot be checked is refused, and the
    # message says which side had no value rather than blaming the metric.
    missing = [
        name
        for name, value in (
            ("this row's mAP@0.5", own_map50),
            ("this row's mAP@0.5:0.95", own_map95),
            ("Ultralytics' mAP@0.5", their_map50),
            ("Ultralytics' mAP@0.5:0.95", their_map95),
        )
        if not math.isfinite(value)
    ]
    if missing:
        raise RuntimeError(
            f"the cross-check has nothing to compare: {', '.join(missing)} is not a number. "
            "A metric with no value usually means no class in this row has a ground-truth "
            "object to score, so the row is not a measurement and must not be written as one."
        )
    # Both aggregates are means over the classes that have ground truth: ours because a class
    # without one is nan and dropped, Ultralytics' because ap_per_class iterates the unique
    # classes of its target array. That is why they are comparable at all, and the join below
    # keeps them that way: a class scored on one side only is named rather than silently
    # counted as a disagreement.
    ours = {
        int(item.coco_id): float(item.ap50) for item in (getattr(result, "classes", None) or [])
    }
    theirs = {
        int(coco_id): float(values[0])
        for coco_id, values in (metric.get("per_class") or {}).items()
    }
    shared = sorted(set(ours) & set(theirs))
    one_sided = sorted(set(ours) ^ set(theirs))
    per_class = {
        coco_id: round(theirs[coco_id] - ours[coco_id], 5)
        for coco_id in shared
        if math.isfinite(ours[coco_id]) and math.isfinite(theirs[coco_id])
    }
    difference = abs(their_map50 - own_map50)
    difference_95 = abs(their_map95 - own_map95)
    if one_sided:
        # Only possible when the two sides scored different class sets, which the two
        # definitions above make impossible today. If it ever happens, the aggregates are not
        # two means of one thing, so they are recomputed over the classes both sides scored
        # before they are compared.
        shared_ours = [ours[coco_id] for coco_id in shared if math.isfinite(ours[coco_id])]
        shared_theirs = [theirs[coco_id] for coco_id in shared if math.isfinite(theirs[coco_id])]
        if shared_ours and shared_theirs:
            difference = abs(float(np.mean(shared_theirs)) - float(np.mean(shared_ours)))
            logger.warning(
                "the two metrics scored different class sets (%d class(es) on one side only); "
                "their mAP is compared over the %d class(es) both scored",
                len(one_sided),
                len(shared),
            )
    logger.info(
        "cross-check (%s): own mAP@0.5 %.5f, Ultralytics' metric on the same "
        "detections %.5f (difference %.6f, tolerance %.3f, %d class(es) compared)",
        result.preprocessing,
        own_map50,
        their_map50,
        difference,
        tolerance,
        len(shared),
    )
    if difference > tolerance:
        # The configured tolerance is the limit, not a warning level. Warning up to
        # 0.10 mAP and failing only beyond it meant a row could disagree with the
        # reference metric by twenty times its own stated tolerance and still be
        # written out as a measurement.
        raise RuntimeError(
            f"this row's mAP@0.5 ({result.map50:.4f}) disagrees with Ultralytics' metric "
            f"on the very same detections ({float(metric['map50']):.4f}) by {difference:.4f}, "
            f"above the {tolerance:.3f} tolerance; the metric is not the one the baseline "
            "rows were scored with."
        )
    if difference_95 > tolerance:
        raise RuntimeError(
            f"this row's mAP@0.5:0.95 ({result.map50_95:.4f}) disagrees with Ultralytics' "
            f"metric on the same detections ({float(metric['map50_95']):.4f}) by "
            f"{difference_95:.4f}, above the {tolerance:.3f} tolerance."
        )
    return {
        "map50": round(their_map50, 5),
        "map50_95": round(their_map95, 5),
        "difference": round(difference, 6),
        "difference_95": round(difference_95, 6),
        "tolerance": tolerance,
        "within_tolerance": difference <= tolerance,
        "classes_scored": metric.get("classes_scored"),
        # The join, kept in the row so a reader can see the two metrics were compared on the
        # same classes rather than on whatever each happened to have.
        "classes_compared": shared,
        "classes_one_sided": one_sided,
        "per_class_difference": per_class,
    }


def measure_row(
    *,
    cfg: Config,
    gt: GroundTruthIndex,
    detector: Any,
    detector_spec: Any,
    restoration: RestorationCheckpoint,
    model: torch.nn.Module,
    device: str,
    logger: Any,
    row_dir: Path,
    chunk_images: int = 512,
    cache_dir: Path | None = None,
    resume: bool = True,
    amp: bool = True,
    cross_check: bool = True,
    subset: bool = False,
    max_pixels: int = 0,
    alpha: float = 1.0,
    measure_quality: bool = True,
    allow_unchanged: bool = False,
) -> tuple[VariantResult, dict[str, Any]]:
    """Measure one restoration checkpoint with one detector: exactly one row.

    Args:
        cfg: Effective configuration; every detector setting comes from it.
        gt: Ground truth of the images to measure, in order.
        detector: The loaded frozen detector.
        detector_spec: Its configured name, role and weights.
        restoration: Which trained checkpoint is being measured.
        model: The restorer built from that checkpoint.
        device: Torch device string.
        logger: Logger.
        row_dir: Where this row's figures are written.
        chunk_images: Images per cached chunk.
        cache_dir: Where the chunks are kept, or ``None`` for no cache.
        resume: Reuse chunks from an earlier attempt.
        amp: fp16 for the restoration pass on a GPU.
        cross_check: Re-score the detections with Ultralytics' metric.
        subset: Whether ``gt`` is a prefix of the test split rather than all of it.
            Recorded so a smoke row can never be mistaken for a measurement.
        max_pixels: Largest frame restored at native resolution; see
            :class:`RestorerTransform`.
        alpha: Weight on the restored frame; ``1.0`` is the plain restored row. See
            :class:`BlendTransform`.
        measure_quality: Compute BRISQUE on the raw and the restored frame per image, and
            write ``quality.json`` beside the row's chunks. It is the x-axis of the transfer
            coefficient; a row without it cannot enter that regression.
        allow_unchanged: Write the row even when the restorer changed no frame at all.
            Off by default: a restorer that returns its input leaves the detector looking at
            the baseline, so the row would be the baseline wearing the restorer's name, and
            it is refused instead. Turn it on only for a deliberate identity control or a
            test double, where the point is to show the row equals the baseline; such a row
            is written with ``status`` ``"no_change"`` and the table says it is not a result.

    Returns:
        The scored row and the dictionary that is written to ``row.json``.

    Raises:
        RuntimeError: when the restorer changed no frame and ``allow_unchanged`` is false.
    """
    quality = (
        QualityObserver(lpips_net=str(getattr(cfg.evaluation, "lpips_net", "alex")))
        if measure_quality
        else None
    )
    plain = RestorerTransform(model, device, amp=amp, max_pixels=max_pixels)
    transform: RestorerTransform | BlendTransform = (
        plain if float(alpha) == 1.0 else BlendTransform(plain, alpha)
    )
    label = blend_label(restoration.family, restoration.seed, alpha)
    fingerprint = cache_fingerprint(
        cfg,
        detector_spec,
        restoration,
        chunk_images,
        max_pixels,
        gt_sha256=ground_truth_sha256(gt),
        alpha=alpha,
        quality=quality.axis if quality is not None else None,
        frames=frames_sha256(gt, cfg, logger),
    )
    records, speed, chunks = collect_records(
        detector,
        cfg,
        gt,
        transform,
        device,
        logger,
        cache_dir=cache_dir,
        chunk_images=chunk_images,
        resume=resume,
        fingerprint=fingerprint,
        label=label,
        observer=quality,
        working_size=int(getattr(cfg.stage3, "working_size", 0)),
    )
    # Split the two costs the chunk cache carries: the restoration is Stage 3's own
    # overhead, the rest is the detector and stays comparable with a baseline row.
    restored_frames = int(speed.get("restore_images") or transform.images)
    restore_seconds = float(speed.get("restore_seconds") or transform.seconds)
    restore_ms = (
        round(restore_seconds / restored_frames * 1000.0, 3) if restored_frames else None
    )
    # Frames the restorer actually changed. Read from the chunk sidecar when the frames came
    # from the cache, because a resumed row never calls the transform and its own counter
    # would then read zero, which is the one value that has to mean "nothing changed".
    stored_changed = speed.get("restore_changed")
    changed_frames = int(
        stored_changed if stored_changed is not None else getattr(transform, "changed", 0)
    )
    changed_known = stored_changed is not None or transform.images > 0
    if changed_known and changed_frames == 0 and not allow_unchanged:
        raise RuntimeError(
            f"the {restoration.family} checkpoint at {restoration.run_dir} changed none of "
            f"the {len(records)} frame(s) it was given: every frame it returned is "
            "byte-identical to the raw frame, so this row would be the baseline row wearing "
            "the restorer's name. Nothing is written for it. Check the checkpoint (an "
            "untrained or collapsed generator, or the wrong weights) before measuring it "
            "again, or pass allow_unchanged for a deliberate identity control."
        )
    detector_speed = {
        key: value for key, value in speed.items() if not key.startswith("restore_")
    }
    stem = f"{detector_spec.name}_{restoration.family}_seed{restoration.seed}"
    if float(alpha) != 1.0:
        stem += f"_alpha{float(alpha):g}"
    result = score_records(
        records,
        spec=detector_spec,
        label=label,
        stem=stem,
        model=detector,
        cfg=cfg,
        gt=gt,
        logger=logger,
        run_dir=row_dir,
        speed=detector_speed,
    )
    # The instrument this row was measured with, recorded once on the result and read back
    # for the row: the same field every other stage's row carries.
    result.weights_sha256, result.weights_digest_source = detector_weights_digest(
        detector_spec.weights, detector
    )
    check = _metric_cross_check(records, result, cfg, logger) if cross_check else None
    row: dict[str, Any] = {
        "stage": "stage3",
        "status": "no_change" if changed_known and changed_frames == 0 else "ok",
        "model": detector_spec.name,
        "role": detector_spec.role,
        "detector_weights": detector_spec.weights,
        # Which bytes of that file produced this row, and how the digest was taken. A row is
        # the record of a measurement, and the instrument is half of it.
        "detector_weights_sha256": result.weights_sha256,
        "detector_weights_digest_source": result.weights_digest_source,
        "preprocessing": result.preprocessing,
        "family": restoration.family,
        "seed": restoration.seed,
        "checkpoint": restoration.which,
        "checkpoint_epoch": restoration.epoch,
        "reported_weights": restoration.weights,
        "generator_parameters": restoration.parameters,
        # Recorded relative to the project root: a Stage 3 row measured on a laptop and
        # read by a session on Colab has to name the run the way the reader can find it.
        "restoration_run": record_path(restoration.run_dir, cfg.project_root),
        # The 440/45 split the checkpoint trained on. Carried into the row so the table
        # can refuse to average two seeds that saw different frames.
        "split_fingerprint": restoration.split_fingerprint,
        "published": bool(getattr(restoration, "published", False)),
        "licence": str(getattr(restoration, "licence", "")),
        "images": result.images,
        "instances": result.instances,
        "subset": bool(subset),
        "map50": result.map50,
        "map50_ci": [result.map50_low, result.map50_high],
        "map50_95": result.map50_95,
        "map50_95_ci": [result.map50_95_low, result.map50_95_high],
        "restore_ms": restore_ms,
        "restored_frames": restored_frames,
        "restore_tiled_frames": transform.tiled,
        # The geometry every frame in this row was reduced to. A row that does not record it
        # cannot be compared with a row that used a different size, and the report prints it
        # for exactly that reason.
        "working_size": int(getattr(cfg.stage3, "working_size", 0)),
        # What the network is actually shown. The detector letterboxes every frame to a square
        # imgsz with scaleup on, so this is 640x640 for every frame in every arm whatever the
        # working size is. Both numbers go in the row because they answer different questions:
        # the working size is the resolution the frame was preprocessed or restored at, the
        # imgsz is what the network saw, and a reader comparing our 640 with a paper's 640
        # needs to know which one it is.
        "network_input_imgsz": int(cfg.baseline.imgsz),
        "network_input_note": (
            "square letterbox to imgsz, aspect preserved by padding, scaleup on "
            "(ultralytics rect=False); the working size is not the network's input size"
        ),
        "frames_downscaled": int(chunks.get("frames_downscaled", 0)),
        # The other half of the count: frames already at or below the working size, left
        # untouched. A row that only said "downscaled: 69" leaves a reader guessing whether
        # the other 2,494 were resized too.
        "frames_kept_at_size": int(result.images) - int(chunks.get("frames_downscaled", 0)),
        "largest_source_area_px": int(chunks.get("largest_source_area_px", 0)),
        "quality_axis": None if quality is None else quality.axis,
        "quality_images": 0 if quality is None else len(quality.rows),
        "quality_failures": 0 if quality is None else len(quality.failures),
        "quality_change_images": 0 if quality is None else len(quality.change),
        "quality_change_failures": 0 if quality is None else len(quality.change_failures),
        "blend_alpha": float(alpha),
        # The effective n of the row: frames whose pixels the restorer changed at all. For a
        # blended row this is the frames where the blend differs from the raw frame; for a
        # plain restored row, the frames the restorer changed. ``None`` only when nothing
        # recorded it, which a row measured before this field existed cannot say.
        "blend_changed_frames": changed_frames if changed_known else None,
        "frames_changed": changed_frames if changed_known else None,
        "max_restore_pixels": int(max_pixels),
        "amp": transform.amp,
        "chunk_images": int(chunk_images),
        "chunks": chunks,
        "cache_fingerprint": fingerprint,
        "speed": {key: round(value, 3) for key, value in detector_speed.items()},
        "metric_cross_check": check,
        "settings": {
            "split": str(cfg.baseline.split),
            "imgsz": int(cfg.baseline.imgsz),
            "conf": float(cfg.baseline.conf),
            "iou": float(cfg.baseline.iou),
            "max_det": int(getattr(cfg.baseline, "max_det", 0)),
            "bootstrap_iterations": int(cfg.evaluation.bootstrap_iterations),
            "bootstrap_confidence": float(cfg.evaluation.bootstrap_confidence),
            "bootstrap_seed": int(cfg.evaluation.bootstrap_seed),
            "brightness_bins": list(cfg.evaluation.brightness_bins),
            "size_bins": list(cfg.evaluation.size_bins),
        },
        "variant": result.as_dict(),
        "figures": result.figures,
    }
    if quality is not None:
        row["quality_file"] = str(quality.write(row_dir / "quality.json"))
        if quality.failures:
            logger.warning(
                "%d frame(s) could not be scored for quality, for example %s",
                len(quality.failures),
                quality.failures[0],
            )
    return result, row


# ---------------------------------------------------------------------------
# writing a row, in the baseline table's own layout
# ---------------------------------------------------------------------------


def result_frame(result: VariantResult) -> pd.DataFrame:
    """One row per class and one overall row, in ``results.csv``'s column layout.

    The layout is built by :func:`src.evaluate.results_frame`, the function the Stage 1
    writer uses, so a Stage 3 row cannot drift from the table it is concatenated with.
    """
    return results_frame([result])


#: The geometry fields every row carries, in the order they are stamped onto its frame.
GEOMETRY_COLUMNS = (
    "working_size",
    "frames_downscaled",
    "frames_kept_at_size",
    "largest_source_area_px",
    "network_input_imgsz",
)


def with_geometry(frame: pd.DataFrame, row: Mapping[str, Any]) -> pd.DataFrame:
    """Stamp a row's frame geometry onto every line of its ``results.csv``.

    Stage 4 reads ``results.csv``, so a number that only lives in ``row.json`` does not exist
    for the statistics: the frame-geometry guard read a column that was never written and
    concluded every row was measured at native size, which is the opposite of what a run at
    ``working_size 640`` did. Stamping it here means the guard has something to refuse.
    """
    stamped = frame.copy()
    for column in GEOMETRY_COLUMNS:
        stamped[column] = row.get(column)
    return stamped


def strata_frame(result: VariantResult) -> pd.DataFrame:
    """The per-brightness and per-size rows, in ``results_strata.csv``'s layout.

    Built by :func:`src.evaluate.strata_frame`, the same function the Stage 1 writer
    calls, so the two strata tables have the same columns by construction.
    """
    return _strata_frame([result])


def write_row_outputs(
    result: VariantResult, row: dict[str, Any], row_dir: Path
) -> dict[str, str]:
    """Write one row: its JSON, its ``results.csv`` layout and its strata file."""
    row_dir = Path(row_dir)
    row_dir.mkdir(parents=True, exist_ok=True)
    results_csv = row_dir / "results.csv"
    strata_csv = row_dir / "results_strata.csv"
    write_frame_csv(with_geometry(result_frame(result), row), results_csv)
    write_frame_csv(strata_frame(result), strata_csv)
    row_path = row_dir / "row.json"
    write_json(row_path, row)
    return {
        "row_json": str(row_path),
        "results_csv": str(results_csv),
        "results_strata_csv": str(strata_csv),
    }


# ---------------------------------------------------------------------------
# the grid: which checkpoints exist, and what the table says
# ---------------------------------------------------------------------------


def discover_restoration_runs(
    runs_root: Path, recipe: str | None = None, logger: Any = None
) -> list[Path]:
    """Every Stage 2 run under ``runs_root`` that has a finished checkpoint.

    The same rule ``scripts/evaluate_stage2.py`` uses: a directory named
    ``*stage2-*`` carrying ``results.json`` and ``config.yaml``, plus a ``last.pt``
    so an evaluation directory can never be mistaken for a training run.

    Args:
        runs_root: The ``outputs/runs`` tree.
        recipe: When given, only runs recorded under this recipe fingerprint. The restore
            cell brings trained runs back from the Drive, including the withdrawn amp-on ones,
            and measuring one of those would put it in the same table as the re-measured rows
            with nothing saying so.
        logger: Where the runs left out by the recipe filter are named.

    Returns:
        The run directories to measure, oldest first.
    """
    runs_root = Path(runs_root)
    found: list[Path] = []
    skipped: list[tuple[str, str]] = []
    for path in sorted(runs_root.glob("*stage2-*")):
        if not (
            (path / "results.json").is_file()
            and (path / "config.yaml").is_file()
            and (path / "last.pt").is_file()
        ):
            continue
        if recipe is not None:
            recorded = _recorded_recipe(path)
            if recorded != recipe:
                skipped.append((path.name, (recorded or "unrecorded")[:12]))
                continue
        found.append(path)
    if skipped and logger is not None:
        for name, recorded in skipped:
            logger.warning(
                "skipping %s: it was trained with recipe %s..., not the approved one; "
                "pass --any-recipe to measure it anyway",
                name,
                recorded,
            )
    return found


def _recorded_recipe(run_dir: Path) -> str | None:
    """The recipe fingerprint a Stage 2 run recorded, or ``None`` when it recorded none."""
    summary = read_json_or_none(Path(run_dir) / "results.json")
    if isinstance(summary, dict):
        recorded = summary.get("recipe_fingerprint") or (
            summary.get("config") or {}
        ).get("recipe_fingerprint")
        if recorded:
            return str(recorded)
    return None


def read_baseline_rows(
    runs_root: Path, models: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    """Overall rows of any Stage 1 baseline run under ``runs_root``.

    Read from ``results.csv``, the file a baseline run already wrote, so the
    headline table carries the baseline rows without a second baseline run. When a
    variant was measured more than once, the newest file wins.
    """
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(Path(runs_root).glob("*baseline*/results.csv")):
        frame = pd.read_csv(path)
        if "level" not in frame:
            continue
        for record in frame[frame["level"] == "overall"].to_dict("records"):
            model = str(record.get("model"))
            if models and model not in set(models):
                continue
            record["source"] = str(path)
            found[(model, str(record.get("preprocessing")))] = record
    return list(found.values())


def _finite(value: Any) -> float | None:
    """``value`` as a float, or ``None`` when it is missing or not a number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _mean_std(values: Sequence[float | None]) -> tuple[float | None, float | None]:
    """Mean and sample standard deviation over the values that exist."""
    finite = [value for value in values if value is not None]
    if not finite:
        return None, None
    mean = sum(finite) / len(finite)
    if len(finite) < 2:
        return mean, None
    variance = sum((value - mean) ** 2 for value in finite) / (len(finite) - 1)
    return mean, variance**0.5


def aggregate_table(
    rows: Sequence[dict[str, Any]], baseline_rows: Sequence[dict[str, Any]] = ()
) -> dict[str, Any]:
    """The headline table: the baseline rows, then one line per family per detector.

    A restoration line is the mean and the sample standard deviation over the seeds
    that were measured, because a single run says nothing about how much the number
    moves between runs. The interval inside a single row is a different quantity:
    a bootstrap over images, which describes the test split, not the training run.
    """
    # Keyed by alpha as well as family: a blended row is a different pixel path on the
    # same checkpoint, and averaging it into the family's mean would fold the dose
    # response into the headline number.
    # A restored row and a baseline row are only comparable if the detector was handed
    # frames of the same size. The baseline lines used to come from the Stage 1 run, which
    # measures at native size, so this table printed a pairing that Stage 4 refuses to
    # compute (`require_same_geometry` there) and a note asserting the geometry matched.
    # The guard is here now, on the table's own contents, so the table cannot be built
    # from rows that are not one experiment.
    require_same_geometry([*rows, *baseline_rows])
    by_family: dict[tuple[str, str, float], list[dict[str, Any]]] = {}
    for row in rows:
        alpha = float(row.get("blend_alpha", 1.0) or 1.0)
        by_family.setdefault((str(row["model"]), str(row["family"]), alpha), []).append(row)

    families: list[dict[str, Any]] = []
    duplicates: list[str] = []
    for (model, family, alpha), group in sorted(by_family.items()):
        # One row per seed counts once. Two checkpoints of the same seed (a run and
        # its resumed continuation, or `last` next to `best`) are the same draw of
        # the same seed, so the most trained one stands for it and the extra rows
        # are reported rather than averaged in as if they were another seed.
        by_seed: dict[int, dict[str, Any]] = {}
        for item in sorted(group, key=lambda entry: int(entry.get("checkpoint_epoch", 0))):
            by_seed[int(item["seed"])] = item
        if len(by_seed) != len(group):
            duplicates.append(
                f"{model} {family}: {len(group)} rows over {len(by_seed)} seed(s); the "
                "mean uses the most trained row of each seed"
            )
        group = [by_seed[seed] for seed in sorted(by_seed)]
        # One experiment, repeated over seeds. Two seeds trained on different 440/45
        # splits are two different experiments: averaging them would report a number no
        # seed produced, and the split decides which frames chose each run's best epoch.
        # A row with no fingerprint predates the field (or is a published arm) and cannot
        # contradict one that has it.
        splits = sorted({str(item.get("split_fingerprint") or "") for item in group} - {""})
        if len(splits) > 1:
            raise ValueError(
                f"{model} {family}: the seeds were trained on different train/validation "
                f"splits ({', '.join(value[:12] for value in splits)}), so their mean is not "
                "a mean over one experiment. Re-measure the seeds on the split the paper "
                "describes, or report them as separate rows."
            )
        map50_mean, map50_std = _mean_std([_finite(item["map50"]) for item in group])
        map95_mean, map95_std = _mean_std([_finite(item["map50_95"]) for item in group])
        restore = [_finite(item.get("restore_ms")) for item in group]
        # Which seeds the mean actually covers. `_mean_std` averages over the values that
        # exist, so a seed whose metric did not compute silently leaves the average while
        # staying in the seed list beside it - a mean over two seeds printed as a mean over
        # three. The list below is the one the mean used, and the seeds it dropped are named.
        used: dict[str, list[int]] = {}
        for metric in ("map50", "map50_95"):
            used[metric] = [int(item["seed"]) for item in group if _finite(item[metric]) is not None]
            dropped = sorted(set(int(item["seed"]) for item in group) - set(used[metric]))
            if dropped:
                duplicates.append(
                    f"{model} {family}: seed(s) {dropped} have no finite {metric}, so its mean "
                    f"and standard deviation are over seed(s) {used[metric]}, not over "
                    f"{[int(item['seed']) for item in group]}"
                )
        families.append(
            {
                "model": model,
                "family": family,
                "alpha": alpha,
                "seeds": [int(item["seed"]) for item in group],
                "seeds_used": used,
                # The split every seed in this mean trained on, so the table says which
                # frames the number describes.
                "split_fingerprint": splits[0] if splits else "",
                "map50": {"mean": map50_mean, "std": map50_std,
                          "values": [_finite(item["map50"]) for item in group]},
                "map50_95": {"mean": map95_mean, "std": map95_std,
                             "values": [_finite(item["map50_95"]) for item in group]},
                "restore_ms": {"mean": _mean_std(restore)[0]},
                "images": int(group[0]["images"]),
                # The effective n of a blended row: frames the detector saw changed at
                # all. A row that reports mAP without it is hiding its own sample size.
                "changed_frames": None if group[0].get("blend_changed_frames") is None
                else int(group[0]["blend_changed_frames"]),
                "tiled_frames": sum(int(item.get("restore_tiled_frames") or 0) for item in group),
                "subset": any(bool(item.get("subset")) for item in group),
            }
        )

    baseline = []
    for record in sorted(
        baseline_rows, key=lambda item: (str(item.get("model")), str(item.get("preprocessing")))
    ):
        baseline.append(
            {
                "model": str(record.get("model")),
                "preprocessing": str(record.get("preprocessing")),
                "map50": _finite(record.get("ap50")),
                "map50_low": _finite(record.get("ap50_low")),
                "map50_high": _finite(record.get("ap50_high")),
                "map50_95": _finite(record.get("ap50_95")),
                "map50_95_low": _finite(record.get("ap50_95_low")),
                "map50_95_high": _finite(record.get("ap50_95_high")),
                "images": int(_finite(record.get("images")) or 0),
                "source": record.get("source"),
            }
        )
    return {
        "stage": "stage3",
        "models": sorted({str(row["model"]) for row in rows}),
        "warnings": duplicates,
        "baseline": baseline,
        "families": families,
        "rows": list(rows),
        "subset": any(bool(row.get("subset")) for row in rows),
    }


def _interval(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "-"
    return f"[{low:.4f}, {high:.4f}]"


def _spread(entry: dict[str, Any]) -> str:
    mean = entry.get("mean")
    std = entry.get("std")
    if mean is None:
        return "-"
    if std is None:
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


def table_markdown(table: dict[str, Any]) -> str:
    """The headline table as markdown, ready to be pasted into the thesis."""
    lines = [
        "# Stage 3: the frozen detector on restored ExDark",
        "",
        (
            "Every row is the same frozen detector on the same ExDark test split, with the "
            "Stage 1 protocol: published COCO weights, no training, no threshold tuning, the "
            "twelve ExDark classes scored in COCO space, and a percentile bootstrap over "
            "images for the interval. The only difference between a baseline row and a "
            "restoration row is the frame that goes into the detector."
        ),
        "",
        "| detector | frame | seed ids | mAP@0.5 | mAP@0.5:0.95 | images |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    models = table.get("models") or []
    for model in models:
        for record in table["baseline"]:
            if record["model"] != model:
                continue
            lines.append(
                f"| {model} | {record['preprocessing']} | - | "
                f"{_cell(record['map50'])} {_interval(record['map50_low'], record['map50_high'])} | "
                f"{_cell(record['map50_95'])} "
                f"{_interval(record['map50_95_low'], record['map50_95_high'])} | "
                f"{record['images']} |"
            )
        for entry in table["families"]:
            if entry["model"] != model or float(entry.get("alpha", 1.0)) != 1.0:
                continue
            # The seeds the mean is over, which is the list `_mean_std` used. A seed whose
            # metric did not compute is not in it, and the count it was dropped from is named.
            used = (entry.get("seeds_used") or {}).get("map50") or entry["seeds"]
            seeds = ", ".join(str(seed) for seed in used)
            if len(used) != len(entry["seeds"]):
                seeds += f" of {len(entry['seeds'])}"
            lines.append(
                f"| {model} | {entry['family']} | {seeds} | {_spread(entry['map50'])} | "
                f"{_spread(entry['map50_95'])} | {entry['images']} |"
            )

    lines += [
        "",
        (
            "A restoration line is the mean and the sample standard deviation over seeds. "
            "The interval in a baseline line is the bootstrap over images from that run, "
            "which describes the test split rather than the training run; a per-seed row "
            "with its own interval is in `stage3_table.csv` and in each row's `row.json`."
        ),
        "",
        "## Per seed",
        "",
        (
            "| detector | frame | seed | epoch | weights | mAP@0.5 | mAP@0.5:0.95 | "
            "restore ms/frame | frames changed |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in sorted(
        (item for item in table["rows"] if float(item.get("blend_alpha", 1.0) or 1.0) == 1.0),
        key=lambda item: (item["model"], item["family"], item["seed"]),
    ):
        restore = row.get("restore_ms")
        changed = row.get("blend_changed_frames")
        changed_cell = "-" if changed is None else f"{int(changed)} of {int(row['images'])}"
        lines.append(
            f"| {row['model']} | {row['family']} | {row['seed']} | {row['checkpoint_epoch']} | "
            f"{row['reported_weights']} | {_cell(row['map50'])} | {_cell(row['map50_95'])} | "
            f"{'-' if restore is None else f'{restore:.1f}'} | {changed_cell} |"
        )

    blended = [
        entry for entry in table["families"] if float(entry.get("alpha", 1.0)) != 1.0
    ]
    if blended:
        lines += [
            "",
            "## Alpha dose response",
            "",
            (
                "The detector shown `alpha * restored + (1 - alpha) * raw`. This is a curve "
                "through fixed points, not a fitted dose-response: the alphas are chosen, "
                "not sampled, so a slope across them is a description of these rows and not "
                "an estimate of anything. The last column is the effective n - the frames "
                "whose pixels the restorer actually changed, which is what any comparison "
                "on that row rests on."
            ),
            "",
            "| detector | frame | alpha | seed ids | mAP@0.5 | mAP@0.5:0.95 | frames changed |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for entry in sorted(
            blended, key=lambda item: (item["model"], item["family"], item["alpha"])
        ):
            # The seeds the mean is over, which is the list `_mean_std` used. A seed whose
            # metric did not compute is not in it, and the count it was dropped from is named.
            used = (entry.get("seeds_used") or {}).get("map50") or entry["seeds"]
            seeds = ", ".join(str(seed) for seed in used)
            if len(used) != len(entry["seeds"]):
                seeds += f" of {len(entry['seeds'])}"
            lines.append(
                f"| {entry['model']} | {entry['family']} | {entry['alpha']:g} | {seeds} | "
                f"{_spread(entry['map50'])} | {_spread(entry['map50_95'])} | "
                f"{'-' if entry['changed_frames'] is None else entry['changed_frames']} "
                f"of {entry['images']} |"
            )

    lines += ["", "## Notes", ""]
    # Every restored row, blended or not. A plain row that changed no frame is refused before
    # it reaches the table, but a row loaded from an older run can still say so, and a row that
    # changed a few frames out of thousands is measured on those few.
    for entry in table["families"]:
        changed = entry.get("changed_frames")
        if changed is None:
            lines.append(
                f"- {entry['family']}: this row does not record how many frames it changed "
                "(it was measured before the count existed), so its effective n is unknown."
            )
        elif changed == 0:
            lines.append(
                f"- **{entry['family']}"
                + (f" at alpha {entry['alpha']:g}" if float(entry.get("alpha", 1.0)) != 1.0 else "")
                + ": the restorer changed no frame at all, so this row is the baseline row "
                "under another name and is not a result.** It is written only for a "
                "deliberate identity control; do not read it as a restoration row."
            )
        elif changed < entry["images"]:
            lines.append(
                f"- {entry['family']}"
                + (f" at alpha {entry['alpha']:g}" if float(entry.get("alpha", 1.0)) != 1.0 else "")
                + f": the restorer left {entry['images'] - changed} of {entry['images']} "
                "frames byte-identical to the raw frame, so this row is measured on the "
                f"other {changed}."
            )
    tiled = sum(int(entry.get("tiled_frames") or 0) for entry in table["families"])
    if tiled:
        lines.append(
            f"- {tiled} frame(s) across the restoration rows were larger than "
            "`stage3.max_restore_pixels` and were restored in tiles at native resolution, "
            "never downscaled. The count is in every row's `restore_tiled_frames`."
        )
    for warning in table.get("warnings") or []:
        lines.append(f"- {warning}.")
    if table.get("subset"):
        lines.append(
            "- **This table is a subset run.** At least one row was measured on the first "
            "images of the split, not all of them; its numbers are a smoke test and not a "
            "result. Check the `images` column against the split size."
        )
    sizes = {
        int(row.get("working_size") or 0)
        for row in list(table.get("rows") or []) + list(table.get("baseline") or [])
    }
    if not table.get("baseline"):
        lines.append(
            "- This table has **no comparison baseline**: no baseline row was re-measured in "
            "this run, so the restoration lines below stand alone. The Stage 1 rows are not "
            "a substitute - they were measured at native frame size, and a restored row "
            "beside them would differ in geometry as well as in treatment. Re-run the "
            "baseline pass (`--baseline-only` measures it without the restoration rows)."
        )
    if sizes and sizes != {0}:
        size = max(sizes)
        lines.append(
            "- A restoration row detects on the restored frame itself, never on a "
            "cropped or re-encoded copy. Every frame, baseline and restored, was first "
            f"downscaled so its long side is at most **{size} px** (`stage3.working_size`), "
            "and its ground-truth boxes were scaled by the same factor, so object scale "
            "and aspect ratio are the same in every row of this table. The baseline lines "
            "are this run's own re-measurement at that size, not the Stage 1 rows, which "
            "were measured at native size."
        )
    else:
        lines.append(
            "- A restoration row detects on the restored frame itself, never on a resized, "
            "cropped or re-encoded copy: with `stage3.working_size` at 0 the frame handed "
            "to the detector has the native width and height of the raw frame in the "
            "baseline row above it, so object scale, aspect ratio and the detector's "
            "letterbox are unchanged between the two."
        )
    scaled: dict[tuple[str, int], dict[str, int]] = {}
    for row in table["rows"]:
        count = int(row.get("restore_tiled_frames") or 0)
        if not count:
            continue
        key = (str(row["family"]), int(row["seed"]))
        scaled[key] = {"frames": count, "images": int(row["images"])}
    for (family, seed), entry in sorted(scaled.items()):
        lines.append(
            f"- {family} seed {seed}: {entry['frames']} of {entry['images']} frames were larger "
            "than `stage3.max_restore_pixels` and were restored at native resolution in overlapping "
            "tiles, not downscaled. Nothing is resampled, so these frames follow the same pixel "
            "path as the rest; the tiles only bound memory."
        )
    lines.append(
        "- `restore ms/frame` is wall time on the machine that produced the run and is not "
        "comparable across machines; the detector's own per-image timings are in the "
        "rows and are the ones comparable to the baseline rows."
    )
    lines.append(
        "- A row's `metric_cross_check` re-scores that row's detections with Ultralytics' "
        "matcher and AP code; agreement there is the evidence that a restored row went "
        "through the same metric as a baseline row."
    )
    lines.append("")
    return "\n".join(lines)


def _cell(value: float | None) -> str:
    """A number for a table cell, or a dash when it is missing."""
    return "-" if value is None else f"{value:.4f}"


# ---------------------------------------------------------------------------
# the baseline variants, measured through the same per-image path
# ---------------------------------------------------------------------------
#
# A paired test needs pairs. Stage 1 wrote aggregate and strata rows only, so the raw,
# gamma and CLAHE frames have no per-image detections behind them, and the only paired
# unit left would be the seed - three of them, where a signed-rank test cannot reach
# significance at all. So this stage measures those three variants again, frame by
# frame, through `_predict_records`: the same function Stage 1 used, with the same
# preprocessing, so the row it produces is the same row rather than a lookalike.
#
# Two things make that safe rather than a second baseline. The detections are cached
# like everything else, so the cost is paid once. And the recomputed row is compared
# field by field against the Stage 1 row: a difference in mAP, in an interval or in a
# per-class AP is an error that stops the run, not a warning in a log.

#: Folder, under `outputs/cache`, holding the per-image baseline detections.
BASELINE_CACHE_FOLDER = "stage3-baseline"

#: Where the per-frame hashes of a split are kept, so the cost is one pass over the frames.
FRAME_MANIFEST_FOLDER = "frame-manifest"


def baseline_cache_dir(cfg: Config, model_spec: Any, preprocess: PreprocessSpec) -> Path:
    """Where one baseline variant's per-image detections are cached.

    ``outputs/cache/stage3-baseline/<detector>-<variant>``: outside the run
    directories, because the cache belongs to the measurement rather than to the run
    that happened to need it, and the next run reuses it.
    """
    root = Path(cfg.outputs.runs_root).parent / "cache" / BASELINE_CACHE_FOLDER
    return root / f"{model_spec.name}-{preprocess.name}"


def baseline_fingerprint(
    cfg: Config,
    model_spec: Any,
    preprocess: PreprocessSpec,
    chunk_images: int,
    *,
    gt_sha256: str,
    frames: str = "",
) -> dict[str, Any]:
    """Everything that would make a cached baseline chunk wrong if it changed."""
    if not gt_sha256:
        raise ValueError("a baseline fingerprint needs the hash of the labels")
    return {
        "ground_truth_sha256": gt_sha256,
        # The pixels, not only the labels; see :func:`cache_fingerprint`.
        "frames_sha256": str(frames),
        "detector": model_spec.name,
        "weights": model_spec.weights,
        "imgsz": int(cfg.baseline.imgsz),
        "conf": float(cfg.baseline.conf),
        "iou": float(cfg.baseline.iou),
        "max_det": int(getattr(cfg.baseline, "max_det", 0)),
        "batch": int(cfg.baseline.batch),
        "split": str(cfg.baseline.split),
        "chunk_images": int(chunk_images),
        "preprocessing": preprocess.name,
        # Every parameter of the variant, read from the spec's own fields instead of a
        # hand-written list. The list named `clip_limit` and `tile_grid`, which are not fields
        # of `PreprocessSpec` (`clahe_clip_limit` and `clahe_tile_size` are), so both read 0.0
        # and changing the CLAHE settings left the cached detections valid: the row would
        # have carried the old variant's numbers under the new variant's label. Taking the
        # fields means a parameter added to the spec cannot be missing from the key either.
        "preprocessing_parameters": {
            field.name: getattr(preprocess, field.name)
            for field in dataclasses.fields(preprocess)
            if field.name != "name"
        },
        # The frame size the detections were made on. A baseline cached at native size cannot
        # be reused by a run that now works at 640, and the fingerprint is where that is
        # decided rather than where it is discovered.
        "working_size": int(getattr(cfg.stage3, "working_size", 0)),
        "purpose": "baseline reproduction, per-image records for Stage 4",
    }


def collect_baseline_records(
    detector: Any,
    cfg: Config,
    gt: GroundTruthIndex,
    model_spec: Any,
    preprocess: PreprocessSpec,
    device: str,
    logger: Any,
    *,
    chunk_images: int | None = None,
    resume: bool = True,
) -> tuple[list[ImageRecord], dict[str, float], dict[str, int]]:
    """Detect on every test image with one baseline preprocessing, chunk by chunk.

    Args:
        detector: Loaded detector.
        cfg: Effective configuration.
        gt: Ground truth for the split, in image order.
        model_spec: The detector's configured name and weights.
        preprocess: The variant to apply, exactly as Stage 1 applied it.
        device: Torch device string.
        logger: Logger.
        chunk_images: Images per cached chunk; defaults to ``stage3.chunk_images``.
        resume: Reuse chunks already on disk.

    Returns:
        The per-image records in image order, the mean timings, and the chunk counts.
    """
    size = int(chunk_images or cfg.stage3.chunk_images)
    return collect_records(
        detector,
        cfg,
        gt,
        None,
        device,
        logger,
        cache_dir=baseline_cache_dir(cfg, model_spec, preprocess),
        chunk_images=size,
        resume=resume,
        fingerprint=baseline_fingerprint(
            cfg,
            model_spec,
            preprocess,
            size,
            gt_sha256=ground_truth_sha256(gt),
            frames=frames_sha256(gt, cfg, logger),
        ),
        label=describe_preprocess(preprocess),
        spec=preprocess,
        # The baseline goes through the same resize as a restored row. A baseline measured at
        # native size next to a restoration measured at 640 is a comparison of two geometries
        # as well as two treatments, and no number in that table could be attributed to the
        # treatment alone.
        working_size=int(getattr(cfg.stage3, "working_size", 0)),
    )


def reproduce_baseline_row(
    records: Sequence[ImageRecord],
    speed: dict[str, float],
    model_spec: Any,
    preprocess: PreprocessSpec,
    detector: Any,
    cfg: Config,
    gt: GroundTruthIndex,
    logger: Any,
    run_dir: Path,
) -> VariantResult:
    """Score baseline detections with the same function that scores a restored row."""
    result = score_records(
        records,
        spec=model_spec,
        label=describe_preprocess(preprocess),
        stem=f"{model_spec.name}_{preprocess.name}_perimage",
        model=detector,
        cfg=cfg,
        gt=gt,
        logger=logger,
        run_dir=run_dir,
        speed=speed,
    )
    result.weights_sha256, result.weights_digest_source = detector_weights_digest(
        model_spec.weights, detector
    )
    return result


#: Columns a reproduction is compared on. The timings are left out because they measure
#: the machine, not the detector, and `parameters`/`gflops` because they come from the
#: loaded model rather than from the detections.
COMPARED_COLUMNS = (
    "instances",
    "precision",
    "precision_low",
    "precision_high",
    "recall",
    "recall_low",
    "recall_high",
    "ap50",
    "ap50_low",
    "ap50_high",
    "ap50_95",
    "ap50_95_low",
    "ap50_95_high",
    "images",
)


#: How far a recomputed baseline row is allowed to move before the run stops.
#:
#: Bit-exactness is a property of one machine, not a requirement of the science. The
#: Stage 1 row was measured on a T4 with ultralytics 8.4.233, torch 2.14.1+cu130 and the
#: headless OpenCV 4.14; the session that re-measures it may hold a different CUDA
#: build, a different GPU or a later Ultralytics patch, and any of those can move a
#: per-class precision by a few hundredths while leaving the headline mAP alone.
#:
#: The limits come from what was measured when this check was built, on a stack one
#: patch release away from his: mAP@0.5 moved by 0.0006, mAP@0.5:0.95 by 0.001, and the
#: largest per-class AP by 0.004. The limits are about three times that, which leaves
#: room for a different GPU and CUDA build while still catching anything that is really
#: a different measurement - a different checkpoint, split or preprocessing moves mAP by
#: far more than 0.002. Precision and recall are compared and reported but not gated:
#: at a fixed confidence threshold they swing by tenths on a handful of detections.
BASELINE_TOLERANCE = {
    "ap50": 0.002,
    "ap50_low": 0.002,
    "ap50_high": 0.002,
    "ap50_95": 0.002,
    "ap50_95_low": 0.002,
    "ap50_95_high": 0.002,
    "class_ap50": 0.02,
    "class_ap50_95": 0.02,
}

#: Fewest cells a reproduction has to compare before its verdict means anything.
#: A stored row of NaNs (or a stored row in a different shape) used to compare zero
#: values and still report ``matched`` True, which reads as a reproduced baseline.
MIN_COMPARED_VALUES = 12

#: Limits used when a proof asks for exactness: every number, to 1e-9.
EXACT_TOLERANCE = {column: 1e-9 for column in COMPARED_COLUMNS}


def _limit_for(column: str, level: str, tolerance: dict[str, float]) -> float:
    """The limit that applies to one cell, given its column and whether it is a class row.

    A class row is judged against the class limits for every AP column, interval ends
    included: a per-class AP moving by 0.002 is ordinary, and so is its interval moving
    with it. Precision and recall have no limit at all, because at a fixed confidence
    threshold they swing by tenths on a handful of detections; they are compared and
    reported, never gated.
    """
    if column in {"precision", "recall"} or column.startswith(("precision_", "recall_")):
        return float("inf")
    if level == "class":
        if column.startswith("ap50_95") and "class_ap50_95" in tolerance:
            return float(tolerance["class_ap50_95"])
        if column.startswith("ap50") and "class_ap50" in tolerance:
            return float(tolerance["class_ap50"])
    if column in tolerance:
        return float(tolerance[column])
    return float(tolerance.get(column, 0.0))


def compare_baseline_rows(
    recomputed: pd.DataFrame,
    stored: pd.DataFrame,
    *,
    tolerance: dict[str, float] | None = None,
    exact: bool = False,
    min_compared: int = MIN_COMPARED_VALUES,
) -> dict[str, Any]:
    """Compare a recomputed baseline row against the Stage 1 row, field by field.

    Two questions are answered separately. ``matched`` says whether every value is
    identical, which is what a proof on one machine asks. ``within_tolerance`` says
    whether every gated value sits inside :data:`BASELINE_TOLERANCE`, which is what the
    shipped check asks, because the stack that re-measures a row is not guaranteed to be
    the stack that produced it.

    Args:
        recomputed: The frame this stage produced, in ``results.csv``'s layout.
        stored: The Stage 1 frame for the same detector and variant.
        tolerance: Limits to use instead of :data:`BASELINE_TOLERANCE`.
        exact: Compare every number at 1e-9 instead, for a proof rather than a run.
        min_compared: Fewest non-NaN cells that have to be compared before the verdict
            may be a pass. Below it the comparison reports ``enough`` False and neither
            ``matched`` nor ``within_tolerance``, because a verdict over zero values
            is not a reproduction of anything.

    Returns:
        ``{matched, within_tolerance, compared, enough, min_compared, stored_values,
        max_difference, largest, failures, mismatches, missing, extra, tolerance}``. ``mismatches`` lists every cell that is
        not identical, ``failures`` only the cells outside the tolerance, and ``largest``
        the biggest difference per column, biggest first.
    """
    limits = dict(EXACT_TOLERANCE if exact else (tolerance or BASELINE_TOLERANCE))
    def keyed(frame: pd.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
        return {
            (str(row.get("level")), str(row.get("class"))): row
            for row in frame.to_dict("records")
        }

    left = keyed(recomputed)
    right = keyed(stored)
    missing = sorted(set(right) - set(left))
    extra = sorted(set(left) - set(right))
    mismatches: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    largest_by_column: dict[str, float] = {}
    compared = 0
    stored_values = 0
    largest = 0.0
    for key in sorted(set(left) & set(right)):
        for column in COMPARED_COLUMNS:
            if column not in left[key] or column not in right[key]:
                continue
            a = left[key][column]
            b = right[key][column]
            if b is not None and not (isinstance(b, float) and math.isnan(b)):
                try:
                    float(b)
                except (TypeError, ValueError):
                    pass
                else:
                    stored_values += 1
            if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
                continue
            compared += 1
            try:
                difference = abs(float(a) - float(b))
            except (TypeError, ValueError):
                continue
            largest = max(largest, difference)
            largest_by_column[column] = max(largest_by_column.get(column, 0.0), difference)
            cell = {
                "level": key[0],
                "class": key[1],
                "column": column,
                "stored": float(b),
                "recomputed": float(a),
                "difference": difference,
            }
            if difference > 0.0:
                mismatches.append(cell)
            limit = _limit_for(column, key[0], limits)
            if difference > limit:
                cell["limit"] = limit
                failures.append(cell)
    enough = compared >= int(min_compared) and stored_values > 0
    return {
        "matched": enough and not mismatches and not missing and not extra,
        "within_tolerance": enough and not failures and not missing and not extra,
        "compared": compared,
        "enough": enough,
        "min_compared": int(min_compared),
        "stored_values": stored_values,
        "max_difference": largest,
        "largest": dict(sorted(largest_by_column.items(), key=lambda item: -item[1])),
        "failures": failures,
        "mismatches": mismatches,
        "missing": [list(key) for key in missing],
        "extra": [list(key) for key in extra],
        "tolerance": "exact (1e-9 on every value)" if exact else limits,
    }


def per_image_index(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The index a later stage reads to find every row's per-image records.

    Written into the Stage 3 run directory as ``per_image.json``: for each detector
    and frame, where its cached chunks are and how many images they hold. Stage 4
    reads it instead of guessing where a cache lives.
    """
    return {
        "note": (
            "per-image detections behind every row of this run, so a paired test has "
            "one pair per image instead of one pair per seed"
        ),
        "rows": list(entries),
    }


def load_per_image_index(run_dir: Path) -> dict[str, Any]:
    """One Stage 3 run's ``per_image.json``, read, or an error that names it.

    The four readers of this file (``run_stats``, ``make_mde`` twice, ``find_failure_cases``)
    each called ``json.loads`` on it directly, so a half-written or truncated copy raised
    ``JSONDecodeError`` - no file, no run directory, no next step - from a script whose whole
    job is to explain a run that already finished.

    Args:
        run_dir: The Stage 3 run directory.

    Returns:
        The parsed index.

    Raises:
        ValueError: when the file is present and cannot be parsed, naming it and the fix.
    """
    path = Path(run_dir) / "per_image.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"{path} cannot be parsed as the per-image index ({type(exc).__name__}): Stage 3 "
            "writes this file when a grid run finishes, so a file that will not parse is a "
            "partial write or a damaged copy. Delete it and re-run scripts/run_stage3.py for "
            "that run; every other artifact in the directory is kept."
        ) from exc


def _damaged_chunk(path: Path, exc: BaseException) -> ValueError:
    """The error for a cached chunk that is present and cannot be decoded.

    ``np.load`` raises ``BadZipFile`` or ``EOFError`` on a file that is not a readable archive,
    and neither says which row, which file or what to do next - while a cache copied to a
    Drive, or a file left half-written by a killed process, is exactly how that happens. The
    rest of the cache is good, so the answer is one file to delete and one row to re-measure,
    not a traceback in the middle of a five-hour run.
    """
    return ValueError(
        f"{path.name} in {path.parent} cannot be decoded ({type(exc).__name__}): a chunk that is "
        "not a readable archive is a partial write or a damaged copy, not a measurement. Delete "
        "that file and re-run this row; every other chunk in the cache is kept."
    )


def _open_chunk(path: Path):
    """One cached chunk, or :func:`_damaged_chunk`'s message naming the file."""
    try:
        return np.load(path)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise _damaged_chunk(path, exc) from exc


def count_cached_frames(cache_dir: Path) -> int:
    """How many frames the chunks in one directory hold, without decoding them.

    A row's records are one file per frame range, so the count is the sum of the chunk
    lengths. Only ``image_id`` is read, which keeps this cheap enough to run before
    deciding whether a restored cache covers the split at all: the alternative is to
    decode every detection to learn a number the file headers already say.

    Args:
        cache_dir: A row's cache directory, holding ``chunk_*.npz``.

    Returns:
        The number of per-image records the directory holds.

    Raises:
        FileNotFoundError: when the directory holds no chunk, which means the row was
            measured with caching off and has no per-image data.
    """
    paths = sorted(Path(cache_dir).glob("chunk_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no cached chunks in {cache_dir}")
    total = 0
    for path in paths:
        with _open_chunk(path) as chunk:
            total += int(chunk["image_id"].shape[0])
    return total


class PerImageCacheError(ValueError):
    """A row's cached per-image records cannot be read, and the message says which row.

    Every reader of a run's per-image records has the same six ways to be handed nothing: a
    row that records no cache, a cache directory that holds no chunk, a chunk that is not a
    readable archive, and a run whose index does not parse. They are refusals, not bugs - the
    reader's job is to say which row is wrong and stop, never to carry on with the rows that
    did read and write a shorter artifact.
    """


def per_image_row_label(entry: Mapping[str, Any]) -> str:
    """The name a reader uses for one recorded row: detector, preprocessing, seed."""
    return f"{entry.get('detector')}/{entry.get('preprocessing')}/seed{entry.get('seed')}"


def read_row_records(
    entry: Mapping[str, Any], project_root: str | Path
) -> tuple[str, list[ImageRecord]]:
    """One recorded row's cached frames, or :class:`PerImageCacheError` naming the row.

    Both readers of the per-image records (the per-image table and the frame list) need this,
    and both have to refuse in the same words for the same shapes: a reader running either
    script on a damaged run is the person who most needs the sentence rather than a traceback.

    Args:
        entry: One row of ``per_image.json``.
        project_root: What the row's recorded cache path is relative to.

    Returns:
        ``(label, records)``, the records in the order the measurement used.

    Raises:
        PerImageCacheError: when the row records no cache, the cache is not there, or a chunk
            in it cannot be read.
    """
    label = per_image_row_label(entry)
    try:
        cache = recorded_cache(entry, project_root)
    except KeyError:
        raise PerImageCacheError(
            f"the per-image record for {label} names no cache, so its frames cannot be found. "
            "Nothing is written: a table that silently lost frames is worse than no table."
        ) from None
    if not cache.is_dir():
        raise PerImageCacheError(
            f"the per-image records for {label} are not there ({cache}). This table is every "
            "frame of the run or nothing: a table missing frames would let a reader recompute "
            "an interval over a sample nobody chose. Restore that row's cache, or point "
            "--stage3-run at a run whose cache is intact."
        )
    try:
        records = read_cached_records(cache)
    except (OSError, ValueError) as exc:
        raise PerImageCacheError(
            f"the cached records for {label} cannot be read ({cache}): {exc}. Nothing is "
            "written, because a table built from the chunks that did read would be short and "
            "would not say so."
        ) from exc
    return label, records


def read_cached_records(cache_dir: Path) -> list[ImageRecord]:
    """Every cached chunk in one directory, concatenated in image order.

    This is how Stage 4 gets the per-image detections behind a row: the same files the
    measurement wrote, read back rather than re-detected.

    Args:
        cache_dir: A row's cache directory, holding ``chunk_*.npz``.

    Returns:
        One :class:`ImageRecord` per image, in the order the measurement used.

    Raises:
        FileNotFoundError: when the directory holds no chunk, which means the row was
            measured with caching off and has no per-image data to read.
    """
    paths = sorted(Path(cache_dir).glob("chunk_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no cached chunks in {cache_dir}")
    records: list[ImageRecord] = []
    for path in paths:
        try:
            records.extend(_load_records(path))
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            raise _damaged_chunk(path, exc) from exc
    return records


def newest_stage3_run(runs_root: str | Path) -> Path | None:
    """The newest Stage 3 run directory that carries a per-image index.

    The run directories are named ``<timestamp>_stage3``, so the last name in sort order is the
    newest. A directory without ``per_image.json`` was measured with per-image caching off, and
    it is not a run the artifact tables can read, so it does not count as a candidate.

    Args:
        runs_root: The directory the grid writes its run directories into.

    Returns:
        The newest run directory that has an index, or ``None`` when there is none.
    """
    candidates = [
        path
        for path in sorted(Path(runs_root).glob("*_stage3"))
        if (path / "per_image.json").is_file()
    ]
    return candidates[-1] if candidates else None


def recorded_cache(entry: Mapping[str, Any], root: str | Path) -> Path:
    r"""One ``per_image.json`` row's cache directory, resolved against the project reading it.

    The index records each row's cache relative to the project root (see :mod:`src.paths`), so
    a grid measured on one machine is analysed on another. Every reader of the index goes
    through here: opening the recorded string as a plain path works only when the process
    happens to run from the project root, and a script started anywhere else then finds no
    chunks for any row and writes an empty table with a note instead of an error.

    Args:
        entry: One row of the index, holding the ``cache`` it recorded.
        root: Project root the recorded path is relative to.

    Returns:
        The row's cache directory, as an absolute path on this machine.

    Raises:
        FileNotFoundError: when the record is absolute for another platform - ``C:\...`` read
            here, or ``/content/...`` read on Windows - so the chunks are not on this machine
            at all. Joining that under the project would name a directory that cannot exist
            and report the chunks as simply missing.
    """
    cache = resolve_recorded_path(str(entry["cache"]), root)
    if not cache.is_absolute():
        raise FileNotFoundError(
            f"per_image.json records this row's cache as {entry['cache']}, an absolute path "
            "from another machine, so it is not on this one"
        )
    return cache


def require_same_geometry(rows: Sequence[dict[str, Any]]) -> int:
    """Fail unless every row was measured on frames of the same working size.

    A restored row and a baseline row are only comparable if the detector was handed frames
    of the same size. A row at 640 next to a row at native size differs in geometry as well
    as in treatment, and the difference would be attributed to the treatment.

    Args:
        rows: Row dictionaries, from ``row.json`` or the baseline rows.

    Returns:
        The shared working size (``0`` when every row kept native sizes).

    Raises:
        ValueError: naming the rows that disagree.
    """
    sizes = {}
    for row in rows:
        label = str(row.get("preprocessing") or row.get("label") or "?")
        sizes[label] = int(row.get("working_size") or 0)
    distinct = sorted(set(sizes.values()))
    if len(distinct) > 1:
        detail = ", ".join(f"{label}={size}" for label, size in sorted(sizes.items()))
        raise ValueError(
            "these rows were measured at different working sizes, so their frames differ in "
            f"geometry as well as in treatment ({detail}). Re-measure the odd ones out; a "
            "mixed table attributes a resize to the restorer."
        )
    return distinct[0] if distinct else 0


def require_same_frames(records_by_label: dict[str, Sequence[Any]]) -> list[str]:
    """Fail unless every row was scored on exactly the same frames, in the same order.

    A restoration row and a baseline row are only comparable on identical frames. A
    mixed set (a frame dropped from one row, a frame present in another) would make a
    paired test silently pair different images, so this raises rather than warns.

    Returns:
        The shared frame ids, in order.

    Raises:
        ValueError: naming the first row that differs and how.
    """
    if not records_by_label:
        raise ValueError("no rows to compare")
    reference_label = next(iter(records_by_label))
    reference = [str(record.image_id) for record in records_by_label[reference_label]]
    if len(set(reference)) != len(reference):
        raise ValueError(f"row '{reference_label}' scores the same frame more than once")
    for label, records in records_by_label.items():
        ids = [str(record.image_id) for record in records]
        if ids != reference:
            missing = sorted(set(reference) - set(ids))[:3]
            extra = sorted(set(ids) - set(reference))[:3]
            raise ValueError(
                f"row '{label}' was not scored on the same frames as '{reference_label}': "
                f"{len(ids)} against {len(reference)} frames, missing {missing}, extra {extra}"
                + ("" if set(ids) != set(reference) else ", same frames in a different order")
            )
    return reference
