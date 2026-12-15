"""The two external restoration arms: Zero-DCE and Retinexformer.

Why these two
-------------
The in-house comparison (AE, VAE, GAN on one backbone) answers "which objective
helps", but not "does any published low-light restorer help a detector". These
two are the reference arms that answer the second question, and they are the only
two in this project that are not trained here: both are used at their published
weights.

The interface
-------------
An external restorer is a :class:`torch.nn.Module` whose ``forward`` takes a
``[B, 3, H, W]`` RGB ``float32`` batch in ``[0, 1]`` and returns an object with a
``.restored`` attribute holding the same shape in the same range. That is the
whole contract :class:`src.stage3.RestorerTransform`, the Stage 3 chunk cache, the
tiling and the scoring depend on, so an external arm becomes a row like any other
without any of them changing. :class:`src.models.unet.RestorerOutput` is what both
adapters return, so a caller cannot tell an external arm from an in-house one.

One property is *not* shared with the in-house families: :attr:`GLOBAL_CONTEXT`.
Retinexformer's attention is over the whole frame, so its output at a pixel
depends on every pixel of the frame. Tiling it therefore does not approximate the
single pass, it computes a different function, and
:class:`src.stage3.RestorerTransform` refuses to tile a restorer that declares it
instead of quietly producing those frames. Zero-DCE is seven 3x3 convolutions
with no stride, so it tiles like the in-house backbones do.

Weights
-------
The weights are downloaded at run time, once, into a cache directory, and
verified by byte size and sha256 before the first forward pass. They are never
vendored and never committed: ``.gitignore`` refuses ``*.pth``/``*.pt``, and the
Zero-DCE licence forbids redistributing them anyway. Every URL below is pinned to
the commit or revision the hash was read from, so a moved branch cannot change
what this project measured.

The two files, as read on 2026-12-13 (``fetch_weights`` re-checks both facts
every time it is asked for a file):

===================  ===========  ===========================================
file                 bytes        sha256
===================  ===========  ===========================================
``Epoch99.pth``      320,017      ``a4395acb...f74c3612``
``LOL_v1.pth``       6,475,021    ``9b4810dc...a2ff32cd1``
===================  ===========  ===========================================

Licences, and what the paper has to say about them
--------------------------------------------------
**Zero-DCE** (Li, Guo, Porikli, "Zero-Reference Deep Curve Estimation for
Low-Light Image Enhancement", CVPR 2020). The repository states: "The
implementation of Zero-DCE is for non-commercial use only. The code is made
available for academic research purpose only. Under Attribution-NonCommercial 4.0
International License." There is no separate LICENSE file and no MIT grant: the
NonCommercial term covers the code *and* the published weights. This thesis and
its paper are academic, non-commercial work, so the arm is usable here, but the
paper must say so in the implementation section and the weights must not be
redistributed with the code. The vendored network file is kept for exactly that
reason: the architecture is a page of code, the weights are the licensed
artifact.

**Retinexformer** (Cai et al., ICCV 2023). The repository is MIT
(``LICENSE.txt``, Copyright (c) 2023 Yuanhao Cai). The Hugging Face repository
that publishes the checkpoints declares no licence of its own, so the MIT grant on
the code is the basis for using these weights, not a licence attached to the
weights. Say that plainly in the paper rather than calling the checkpoint "MIT".

What has to be true before an external row may be measured
----------------------------------------------------------
Four validations, and no row is emitted until all four pass
(``tests/test_external.py``, and ``scripts/validate_external.py`` for the same
checks against the real published weights):

1. frame-level equality with the method's own reference implementation on a fixed
   frame (``tests/fixtures/external_frame.png``), within the tolerance each
   adapter's docstring states;
2. a range and shape assertion that raises rather than clipping silently;
3. determinism: two passes on the CPU agree bit for bit;
4. correct handling of a frame that is not a multiple of eight, and of a frame
   larger than the tiling core.

If a method's reference cannot be run, the adapter does not ship. A row from an
unvalidated adapter is the failure mode this whole project keeps meeting: a
plausible number produced by something that never ran the right computation.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from src.logging_utils import replace_file
from src.models.unet import RestorerOutput
from src.vendor.zero_dce_model import enhance_net_nopool

__all__ = [
    "DETECTOR_WEIGHTS",
    "EXTERNAL_FAMILIES",
    "EXTERNAL_WEIGHTS",
    "RETINEXFORMER_ARCH",
    "RETINEXFORMER_WEIGHTS",
    "ZERO_DCE_WEIGHTS",
    "ExternalRestorer",
    "ExternalWeights",
    "ExternalWeightsError",
    "RetinexformerAdapter",
    "ZeroDCEAdapter",
    "build_external",
    "check_frame",
    "describe",
    "detector_weights_digest",
    "reference_retinexformer",
    "reference_zero_dce",
    "fetch_weights",
    "verified_detector_weights",
    "weights_cache_dir",
]

#: The families this module adds to the three in-house ones.
EXTERNAL_FAMILIES: tuple[str, ...] = ("zero_dce", "retinexformer")

#: How far outside ``[0, 1]`` a frame may sit before the input check raises. It is
#: there for float32 rounding in a caller's own conversion, not for a 0-255 frame:
#: an unscaled frame is off by a factor of 255 and cannot slip through.
RANGE_TOLERANCE = 1e-4


@dataclass(frozen=True)
class ExternalWeights:
    """One published checkpoint, with the facts needed to trust it.

    Attributes:
        family: The family name used in a Stage 3 row.
        filename: The name the file is cached under.
        url: The download URL, pinned to a commit or a revision.
        byte_size: The size the file must have.
        sha256: The digest the file must have.
        parameters: Parameter count of the published network, so a wrong
            architecture is caught by arithmetic instead of by a bad number.
        licence: The licence the weights are used under, as the paper states it.
        source: Where the file was published, for the paper's reference list.
    """

    family: str
    filename: str
    url: str
    byte_size: int
    sha256: str
    parameters: int
    licence: str
    source: str


#: ``Epoch99.pth`` from Li-Chongyi/Zero-DCE, the snapshot their README points at.
#: Pinned to the last commit that touched ``model.py`` (43f9da9, 2021-04-29) and
#: read back from that commit on 2026-12-13.
ZERO_DCE_WEIGHTS = ExternalWeights(
    family="zero_dce",
    filename="Epoch99.pth",
    url=(
        "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/"
        "43f9da935d55758d93b54a47ce5872c96b342668/Zero-DCE_code/snapshots/Epoch99.pth"
    ),
    byte_size=320_017,
    sha256="a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612",
    parameters=79_416,
    licence="CC BY-NC 4.0, non-commercial, academic research only (code and weights)",
    source=(
        'Li, Guo and Porikli, "Zero-Reference Deep Curve Estimation for Low-Light '
        'Image Enhancement", CVPR 2020; github.com/Li-Chongyi/Zero-DCE'
    ),
)

#: ``LOL_v1.pth`` from HuggingFace ``CaiYuanhao/Retinexformer``, the checkpoint
#: trained on the LOL v1 pairs this project trains its own families on. Pinned to
#: the revision their own demo pins (51d9f18); the file at that revision and at
#: ``main`` are byte-identical (same sha256, read on 2026-12-13).
RETINEXFORMER_WEIGHTS = ExternalWeights(
    family="retinexformer",
    filename="LOL_v1.pth",
    url=(
        "https://huggingface.co/CaiYuanhao/Retinexformer/resolve/"
        "51d9f18d5bd8fefc85d9dabf95caf2fa2a5f2018/LOL_v1.pth"
    ),
    byte_size=6_475_021,
    sha256="9b4810dc51322fab70be8658ee0ad1df64a54aa814497b7849767baa2ff32cd1",
    parameters=1_605_701,
    licence="MIT for the code (LICENSE.txt); the checkpoint repository declares no licence of its own",
    source=(
        'Cai, Bian, Lin, Wang, Timofte and Zhang, "Retinexformer: One-stage '
        'Retinex-based Transformer for Low-light Image Enhancement", ICCV 2023; '
        "github.com/caiyuanhao1998/Retinexformer; huggingface.co/CaiYuanhao/Retinexformer"
    ),
)

#: The weights spec of every external family, by family name.
EXTERNAL_WEIGHTS: dict[str, ExternalWeights] = {
    ZERO_DCE_WEIGHTS.family: ZERO_DCE_WEIGHTS,
    RETINEXFORMER_WEIGHTS.family: RETINEXFORMER_WEIGHTS,
}

#: The two COCO-pretrained detectors the pipeline measures, by file name. They are not
#: restoration arms, but they are published weights this project downloads and loads, so they
#: get the same treatment: a pinned URL, a byte size and a sha256. Both files were read on
#: 2026-12-15 from the release Ultralytics' own loader uses by default (v8.4.0).
#:
#: This matters because a bare name is not a source. Ultralytics returns a file of that name
#: from the working directory before it downloads anything, and its loader reads a checkpoint
#: with ``weights_only=False`` unless ``ULTRALYTICS_SAFE_LOAD`` is set (read in 8.4.233:
#: ``torch_safe_load`` takes ``SAFE_LOAD``, which defaults off). A planted ``yolo11s.pt`` would
#: therefore be executed rather than downloaded.
DETECTOR_WEIGHTS: dict[str, ExternalWeights] = {
    "yolo11s.pt": ExternalWeights(
        family="yolo11s",
        filename="yolo11s.pt",
        url="https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt",
        byte_size=19_313_732,
        sha256="85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
        parameters=9_458_752,
        licence="AGPL-3.0 (Ultralytics YOLO)",
        source=(
            'Jocher et al., "Ultralytics YOLO11", github.com/ultralytics/ultralytics; '
            "the COCO checkpoint from the v8.4.0 asset release"
        ),
    ),
    "yolo26s.pt": ExternalWeights(
        family="yolo26s",
        filename="yolo26s.pt",
        url="https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt",
        byte_size=20_422_725,
        sha256="646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
        parameters=10_009_784,
        licence="AGPL-3.0 (Ultralytics YOLO)",
        source=(
            'Jocher et al., "Ultralytics YOLO26", github.com/ultralytics/ultralytics; '
            "the COCO checkpoint from the v8.4.0 asset release"
        ),
    ),
}


def verified_detector_weights(
    weights: str | Path, cache_dir: Path | str | None = None
) -> Path | None:
    """The verified local file for a detector named in the config, or ``None``.

    A copy already on disk is used only when its byte size and sha256 are the published
    ones. A file that does not match is not loaded and does not stop the run: the verified
    copy is fetched into the cache instead, because the only file this project may measure
    with is the one whose digest it recorded.

    Args:
        weights: The value from the configuration, e.g. ``yolo11s.pt`` or a path.
        cache_dir: Where a fetched file is kept. Defaults to :func:`weights_cache_dir`.

    Returns:
        The path to load, or ``None`` when the name is not one this project pinned (a custom
        checkpoint the user trained, say), in which case the caller passes it through.

    Raises:
        ExternalWeightsError: when the pinned file cannot be fetched or does not verify.
    """
    spec = DETECTOR_WEIGHTS.get(Path(weights).name)
    if spec is None:
        return None
    directory = Path(cache_dir) if cache_dir is not None else weights_cache_dir()
    for candidate in (Path(weights), Path.cwd() / spec.filename, directory / spec.filename):
        try:
            if (
                candidate.is_file()
                and candidate.stat().st_size == spec.byte_size
                and _digest(candidate) == spec.sha256
            ):
                return candidate.resolve()
        except OSError:
            continue
    return fetch_weights(spec, directory)

def state_dict_sha256(state: Mapping[str, Any]) -> str:
    """A sha256 over every tensor of a state dict, in name order, with names and shapes."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def detector_weights_digest(weights: str | Path, model: Any) -> tuple[str, str]:
    """The digest of the detector's weights, and which kind of digest it is.

    A row records the name of the detector it measured with and, until now, nothing about the
    bytes behind that name: a re-released asset under the same file name would change the
    measuring instrument silently. A published checkpoint is identified the way it is already
    verified - by the sha256 of its file, checked against the pinned size and digest before it
    is loaded - and a checkpoint this project did not pin is identified by hashing the tensors
    that were actually loaded, which is what ``state_dict_sha256`` is for.

    It lives here, beside :data:`DETECTOR_WEIGHTS`, because both stages that measure with a
    detector (Stage 1's baseline rows and Stage 3's restored and reproduction rows) have to
    record the instrument the same way, and neither may import the other.

    Args:
        weights: The detector name or path from the configuration.
        model: The loaded detector.

    Returns:
        ``(digest, source)``, where ``source`` says which of the two the digest is.
    """
    spec = DETECTOR_WEIGHTS.get(Path(weights).name)
    if spec is not None:
        return str(spec.sha256), "published file: byte size and sha256 checked before loading"
    return state_dict_sha256(model.state_dict()), "loaded tensors"


#: Retinexformer's architecture for the LOL v1 checkpoint, from the ``network_g``
#: block of the repository's own ``Options/RetinexFormer_LOL_v1.yml``. The
#: parameter count this builds is asserted against
#: :data:`RETINEXFORMER_WEIGHTS.parameters` in the tests, so a typo here fails
#: before a checkpoint can be loaded into the wrong network.
RETINEXFORMER_ARCH: dict[str, Any] = {"n_feat": 40, "stage": 1, "num_blocks": (1, 2, 2)}


class ExternalWeightsError(RuntimeError):
    """A weight file is missing, truncated, or not the file this project measured."""


def weights_cache_dir() -> Path:
    """Where the published weights are cached.

    ``$LOWLIGHT_WEIGHTS_DIR`` overrides it, which is what a Colab session wants:
    the cache lives in the runtime's disk and dies with the session, so pointing it
    at the mounted Drive is a choice the caller makes, not a default.
    """
    override = os.environ.get("LOWLIGHT_WEIGHTS_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "lowlight-restoration-detection" / "weights"


def _digest(path: Path) -> str:
    """sha256 of a file, read in chunks so a 6 MB checkpoint costs no memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_weights(
    spec: ExternalWeights,
    cache_dir: Path | str | None = None,
    *,
    opener: Callable[..., Any] | None = None,
    timeout: float = 120.0,
) -> Path:
    """Return the verified local path of one published checkpoint.

    A file already in the cache is used only when its size and sha256 match; a
    truncated or foreign file is removed and fetched again, because a half-written
    checkpoint from a session that died mid-download is exactly the kind of file
    that loads and produces a plausible wrong number. The download lands in a
    ``.part`` file and is renamed only after it verifies, so an interrupted
    download can never be mistaken for a complete one.

    Args:
        spec: Which checkpoint.
        cache_dir: Where to keep it. Defaults to :func:`weights_cache_dir`.
        opener: ``urllib.request.urlopen``-compatible callable, for tests.
        timeout: Seconds before the download is abandoned.

    Returns:
        The path of the verified file.

    Raises:
        ExternalWeightsError: when the downloaded file is the wrong size or the
            wrong digest. The cache is left without a file in that case.
    """
    directory = Path(cache_dir) if cache_dir is not None else weights_cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / spec.filename

    if target.is_file():
        if target.stat().st_size == spec.byte_size and _digest(target) == spec.sha256:
            return target
        target.unlink()

    open_url = opener or urllib.request.urlopen
    partial = target.with_name(target.name + ".part")
    try:
        with open_url(spec.url, timeout=timeout) as response, partial.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1 << 20)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise

    size = partial.stat().st_size
    if size != spec.byte_size:
        partial.unlink(missing_ok=True)
        raise ExternalWeightsError(
            f"{spec.filename} is {size:,} B, expected {spec.byte_size:,} B. The "
            "download is short or the file at that URL is not the one this project "
            "measured; nothing was cached."
        )
    digest = _digest(partial)
    if digest != spec.sha256:
        partial.unlink(missing_ok=True)
        raise ExternalWeightsError(
            f"{spec.filename} has sha256 {digest}, expected {spec.sha256}. The file "
            "at that URL is not the one this project measured; nothing was cached."
        )
    replace_file(partial, target)
    return target


def check_frame(frame: Any, family: str) -> torch.Tensor:
    """Refuse anything that is not a ``[B, 3, H, W]`` RGB frame in ``[0, 1]``.

    The point of raising rather than converting is the failure this project keeps
    finding: a frame in 0-255 handed to a network that expects 0-1 still produces
    an image, and every number downstream is then wrong without one of them
    looking wrong. Nothing here clips, casts or rescales; it either passes or the
    call fails.

    Args:
        frame: The candidate batch.
        family: The adapter's name, so the message says which arm refused it.

    Returns:
        The frame, unchanged.

    Raises:
        TypeError: when the input is not a tensor.
        ValueError: when the shape, the dtype or the value range is wrong.
    """
    if not torch.is_tensor(frame):
        raise TypeError(f"{family}: expected a torch tensor, got {type(frame).__name__}")
    if frame.ndim != 4:
        raise ValueError(
            f"{family}: expected a [B, 3, H, W] batch, got shape {tuple(frame.shape)}"
        )
    if frame.shape[1] != 3:
        raise ValueError(
            f"{family}: expected 3 RGB channels, got {frame.shape[1]} in shape "
            f"{tuple(frame.shape)}"
        )
    if not frame.is_floating_point():
        raise ValueError(
            f"{family}: expected a float frame in [0, 1], got {frame.dtype}. A uint8 "
            "frame in 0-255 is the usual cause; divide by 255 before the network sees it."
        )
    if frame.numel():
        low, high = float(frame.min()), float(frame.max())
        if low < -RANGE_TOLERANCE or high > 1.0 + RANGE_TOLERANCE:
            raise ValueError(
                f"{family}: frame values must be in [0, 1], got [{low:.3f}, {high:.3f}]. "
                "Scaling a 0-255 frame down here would restore a different image "
                "without saying so."
            )
    return frame


def reference_zero_dce(frame: torch.Tensor, weights: Path | str) -> torch.Tensor:
    """Zero-DCE exactly as its own repository runs it, written out.

    The reference the adapter is checked against, deliberately kept as a separate
    code path: the vendored network's forward, the second of its three outputs,
    clipped. If the adapter's choices (which output, which range, which channel
    order) were wrong, this is what disagrees with it.

    Args:
        frame: ``[B, 3, H, W]`` RGB ``float32`` in ``[0, 1]``.
        weights: The published checkpoint, or any checkpoint with its layout.

    Returns:
        The restored frame, clipped to ``[0, 1]``.
    """
    net = enhance_net_nopool()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.eval()
    with torch.no_grad():
        _, enhanced, _ = net(frame)
    return enhanced.clamp(0.0, 1.0)


def reference_retinexformer(
    frame: torch.Tensor,
    weights: Path | str,
    *,
    arch: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Retinexformer exactly as ``Enhancement/test_from_dataset.py`` runs it.

    ``factor = 4``, reflection pad on the bottom and right, forward, crop back to
    the frame, clip. The pad expression is the repository's own, kept in its own
    shape, because "the same thing with tidier arithmetic" is how an edge shifts.

    Args:
        frame: ``[B, 3, H, W]`` RGB ``float32`` in ``[0, 1]``.
        weights: The published checkpoint, or any checkpoint in its ``params`` wrapper.
        arch: Architecture override, for tests that use a small network.

    Returns:
        The restored frame, clipped to ``[0, 1]``.
    """
    RetinexFormer = _retinexformer_arch()
    settings = dict(arch or RETINEXFORMER_ARCH)
    net = RetinexFormer(
        in_channels=3,
        out_channels=3,
        n_feat=int(settings["n_feat"]),
        stage=int(settings["stage"]),
        num_blocks=list(settings["num_blocks"]),
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("params"), dict):
        state = state["params"]
    net.load_state_dict(state, strict=True)
    net.eval()

    factor = 4
    height, width = int(frame.shape[-2]), int(frame.shape[-1])
    padded_height = ((height + factor) // factor) * factor
    padded_width = ((width + factor) // factor) * factor
    pad_height = padded_height - height if height % factor != 0 else 0
    pad_width = padded_width - width if width % factor != 0 else 0
    if pad_height or pad_width:
        padded = F.pad(frame, (0, pad_width, 0, pad_height), "reflect")
    else:
        padded = frame
    with torch.no_grad():
        restored = net(padded)
    return restored[..., :height, :width].clamp(0.0, 1.0)


def _finished(frame: torch.Tensor, restored: torch.Tensor, family: str) -> torch.Tensor:
    """Check a restorer's output and return it clipped to the frame's range.

    Both published pipelines clip before writing an image (Zero-DCE's test script
    clamps, Retinexformer's converts with ``img_as_ubyte``, which clips), so
    clipping here reproduces the published result instead of inventing a range. A
    non-finite value is a different matter and raises: a NaN restored frame would
    otherwise reach the detector as a black frame and score a plausible number.
    """
    if tuple(restored.shape) != tuple(frame.shape):
        raise RuntimeError(
            f"{family}: restored shape {tuple(restored.shape)} does not match the "
            f"frame {tuple(frame.shape)}"
        )
    if not bool(torch.isfinite(restored).all()):
        raise RuntimeError(f"{family}: the restored frame holds a non-finite value")
    return restored.clamp(0.0, 1.0)


def _retinexformer_arch() -> type[nn.Module]:
    """Import the vendored architecture, with a message that names the real cause.

    ``einops`` is the only thing the arch file needs beyond torch. It is pinned in
    both requirements files; importing it lazily keeps the Zero-DCE arm working in
    an environment where it is missing, instead of taking the whole module down.
    """
    try:
        from src.vendor.retinexformer_arch import RetinexFormer
    except ModuleNotFoundError as error:  # pragma: no cover - the pin makes this rare
        raise ModuleNotFoundError(
            "the Retinexformer adapter needs `einops`, which both requirements files "
            f"pin; the import failed with: {error}"
        ) from error
    return RetinexFormer


class ExternalRestorer(nn.Module):
    """A published restorer behind the interface the in-house families expose.

    Attributes:
        FAMILY: The family name a Stage 3 row carries.
        WEIGHTS: The checkpoint spec this adapter expects.
        GLOBAL_CONTEXT: Whether one output pixel depends on the whole frame. A
            restorer that sets it cannot be tiled (see the module docstring).
        net: The vendored network, whose parameter names are the checkpoint's own.
        weights_path: The file the weights were loaded from.
    """

    FAMILY: str = ""
    WEIGHTS: ExternalWeights | None = None
    GLOBAL_CONTEXT: bool = False

    def __init__(self, weights_path: Path | str, **options: Any) -> None:
        super().__init__()
        self.weights_path = Path(weights_path)
        self.net = self._build(**options)
        self._load_weights(self.weights_path)
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def _build(self, **options: Any) -> nn.Module:
        raise NotImplementedError

    def _load_weights(self, path: Path) -> None:
        """Load a checkpoint into the vendored network, strictly.

        A published checkpoint is either a bare state dict (Zero-DCE) or wrapped
        under ``params`` (Retinexformer, as its own test script expects). Strict
        loading is the point: a missing or extra tensor means this is not the
        network the checkpoint was trained for, and a lenient load would leave
        part of the network at its random initialisation.
        """
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and isinstance(state.get("params"), dict):
            state = state["params"]
        self.net.load_state_dict(state, strict=True)

    @property
    def parameter_count(self) -> int:
        """Parameters in the network, counted after the freeze, by shape not grad."""
        return sum(int(parameter.numel()) for parameter in self.parameters())

    def forward(self, frame: torch.Tensor) -> RestorerOutput:  # pragma: no cover - abstract
        raise NotImplementedError


class ZeroDCEAdapter(ExternalRestorer):
    """Zero-DCE at its published weights.

    The network is the repository's ``enhance_net_nopool``, vendored unchanged
    (``src/vendor/zero_dce_model.py``): seven 3x3 convolutions, a 24-channel head
    that predicts eight curve maps, and eight applications of
    ``x + r * (x^2 - x)`` in 0-1 RGB. No stride and no pooling, so any frame size
    goes through without padding, and the output stays in the input's range by
    construction.

    The forward returns three tensors; the second is the result after all eight
    curve steps, and it is the one the paper reports. The first is the same frame
    after four steps, which is a valid-looking image and a plausible wrong answer,
    so the tests assert the adapter is not returning it.

    Validation tolerance: a restored frame must match the reference recipe
    (``enhance_net_nopool`` forward, second output, clamped) to within 1e-6 in
    float32, which is float32 rounding on values in [0, 1] and nothing more.
    """

    FAMILY = "zero_dce"
    WEIGHTS = ZERO_DCE_WEIGHTS
    GLOBAL_CONTEXT = False

    def _build(self, **options: Any) -> nn.Module:
        if options:
            raise TypeError(f"zero_dce takes no architecture options, got {sorted(options)}")
        return enhance_net_nopool()

    def forward(self, frame: torch.Tensor) -> RestorerOutput:
        frame = check_frame(frame, self.FAMILY)
        outputs = self.net(frame)
        if not isinstance(outputs, tuple) or len(outputs) != 3:
            raise RuntimeError(
                f"{self.FAMILY}: expected the three tensors the vendored network "
                f"returns, got {type(outputs).__name__}"
            )
        return RestorerOutput(restored=_finished(frame, outputs[1], self.FAMILY))


class RetinexformerAdapter(ExternalRestorer):
    """Retinexformer at its published LOL v1 weights.

    The network is the repository's ``RetinexFormer``, vendored unchanged
    (``src/vendor/retinexformer_arch.py``), built with the architecture its own
    ``Options/RetinexFormer_LOL_v1.yml`` gives: ``n_feat 40``, one stage,
    ``num_blocks [1, 2, 2]``. The denoiser downsamples twice, so a side must be a
    multiple of four; the frame is reflection-padded on the bottom and right and
    cropped back, which is the recipe the repository's own test script uses
    (``Enhancement/test_from_dataset.py``, ``factor = 4``).

    The output is not in [0, 1] by construction: their pipeline converts with
    ``img_as_ubyte``, which clips, so this adapter clips to match.

    Tiling: the attention is over the whole frame, so a tile is a different
    problem from the frame. :attr:`GLOBAL_CONTEXT` is True and
    :class:`src.stage3.RestorerTransform` raises rather than tiling this arm.

    Validation tolerance: a restored frame must match the reference recipe (pad,
    forward, crop, clip) to within 1e-5 in float32. It is looser than Zero-DCE's
    1e-6 because the attention normalisation sums over the padded frame, so a
    different but mathematically equal order of summation moves the last digits.
    """

    FAMILY = "retinexformer"
    WEIGHTS = RETINEXFORMER_WEIGHTS
    GLOBAL_CONTEXT = True
    #: The side multiple the denoiser's two downsampling stages need.
    PAD_MULTIPLE = 4

    def __init__(self, weights_path: Path | str, **arch: Any) -> None:
        super().__init__(weights_path, **arch)
        self.arch = {
            "n_feat": int(arch.get("n_feat", RETINEXFORMER_ARCH["n_feat"])),
            "stage": int(arch.get("stage", RETINEXFORMER_ARCH["stage"])),
            "num_blocks": tuple(arch.get("num_blocks", RETINEXFORMER_ARCH["num_blocks"])),
        }

    def _build(self, **arch: Any) -> nn.Module:
        RetinexFormer = _retinexformer_arch()
        return RetinexFormer(
            in_channels=3,
            out_channels=3,
            n_feat=int(arch.get("n_feat", RETINEXFORMER_ARCH["n_feat"])),
            stage=int(arch.get("stage", RETINEXFORMER_ARCH["stage"])),
            num_blocks=list(arch.get("num_blocks", RETINEXFORMER_ARCH["num_blocks"])),
        )

    def forward(self, frame: torch.Tensor) -> RestorerOutput:
        frame = check_frame(frame, self.FAMILY)
        height, width = int(frame.shape[-2]), int(frame.shape[-1])
        # The repository's own expression, kept as it is written there.
        multiple = self.PAD_MULTIPLE
        padded_height = ((height + multiple) // multiple) * multiple
        padded_width = ((width + multiple) // multiple) * multiple
        pad_height = padded_height - height if height % multiple else 0
        pad_width = padded_width - width if width % multiple else 0
        if pad_height or pad_width:
            if pad_height >= height or pad_width >= width:
                raise ValueError(
                    f"{self.FAMILY}: a {height}x{width} frame cannot be reflection-padded "
                    f"by {pad_height}x{pad_width}; it needs at least {multiple} px a side"
                )
            padded = F.pad(frame, (0, pad_width, 0, pad_height), "reflect")
        else:
            padded = frame
        restored = self.net(padded)[..., :height, :width]
        return RestorerOutput(restored=_finished(frame, restored, self.FAMILY))


#: The adapter class of every external family, by family name.
ADAPTERS: dict[str, type[ExternalRestorer]] = {
    ZeroDCEAdapter.FAMILY: ZeroDCEAdapter,
    RetinexformerAdapter.FAMILY: RetinexformerAdapter,
}


def build_external(
    family: str,
    *,
    cache_dir: Path | str | None = None,
    weights_path: Path | str | None = None,
    device: str | torch.device | None = None,
    **options: Any,
) -> ExternalRestorer:
    """Build one external arm, fetching and verifying its weights if needed.

    Args:
        family: ``zero_dce`` or ``retinexformer``.
        cache_dir: Where to keep the weights. Defaults to :func:`weights_cache_dir`.
        weights_path: Use this file instead of fetching. The hash is *not* checked
            here, so a caller passing a path owns the provenance of that path; the
            tests use it to run the adapters on seeded weights.
        device: Move the network there.
        **options: Architecture overrides, for tests only.

    Returns:
        The adapter, in evaluation mode with every parameter frozen.

    Raises:
        KeyError: for a family this module does not provide.
        ExternalWeightsError: when the download is missing, short or wrong.
    """
    if family not in ADAPTERS:
        raise KeyError(
            f"unknown external family {family!r}; expected one of {sorted(ADAPTERS)}"
        )
    spec = EXTERNAL_WEIGHTS[family]
    path = Path(weights_path) if weights_path is not None else fetch_weights(spec, cache_dir)
    model = ADAPTERS[family](path, **options)
    if device is not None:
        model.to(torch.device(device))
    return model


def describe(spec: ExternalWeights) -> Mapping[str, Any]:
    """The facts a row or a paper table needs about one external arm."""
    return {
        "family": spec.family,
        "weights": spec.filename,
        "weights_sha256": spec.sha256,
        "weights_bytes": spec.byte_size,
        "parameters": spec.parameters,
        "licence": spec.licence,
        "source": spec.source,
    }
