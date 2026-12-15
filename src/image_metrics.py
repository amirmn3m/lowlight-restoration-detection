"""The three numbers a restoration is judged on: PSNR, SSIM and LPIPS.

They answer three different questions and none of them replaces another:

* **PSNR** (dB) is pixel fidelity. Cheap, well defined, and known to reward blur:
  an over-smoothed frame can score higher than a sharp one.
* **SSIM** compares local structure (mean, variance, covariance) rather than raw
  pixel error, so it notices lost edges that PSNR does not.
* **LPIPS** is a learned perceptual distance: the same two frames pushed through
  a pretrained classifier, compared in its feature space. It is the one that
  tracks what a person sees, and it is reported as a distance, so lower is
  better while the other two are higher-is-better.

PSNR and SSIM are implemented here so that the number is the same in training, in
evaluation and in a thesis table, and so that the definition (window, range,
reduction) is written down in the repository instead of inherited from whichever
library happened to be installed.

Which definition is reported, stated once so a table can cite it: **SSIM is Wang,
Bovik, Sheikh and Simoncelli (2004), an 11x11 Gaussian window with sigma 1.5, zero
padding at the border, the mean over the full map, and data_range 1.0.** That is not
the number ``skimage.metrics.structural_similarity`` returns by default, which uses a
7x7 uniform window and averages only the interior: on ``tests/fixtures/external_frame.png``
the two differ by 0.023 (0.7620 here against 0.7388 there), which is larger than the
between-family differences this project reports, so a table must not mix them.
``tests/test_image_metrics.py`` gates both facts: this implementation against
scikit-image's Gaussian 11x11/sigma 1.5 path (they agree to 1e-7 on the same fixture)
and against scikit-image's default (they must not agree). LPIPS is not reimplemented: the learned linear
weights of the published metric are what make it LPIPS, so the ``lpips`` package
is used and a run that cannot import it says so instead of quietly reporting a
different number under the same name.

All three take tensors in ``[0, 1]`` of shape ``(N, C, H, W)``, which is what the
restorers output, and return one value per image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "LPIPSMetric",
    "LPIPSUnavailable",
    "ScoreAccumulator",
    "gaussian_window",
    "lpips_version",
    "psnr",
    "ssim",
    "ssim_map",
]


class LPIPSUnavailable(RuntimeError):
    """Raised when LPIPS is requested and the ``lpips`` package is not installed."""


def lpips_version() -> str | None:
    """The installed ``lpips`` package version, or ``None`` when it is not importable.

    The number this project reports as LPIPS is the package's network with the package's
    bundled linear weights, so the version is part of the metric's definition, not a
    detail of the environment. ``requirements.txt`` pins ``0.1.4``; a run that records the
    backbone but not the version cannot say which definition it reported if an
    environment drifts, which is exactly the case a thesis table has to survive.
    """
    try:
        from importlib.metadata import version  # noqa: PLC0415 - only needed here

        return version("lpips")
    except Exception:  # noqa: BLE001 - any failure means "not installed, no version"
        return None


def gaussian_window(size: int, sigma: float, channels: int, device: torch.device | None = None) -> torch.Tensor:
    """A normalised 2-D Gaussian kernel with one channel per input channel.

    Returns:
        ``(channels, 1, size, size)``, ready for a grouped convolution.
    """
    if size % 2 == 0:
        raise ValueError(f"window size must be odd, got {size}")
    coordinates = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2.0
    one_dimensional = torch.exp(-(coordinates**2) / (2.0 * sigma**2))
    one_dimensional = one_dimensional / one_dimensional.sum()
    kernel = one_dimensional[:, None] @ one_dimensional[None, :]
    return kernel.expand(channels, 1, size, size).contiguous()


def _window_size(height: int, width: int, requested: int) -> int:
    """Largest odd window that still fits the image, at most ``requested``."""
    limit = min(height, width)
    size = min(requested, limit if limit % 2 == 1 else limit - 1)
    return max(size, 1)


def ssim_map(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Per-pixel SSIM of two batches, as ``(N, C, H, W)`` (one map per channel).

    The standard formulation: local means, variances and covariance under a
    Gaussian window, combined with the two stabilising constants derived from
    ``data_range`` (``C1 = (0.01 * range) ** 2``, ``C2 = (0.03 * range) ** 2``).
    """
    if prediction.shape != target.shape:
        raise ValueError(f"shape mismatch: {tuple(prediction.shape)} against {tuple(target.shape)}")
    if prediction.ndim != 4:
        raise ValueError(f"expected (N, C, H, W), got {tuple(prediction.shape)}")
    # The map is computed in fp32 whatever the caller's autocast context is, and this is
    # not a style choice. SSIM's local variance is E[x^2] - E[x]^2, a difference of two
    # nearly equal numbers: in fp16 it cancels on a smooth dark crop, the variance goes
    # negative or rounds toward zero, and the 1/(variance + C2) factor either returns a
    # NaN gradient or multiplies the gradient by orders of magnitude. That was measured
    # on real LOL dark crops: at patch 64 and 256 the fp16 backward returned NaN in 849
    # to 14,741 entries where fp32 was finite, and the T4 run with mixed precision on
    # showed gradient norms of 21 to 252 where the same recipe in fp32 showed 0.65 to
    # 1.21. Casting the inputs is not enough on its own: autocast decides the precision
    # per operation, so conv2d would still run in half precision. The whole computation
    # therefore runs with autocast disabled, in fp32, and the rest of the network keeps
    # whatever precision the caller's context gives it.
    device_type = prediction.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        prediction = prediction.float()
        target = target.float()
        channels = prediction.shape[1]
        size = _window_size(prediction.shape[-2], prediction.shape[-1], window_size)
        window = gaussian_window(size, sigma, channels, device=prediction.device)
        padding = size // 2

        def local_mean(x: torch.Tensor) -> torch.Tensor:
            return F.conv2d(x, window, padding=padding, groups=channels)

        mean_prediction = local_mean(prediction)
        mean_target = local_mean(target)
        variance_prediction = local_mean(prediction * prediction) - mean_prediction**2
        variance_target = local_mean(target * target) - mean_target**2
        covariance = local_mean(prediction * target) - mean_prediction * mean_target

        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        numerator = (2 * mean_prediction * mean_target + c1) * (2 * covariance + c2)
        denominator = (mean_prediction**2 + mean_target**2 + c1) * (
            variance_prediction + variance_target + c2
        )
        return numerator / denominator


def ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Mean SSIM per image, as a ``(N,)`` tensor in ``[-1, 1]`` (1 is identical)."""
    return ssim_map(
        prediction, target, window_size=window_size, sigma=sigma, data_range=data_range
    ).mean(dim=(1, 2, 3))


def psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    data_range: float = 1.0,
    epsilon: float = 1e-10,
) -> torch.Tensor:
    """PSNR per image in dB, as a ``(N,)`` tensor.

    Two identical frames have zero error and therefore infinite PSNR; the value
    is capped at ``-10 * log10(epsilon)`` (100 dB at the default) instead of
    returning infinity, so a mean over a batch stays a number.
    """
    if prediction.shape != target.shape:
        raise ValueError(f"shape mismatch: {tuple(prediction.shape)} against {tuple(target.shape)}")
    mse = (prediction - target).pow(2).flatten(1).mean(dim=1)
    return 10.0 * torch.log10((data_range**2) / torch.clamp(mse, min=epsilon))


class LPIPSMetric:
    """The published LPIPS distance, wrapped so it is built once per run.

    Args:
        net: Backbone, ``alex`` (the default in the LPIPS paper and the cheapest)
            or ``vgg``.
        device: Where to run it.

    Raises:
        LPIPSUnavailable: when the ``lpips`` package is not installed. The trainer
            catches it, records ``null`` for LPIPS and says so in the run summary,
            rather than reporting a different distance under the same name.
    """

    def __init__(self, net: str = "alex", device: torch.device | str = "cpu") -> None:
        try:
            import lpips  # noqa: PLC0415 - optional dependency, imported on use
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise LPIPSUnavailable(
                "LPIPS needs the 'lpips' package: pip install lpips==0.1.4. "
                "Without it, PSNR and SSIM are still computed and lpips is recorded as null."
            ) from exc
        self.net = net
        self.device = torch.device(device)
        self._model = lpips.LPIPS(net=net, verbose=False).to(self.device).eval()
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Distance per image, as a ``(N,)`` tensor; lower is more similar.

        LPIPS expects inputs in ``[-1, 1]``, so the ``[0, 1]`` tensors are mapped
        there. That conversion is the one thing this wrapper adds.
        """
        if prediction.shape != target.shape:
            raise ValueError(f"shape mismatch: {tuple(prediction.shape)} against {tuple(target.shape)}")
        return self._model(
            prediction.to(self.device) * 2.0 - 1.0, target.to(self.device) * 2.0 - 1.0
        ).reshape(-1)


@dataclass
class ScoreAccumulator:
    """Mean of PSNR, SSIM and LPIPS over a whole split, weighted per image.

    Averaging per batch would weight the small last batch as heavily as a full
    one, so the values are collected per image and averaged once.
    """

    psnr: list[float] = field(default_factory=list)
    ssim: list[float] = field(default_factory=list)
    lpips: list[float] = field(default_factory=list)
    images: int = 0

    def update(
        self,
        psnr_values: Sequence[float] | torch.Tensor,
        ssim_values: Sequence[float] | torch.Tensor,
        lpips_values: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        """Add one batch of per-image scores."""
        psnr_list = [float(value) for value in _as_list(psnr_values)]
        ssim_list = [float(value) for value in _as_list(ssim_values)]
        if len(psnr_list) != len(ssim_list):
            raise ValueError(f"{len(psnr_list)} PSNR values but {len(ssim_list)} SSIM values")
        self.psnr.extend(psnr_list)
        self.ssim.extend(ssim_list)
        if lpips_values is not None:
            self.lpips.extend(float(value) for value in _as_list(lpips_values))
        self.images += len(psnr_list)

    def means(self) -> dict[str, float]:
        """Mean of each metric, ``nan`` for a metric that was never measured."""
        return {
            "psnr": _mean(self.psnr),
            "ssim": _mean(self.ssim),
            "lpips": _mean(self.lpips),
        }

    def reset(self) -> None:
        """Start a new split."""
        self.psnr.clear()
        self.ssim.clear()
        self.lpips.clear()
        self.images = 0


def _as_list(values: Sequence[float] | torch.Tensor) -> list:
    if isinstance(values, torch.Tensor):
        return values.detach().flatten().tolist()
    return list(values)


def _mean(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("inf") if values else float("nan")
    return sum(finite) / len(finite)
