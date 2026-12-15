"""PSNR, SSIM and the accumulator that averages them over a split.

PSNR and SSIM are implemented in this repository rather than imported, so the
definitions (window, range, reduction) are testable. These are the cases that
catch a wrong definition: an identical pair, a known error, and a scale.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

import pytest
import torch
from PIL import Image

from src.image_metrics import (
    LPIPSMetric,
    LPIPSUnavailable,
    ScoreAccumulator,
    gaussian_window,
    psnr,
    ssim,
    ssim_map,
)


def test_psnr_of_an_identical_pair_is_the_capped_maximum() -> None:
    frame = torch.rand(2, 3, 32, 32)
    values = psnr(frame, frame)
    assert values.shape == (2,)
    # Capped at -10 * log10(1e-10) rather than reported as infinity.
    assert all(value.item() == pytest.approx(100.0, abs=1e-3) for value in values)


def test_psnr_matches_the_hand_computed_value() -> None:
    # A constant error of 0.1 over every pixel: MSE = 0.01, so PSNR = 20 dB.
    prediction = torch.full((1, 3, 8, 8), 0.5)
    target = torch.full((1, 3, 8, 8), 0.6)
    assert psnr(prediction, target).item() == pytest.approx(20.0, abs=1e-4)
    # A constant error of 0.01 gives 40 dB.
    target = torch.full((1, 3, 8, 8), 0.51)
    assert psnr(prediction, target).item() == pytest.approx(40.0, abs=1e-4)


def test_psnr_falls_as_the_error_grows() -> None:
    target = torch.zeros(1, 3, 16, 16)
    small = psnr(torch.full((1, 3, 16, 16), 0.05), target)
    large = psnr(torch.full((1, 3, 16, 16), 0.20), target)
    assert small > large


def test_ssim_is_one_for_identical_frames() -> None:
    frame = torch.rand(2, 3, 32, 32)
    assert all(value.item() == pytest.approx(1.0, abs=1e-5) for value in ssim(frame, frame))


def test_ssim_drops_when_structure_is_destroyed() -> None:
    structured = torch.zeros(1, 3, 32, 32)
    structured[:, :, :16, :] = 1.0
    destroyed = torch.rand(1, 3, 32, 32)
    assert ssim(structured, destroyed).item() < ssim(structured, structured).item()


def test_ssim_map_keeps_the_input_resolution() -> None:
    frame = torch.rand(1, 3, 24, 40)
    assert ssim_map(frame, frame).shape == (1, 3, 24, 40)


def test_the_ssim_window_shrinks_for_a_small_frame_instead_of_failing() -> None:
    tiny = torch.rand(1, 3, 7, 7)
    assert ssim(tiny, tiny).item() == pytest.approx(1.0, abs=1e-4)


def test_a_mismatched_pair_is_refused() -> None:
    with pytest.raises(ValueError):
        psnr(torch.zeros(1, 3, 8, 8), torch.zeros(1, 3, 8, 9))
    with pytest.raises(ValueError):
        ssim(torch.zeros(1, 3, 8, 8), torch.zeros(2, 3, 8, 8))


def test_the_gaussian_window_is_normalised() -> None:
    window = gaussian_window(11, 1.5, 3)
    assert window.shape == (3, 1, 11, 11)
    assert window.sum().item() == pytest.approx(3.0, rel=1e-5)
    with pytest.raises(ValueError):
        gaussian_window(4, 1.5, 1)


def test_the_accumulator_weights_by_images_not_by_batches() -> None:
    accumulator = ScoreAccumulator()
    accumulator.update([10.0, 20.0, 30.0], [0.5, 0.6, 0.7])
    accumulator.update([40.0], [0.8])
    means = accumulator.means()
    assert accumulator.images == 4
    assert means["psnr"] == pytest.approx(25.0)
    assert means["ssim"] == pytest.approx(0.65)
    # LPIPS was never measured: it is reported as NaN, not as zero.
    assert math.isnan(means["lpips"])


def test_the_accumulator_rejects_a_mismatched_update() -> None:
    accumulator = ScoreAccumulator()
    with pytest.raises(ValueError):
        accumulator.update([1.0, 2.0], [0.5])


def test_lpips_says_so_when_the_package_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Blocking the import is how the message a user actually sees gets tested,
    # without downloading AlexNet weights to test it.
    monkeypatch.setitem(sys.modules, "lpips", None)
    with pytest.raises(LPIPSUnavailable, match="pip install lpips"):
        LPIPSMetric("alex", "cpu")


# -- the precision of the SSIM term -----------------------------------------
#
# SSIM's local variance is E[x^2] - E[x]^2, a difference of two nearly equal
# numbers. In half precision it cancels on a smooth dark crop: the variance goes
# negative, and the 1/(variance + C2) factor returns a NaN gradient (measured:
# 849 to 14,741 NaN entries on real LOL dark crops at patch 64 and 256) or a
# gradient orders of magnitude too large. Under a GradScaler that becomes a
# silently skipped optimizer step. These three tests are the gate: one fails on
# the old code, one pins the fp32 path to an independent float64 reference, and
# one pins the half-precision path to the fp32 value.


def _near_constant_dark_frame(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """A smooth, very dark crop with a tiny perturbation, the case that cancels."""
    generator = torch.Generator().manual_seed(seed)
    prediction = torch.rand(1, 3, 32, 32, generator=generator) * 0.01 + 0.02
    target = prediction + 0.001 * torch.randn(1, 3, 32, 32, generator=generator)
    return prediction, target


def _float64_reference(prediction: torch.Tensor, target: torch.Tensor, *, window_size: int = 11,
                       sigma: float = 1.5, data_range: float = 1.0) -> float:
    """Mean SSIM per image, computed in numpy float64, sharing no code with the source.

    Written out from the definition on purpose: a reference that calls the function
    under test cannot catch a wrong window, a wrong padding or a wrong reduction.
    """
    prediction = prediction.detach().cpu().numpy().astype("float64")
    target = target.detach().cpu().numpy().astype("float64")
    size = min(window_size, min(prediction.shape[-2:]) | 1)
    offsets = np.arange(size) - size // 2
    kernel = np.exp(-(offsets**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    window = np.outer(kernel, kernel)
    pad = size // 2
    padded_prediction = np.pad(prediction, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    padded_target = np.pad(target, ((0, 0), (0, 0), (pad, pad), (pad, pad)))

    def local_mean(frames: "np.ndarray") -> "np.ndarray":
        view = np.lib.stride_tricks.sliding_window_view(frames, (size, size), axis=(2, 3))
        return np.einsum("nchwij,ij->nchw", view, window)

    mean_prediction = local_mean(padded_prediction)
    mean_target = local_mean(padded_target)
    variance_prediction = local_mean(padded_prediction**2) - mean_prediction**2
    variance_target = local_mean(padded_target**2) - mean_target**2
    covariance = local_mean(padded_prediction * padded_target) - mean_prediction * mean_target
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2 * mean_prediction * mean_target + c1) * (2 * covariance + c2)
    denominator = (mean_prediction**2 + mean_target**2 + c1) * (
        variance_prediction + variance_target + c2
    )
    return float((numerator / denominator).mean())


def test_ssim_matches_an_independent_float64_reference() -> None:
    torch.manual_seed(0)
    prediction = torch.rand(2, 3, 24, 24)
    target = (prediction + 0.05 * torch.randn(2, 3, 24, 24)).clamp(0, 1)
    ours = float(ssim(prediction, target).mean())
    reference = _float64_reference(prediction, target)
    assert ours == pytest.approx(reference, abs=1e-6)


def test_ssim_backward_is_finite_under_fp16_autocast() -> None:
    prediction, target = _near_constant_dark_frame()
    reference = float(ssim(prediction, target).mean())
    frame = prediction.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.float16):
        value = ssim(frame, target).mean()
    assert torch.isfinite(value), "the SSIM term itself went non-finite in fp16"
    assert float(value.detach()) == pytest.approx(reference, abs=1e-6)
    value.backward()
    assert frame.grad is not None
    assert torch.isfinite(frame.grad).all(), "the fp16 backward pass returned NaN, which a scaler would skip"


def test_ssim_under_fp16_autocast_returns_the_fp32_value() -> None:
    # Same numbers as the test above, stated as the regression it is: the term is
    # identical whether or not the caller is in a half-precision context.
    torch.manual_seed(1)
    prediction = torch.rand(2, 3, 40, 40) * 0.2
    target = (prediction + 0.01 * torch.randn(2, 3, 40, 40)).clamp(0, 1)
    plain = ssim_map(prediction, target)
    with torch.autocast("cpu", dtype=torch.float16):
        half = ssim_map(prediction, target)
    assert half.dtype == torch.float32
    assert torch.allclose(plain, half, atol=1e-6)


# The reference gate. Everything above pins this implementation against itself, a
# hand-computed case, or a float64 rewrite of the same formula; none of them can catch
# "the definition in this module is not the published metric". These do: scikit-image
# implements the published SSIM and PSNR, and the fixture is a real frame rather than
# random noise, because the size of the gap to a different definition depends on the
# image.
#
# The two definitions, and the sentence a table has to carry:
#   this project  Wang et al. 2004, 11x11 Gaussian window sigma 1.5, zero padding,
#                 mean over the full map, data_range 1.0
#   skimage       same window and sigma when asked for gaussian_weights=True, but it
#                 crops the border before averaging; its *default* is a 7x7 uniform
#                 window, which is a different number again.
# Measured on tests/fixtures/external_frame.png: this module 0.7620 (full map) and
# 0.7442 (interior), skimage Gaussian 11/1.5 0.7442, skimage default 0.7388. The
# default differs by 0.023, which is larger than the between-family differences the
# thesis reports, so the two must never be quoted interchangeably.

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "external_frame.png"


def _fixture_pair() -> tuple[torch.Tensor, torch.Tensor]:
    """The real fixture frame and a perturbed copy, as (1, 3, H, W) float tensors in [0, 1]."""
    frame = np.asarray(Image.open(FIXTURE).convert("RGB"), dtype=np.float64) / 255.0
    noise = np.random.default_rng(0).standard_normal(frame.shape)
    degraded = np.clip(frame + 0.02 * noise, 0.0, 1.0)
    to_tensor = lambda array: torch.from_numpy(array).permute(2, 0, 1)[None].float()  # noqa: E731
    return to_tensor(degraded), to_tensor(frame)


def test_ssim_matches_skimage_on_the_same_gaussian_definition() -> None:
    """The gate: the reported SSIM is the published metric, not a lookalike.

    scikit-image crops the window border before averaging, so the comparison is made on
    the same interior of this module's map. Agreement there pins the window, the sigma,
    the constants and the covariance normalisation.
    """
    from skimage.metrics import structural_similarity

    prediction, target = _fixture_pair()
    ours = ssim_map(prediction, target)
    pad = 5  # (11 - 1) // 2, the border scikit-image drops
    interior = float(ours[..., pad:-pad, pad:-pad].mean())
    reference = structural_similarity(
        target[0].permute(1, 2, 0).numpy().astype(np.float64),
        prediction[0].permute(1, 2, 0).numpy().astype(np.float64),
        data_range=1.0,
        channel_axis=2,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    )
    assert interior == pytest.approx(reference, abs=1e-5)


def test_the_ssim_this_project_reports_is_not_skimages_default() -> None:
    """The sentence in the module docstring, pinned: the two definitions differ materially.

    If someone replaces this module's SSIM with scikit-image's default, the number in
    every table moves by about 0.02 without any code looking wrong. This fails first.
    """
    from skimage.metrics import structural_similarity

    prediction, target = _fixture_pair()
    ours = float(ssim(prediction, target).mean())
    default = structural_similarity(
        target[0].permute(1, 2, 0).numpy().astype(np.float64),
        prediction[0].permute(1, 2, 0).numpy().astype(np.float64),
        data_range=1.0,
        channel_axis=2,
    )
    assert abs(ours - default) > 0.01, (
        f"this module's SSIM ({ours:.4f}) now matches scikit-image's default ({default:.4f}); "
        "either the definition changed or the documented difference is stale"
    )


def test_psnr_matches_the_skimage_reference() -> None:
    from skimage.metrics import peak_signal_noise_ratio

    prediction, target = _fixture_pair()
    ours = float(psnr(prediction, target).mean())
    reference = peak_signal_noise_ratio(
        target[0].permute(1, 2, 0).numpy().astype(np.float64),
        prediction[0].permute(1, 2, 0).numpy().astype(np.float64),
        data_range=1.0,
    )
    assert ours == pytest.approx(reference, abs=1e-4)


def test_the_lpips_version_is_readable_beside_the_backbone() -> None:
    """The number the thesis reports is the package's network with its own weights.

    Recording ``lpips_net: alex`` names the backbone and not the metric: the linear
    weights that turn a feature distance into LPIPS are the package's, and a different
    release is a different number under the same name. ``requirements.txt`` pins the
    version, and a run now records it beside the backbone so a table can say which
    definition produced it.
    """
    from src.image_metrics import lpips_version

    version = lpips_version()
    pytest.importorskip("lpips", reason="lpips is optional; without it there is no version")
    assert version is not None and version.strip(), (
        "lpips imports but its distribution version could not be read, so a run cannot "
        "record which definition of LPIPS it reported"
    )
    assert version == pytest.importorskip("importlib.metadata").version("lpips")
