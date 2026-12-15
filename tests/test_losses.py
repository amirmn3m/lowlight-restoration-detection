"""The three objectives and the pieces they are built from.

Hand-computed cases, because a loss that is quietly wrong trains a network that
is quietly wrong and no shape check would notice. The composition tests are the
ones that matter for the thesis: they pin which term each family actually
optimises and with what weight.
"""

from __future__ import annotations

import pytest
import torch

from src.losses import (
    PerceptualLoss,
    RestorationObjective,
    adversarial_loss,
    kl_divergence,
    l1_loss,
    ssim_loss,
)
from src.models.unet import RestorerOutput


def test_l1_is_the_mean_absolute_error() -> None:
    prediction = torch.tensor([[[[0.0, 0.5]]]])
    target = torch.tensor([[[[1.0, 0.5]]]])
    # Two pixels: one off by 1.0, one exact. The mean is 0.5, not 1.0: a
    # per-image sum would scale with the number of pixels.
    assert l1_loss(prediction, target).item() == pytest.approx(0.5)


def test_ssim_is_one_for_identical_frames_and_lower_for_noise() -> None:
    frame = torch.rand(2, 3, 32, 32)
    assert ssim_loss(frame, frame).item() == pytest.approx(0.0, abs=1e-5)
    noisy = (frame + 0.3 * torch.rand_like(frame)).clamp(0, 1)
    assert ssim_loss(noisy, frame).item() > 0.0


def test_kl_is_zero_for_a_standard_normal_posterior() -> None:
    mu = torch.zeros(2, 4, 8, 8)
    logvar = torch.zeros(2, 4, 8, 8)
    assert kl_divergence(mu, logvar).item() == pytest.approx(0.0, abs=1e-6)


def test_kl_grows_with_a_mean_that_leaves_zero() -> None:
    logvar = torch.zeros(1, 4, 8, 8)
    small = kl_divergence(torch.full((1, 4, 8, 8), 0.1), logvar)
    large = kl_divergence(torch.full((1, 4, 8, 8), 1.0), logvar)
    assert large > small > 0
    # 0.5 * mu^2 per element, summed over the 256 elements of the map.
    assert large.item() == pytest.approx(0.5 * 256, rel=1e-5)


def test_kl_is_summed_over_the_latent_dimensions_not_averaged() -> None:
    """The textbook KL, so a per-element mean cannot come back.

    Four elements with mu = 1 and logvar = 0 contribute 0.5 each: one image's
    divergence from the prior is their sum, 2.0, not their mean, 0.5. On the real
    latent map that is the difference between a term in the hundreds of nats and one
    near 1, and it is the whole reason beta can be a meaningful number.
    """
    mu = torch.ones(1, 1, 2, 2)
    logvar = torch.zeros(1, 1, 2, 2)
    assert kl_divergence(mu, logvar).item() == pytest.approx(2.0)
    # Averaged over the batch, so two identical images give the same number.
    assert kl_divergence(mu.repeat(2, 1, 1, 1), logvar.repeat(2, 1, 1, 1)).item() == pytest.approx(2.0)


def test_a_collapsed_posterior_still_pays_and_still_has_a_gradient() -> None:
    """The numerical floor on exp() must not become a free escape.

    A clamp on logvar itself has a zero gradient below the bound, so a posterior that
    collapsed onto it would stop paying the KL and the encoder could hide an
    arbitrarily deep collapse behind it. Only exp() is bounded, so the -logvar term
    keeps growing and keeps pulling back, at a gradient of -0.5 per element that
    never vanishes.
    """
    mu = torch.zeros(1, 2, 2, 2)
    logvar = torch.full((1, 2, 2, 2), -200.0, requires_grad=True)
    kl = kl_divergence(mu, logvar)
    assert torch.isfinite(kl)
    # 0.5 * (exp(logvar) - 1 - logvar) per element, 8 elements: 0.5 * 199 * 8 = 796.
    assert kl.item() == pytest.approx(796.0, rel=1e-3)
    kl.backward()
    assert logvar.grad is not None
    assert torch.all(logvar.grad < 0), "the gradient must push the log-variance up"


def test_adversarial_loss_is_lower_when_the_discriminator_is_fooled() -> None:
    fooled = torch.full((1, 1, 8, 8), 5.0)
    caught = torch.full((1, 1, 8, 8), -5.0)
    assert adversarial_loss(fooled, real=True) < adversarial_loss(caught, real=True)
    assert adversarial_loss(caught, real=False) < adversarial_loss(fooled, real=False)


def _output(family: str, value: float = 0.4) -> RestorerOutput:
    restored = torch.full((2, 3, 32, 32), value)
    if family != "vae":
        return RestorerOutput(restored=restored)
    return RestorerOutput(
        restored=restored,
        mu=torch.full((2, 4, 4, 4), 0.5),
        logvar=torch.zeros(2, 4, 4, 4),
    )


def test_the_autoencoder_objective_is_l1_plus_ssim() -> None:
    objective = RestorationObjective("ae", l1=1.0, ssim=1.0)
    target = torch.zeros(2, 3, 32, 32)
    breakdown = objective(_output("ae"), target)
    expected = 1.0 * l1_loss(_output("ae").restored, target) + 1.0 * ssim_loss(
        _output("ae").restored, target
    )
    assert breakdown.total.item() == pytest.approx(expected.item(), rel=1e-5)
    assert set(breakdown.terms) == {"loss", "l1", "ssim"}


def test_the_vae_objective_adds_a_kl_term_that_is_not_a_rounding_error() -> None:
    objective = RestorationObjective("vae", l1=1.0, ssim=1.0, beta_kl=1.5e-4)
    target = torch.zeros(2, 3, 32, 32)
    output = _output("vae")
    breakdown = objective(output, target)
    assert "kl" in breakdown.terms
    # mu = 0.5 and logvar = 0 contribute 0.125 per latent element, summed over the map.
    elements = output.mu.numel() // output.mu.shape[0]
    assert breakdown.terms["kl"] == pytest.approx(0.125 * elements, rel=1e-4)
    assert breakdown.terms["kl_weighted"] == pytest.approx(1.5e-4 * breakdown.terms["kl"])
    # The configured weight puts the KL inside the band configs/stage2.yaml states:
    # visible, so it shapes the latent, and not dominant, so the reconstruction trains.
    assert 0.0 < breakdown.terms["kl_share"] < 0.15


def test_the_gan_objective_needs_a_discriminator_score() -> None:
    objective = RestorationObjective("gan", l1=1.0, perceptual=0.0, adversarial=0.1)
    target = torch.zeros(2, 3, 32, 32)
    with pytest.raises(ValueError, match="discriminator"):
        objective(_output("gan"), target)

    score = torch.zeros(2, 1, 8, 8)
    breakdown = objective(_output("gan"), target, fake_score=score)
    assert "adversarial" in breakdown.terms
    assert breakdown.terms["adversarial"] == pytest.approx(0.6931, abs=1e-3)


def test_the_gan_weights_come_from_the_configuration() -> None:
    objective = RestorationObjective("gan", l1=1.0, perceptual=0.0, adversarial=0.1)
    description = objective.describe()
    assert description["adversarial"] == pytest.approx(0.1)
    assert description["l1"] == pytest.approx(1.0)

    heavier = RestorationObjective("gan", l1=2.0, perceptual=0.0, adversarial=0.5)
    target = torch.zeros(2, 3, 32, 32)
    score = torch.zeros(2, 1, 8, 8)
    light = objective(_output("gan"), target, fake_score=score).total
    heavy = heavier(_output("gan"), target, fake_score=score).total
    assert heavy > light


def test_a_negative_weight_is_refused() -> None:
    with pytest.raises(ValueError):
        RestorationObjective("ae", l1=-1.0)
    with pytest.raises(ValueError):
        RestorationObjective("nope")


def test_the_perceptual_term_is_zero_for_identical_frames() -> None:
    # Untrained VGG16 features: the weights do not matter for this property, and
    # an untrained backbone keeps the test offline.
    perceptual = PerceptualLoss(pretrained=False, layers=("relu1_2", "relu2_2"))
    frame = torch.rand(1, 3, 64, 64)
    assert perceptual(frame, frame).item() == pytest.approx(0.0, abs=1e-6)
    other = torch.rand(1, 3, 64, 64)
    assert perceptual(other, frame).item() > 0.0


def test_an_unknown_perceptual_layer_is_refused() -> None:
    with pytest.raises(ValueError):
        PerceptualLoss(pretrained=False, layers=("relu9_9",))
    with pytest.raises(ValueError):
        PerceptualLoss(backbone="resnet", pretrained=False)


def test_the_gan_objective_keeps_the_reconstruction_term() -> None:
    """The GAN's objective is the autoencoder's plus two terms, not a replacement.

    This is the composition the module docstring used to get wrong, and it is the
    one a reader of the paper has to be told about: a ``gan`` row is comparable with
    an ``ae`` row only because both train on L1 and SSIM, and the GAN adds a critic
    and a perceptual term on top.
    """
    output = _output("gan")
    objective = RestorationObjective("gan", l1=1.0, ssim=1.0, perceptual=0.0, adversarial=0.1)
    target = torch.zeros(2, 3, 32, 32)
    breakdown = objective(output, target, fake_score=torch.zeros(2, 1, 8, 8))

    assert {"l1", "ssim", "adversarial"} <= set(breakdown.terms)
    expected = (
        l1_loss(output.restored, target)
        + ssim_loss(output.restored, target)
        + 0.1 * breakdown.terms["adversarial"]
    )
    assert breakdown.total.item() == pytest.approx(expected.item(), rel=1e-5)


def test_the_vae_records_the_kl_share_and_whether_the_posterior_is_clamped() -> None:
    """The two numbers that say whether the VAE's regulariser is doing anything.

    A weighted KL that is a fraction of a percent of the loss is not training the
    latent distribution, and a posterior pinned at the lower clamp cannot be pulled
    back by it. Both are recorded per epoch so the run answers the question itself.
    """
    from src.models.unet import LOGVAR_EXP_MIN

    objective = RestorationObjective("vae", l1=1.0, ssim=1.0, beta_kl=1.5e-4)
    target = torch.zeros(2, 3, 32, 32)
    output = _output("vae")
    breakdown = objective(output, target)

    assert breakdown.terms["kl_saturated"] == 0.0
    assert 0.0 < breakdown.terms["kl_share"] < 0.15
    assert breakdown.terms["kl_weighted"] == pytest.approx(1.5e-4 * breakdown.terms["kl"])
    assert breakdown.terms["kl_share"] == pytest.approx(
        breakdown.terms["kl_weighted"] / breakdown.terms["loss"]
    )

    collapsed = RestorerOutput(
        restored=output.restored,
        mu=output.mu,
        logvar=torch.full_like(output.logvar, LOGVAR_EXP_MIN),
    )
    assert objective(collapsed, target).terms["kl_saturated"] == 1.0
