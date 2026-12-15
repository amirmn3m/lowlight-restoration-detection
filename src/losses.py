"""The three objectives, and the pieces they are built from.

The families share the backbone and differ only here:

======================  =====================================================
``ae``                  ``l1 * L1 + ssim * (1 - SSIM)``
``vae``                 the same reconstruction, plus ``beta_kl * KL``
``gan``                 the same reconstruction, plus ``perceptual * VGG16``
                        ``feature distance``, plus
                        ``adversarial * BCE(D(low, restored), real)``
======================  =====================================================

The reconstruction term is the same for all three families, and the GAN's
objective is **nested inside the autoencoder's**: every family trains with
``l1 * L1 + ssim * (1 - SSIM)``, and the family then adds its own terms on top.
That is deliberate - the comparison asks what adding a critic and a perceptual
term does to the same reconstruction problem - but it has to be said out loud,
because it means the ``gan`` row is the ``ae`` row plus two terms and not a
different reconstruction objective. A reader who assumes a pix2pix-style
``L1 + adversarial`` GAN is reading a different experiment.

Every weight is in ``configs/stage2.yaml`` under ``stage2.restoration.loss``, so
the recipe is part of the record rather than a constant inside a function.

Two notes on choices a reader would otherwise have to guess:

* **The KL term is summed over the latent dimensions and averaged over the batch**,
  which is the textbook formulation: one image's KL is the sum of the per-element
  divergences of its own latent map. With a ``128 x 32 x 32`` latent that is about
  131,072 terms per image, so the number is in the thousands of nats and ``beta``
  has to be small. It is: ``beta_kl`` in ``configs/stage2.yaml`` was chosen by the
  criterion stated there (a target share of the loss on the first batch at
  initialisation), and the share it produced is recorded in every run's history as
  ``train_kl_share``. A per-element *mean* would make the term 131,072 times
  smaller than the textbook one and would leave the VAE an autoencoder with noise.
* **The perceptual term uses VGG16 features**, which is the same family of
  measurement LPIPS makes but not LPIPS itself: the trained linear weights that
  turn feature distances into the published LPIPS number are not available as a
  loss without the ``lpips`` package, and using the raw feature distance as a
  training signal is the standard practice (Johnson et al., 2016). Evaluation
  reports LPIPS; training optimises this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from src.image_metrics import ssim
from src.models.unet import FAMILIES, LOGVAR_EXP_MAX, LOGVAR_EXP_MIN, RestorerOutput

__all__ = [
    "LossBreakdown",
    "PerceptualLoss",
    "RestorationObjective",
    "adversarial_loss",
    "kl_divergence",
    "l1_loss",
    "ssim_loss",
]

#: VGG16 feature-map indices for the layer names used in the config.
VGG16_LAYERS: dict[str, int] = {
    "relu1_2": 3,
    "relu2_2": 8,
    "relu3_3": 15,
    "relu4_3": 22,
}

#: ImageNet statistics, because the VGG16 weights were trained on them.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def l1_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean absolute error over every pixel and channel."""
    return F.l1_loss(prediction, target)


def ssim_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``1 - SSIM``, averaged over the batch, so minimising it maximises SSIM."""
    return 1.0 - ssim(prediction, target).mean()


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL between the diagonal posterior and a standard normal.

    ``KL = 0.5 * sum_dims(mu^2 + exp(logvar) - 1 - logvar)``, summed over every
    latent dimension of one image and averaged over the batch. That is the
    textbook formulation: one image's divergence from the prior is the sum of the
    divergences of its own latent elements, not their mean, so a latent map of
    131,072 elements carries a KL in the thousands of nats rather than near 1.

    ``exp`` is evaluated between :data:`LOGVAR_EXP_MIN` and :data:`LOGVAR_EXP_MAX`
    for overflow only. ``logvar`` itself is **not** clamped: below any bound the
    clamped term's gradient is zero, and a collapsed posterior could then sit on
    the bound and pay nothing. Unclamped, the ``-logvar`` term grows linearly with
    a gradient of -0.5 per element, so the penalty keeps pulling a collapsing
    posterior back and cannot be escaped.
    """
    if mu.shape != logvar.shape:
        raise ValueError(f"mu and logvar must match: {tuple(mu.shape)} against {tuple(logvar.shape)}")
    mu = mu.float()
    logvar = logvar.float()
    safe = torch.clamp(logvar, min=LOGVAR_EXP_MIN, max=LOGVAR_EXP_MAX)
    per_image = 0.5 * (mu.pow(2) + safe.exp() - 1.0 - logvar).flatten(1).sum(dim=1)
    return per_image.mean()


def adversarial_loss(score: torch.Tensor, *, real: bool) -> torch.Tensor:
    """Binary cross-entropy of a PatchGAN score against the real or fake label.

    ``BCEWithLogits``, so the discriminator's last layer has no sigmoid and the
    loss is numerically stable at the extremes where a GAN spends its time.
    """
    target = torch.ones_like(score) if real else torch.zeros_like(score)
    return F.binary_cross_entropy_with_logits(score, target)


@dataclass
class LossBreakdown:
    """A loss and its named parts.

    Attributes:
        total: The tensor to call ``backward`` on.
        terms: Detached floats for the history, one entry per active term.
    """

    total: torch.Tensor
    terms: dict[str, float] = field(default_factory=dict)


class PerceptualLoss(nn.Module):
    """L1 distance between VGG16 feature maps of two frames.

    Args:
        backbone: ``vgg16``; the only backbone the config offers, kept as an
            argument so a test can name it.
        pretrained: Load the ImageNet weights. A run that reports numbers must
            leave this true; the offline smoke test sets it false and the run
            summary records which one it was.
        layers: Feature layers to compare, by the usual ``relu<block>_<conv>``
            names.

    Raises:
        ValueError: on a backbone or layer name this module does not implement.
    """

    def __init__(
        self,
        backbone: str = "vgg16",
        pretrained: bool = True,
        layers: Sequence[str] = ("relu1_2", "relu2_2", "relu3_3", "relu4_3"),
    ) -> None:
        super().__init__()
        if backbone != "vgg16":
            raise ValueError(f"unsupported perceptual backbone {backbone!r}; only 'vgg16' is implemented")
        unknown = [name for name in layers if name not in VGG16_LAYERS]
        if unknown:
            raise ValueError(f"unknown VGG16 layer(s) {unknown}; choose from {sorted(VGG16_LAYERS)}")
        from torchvision.models import VGG16_Weights, vgg16  # noqa: PLC0415 - keeps import cost out of Stage 1

        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            features = vgg16(weights=weights).features.eval()
        except Exception as exc:  # noqa: BLE001 - reported as one clear sentence
            # The GAN's objective is defined with ImageNet features. Training without
            # them would be a different objective under the same name, so this stops
            # before the first step instead of substituting something quieter.
            raise RuntimeError(
                "the perceptual term needs the pretrained VGG16 weights (about 528 MB) and they "
                f"could not be loaded ({type(exc).__name__}: {exc}). The first run downloads them "
                "once, so that run needs internet. Nothing has been trained."
            ) from exc
        for parameter in features.parameters():
            parameter.requires_grad_(False)
        self.features = features
        self.pretrained = bool(pretrained)
        self.layer_indices = sorted(VGG16_LAYERS[name] for name in layers)
        self.max_index = max(self.layer_indices)
        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Mean feature distance over the configured layers."""
        predicted_features = self._features(prediction)
        # The reference is a constant of the objective, so its features need no
        # graph. On a 6 GB card that is the difference between fitting and not.
        with torch.no_grad():
            target_features = self._features(target)
        total = predicted_features[0].new_zeros(())
        for first, second in zip(predicted_features, target_features):
            total = total + F.l1_loss(first, second)
        return total / len(predicted_features)

    def _features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Feature maps at the configured layers, in one pass up to the deepest."""
        x = self._normalise(x)
        collected: list[torch.Tensor] = []
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in self.layer_indices:
                collected.append(x)
            if index >= self.max_index:
                break
        return collected

    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class RestorationObjective(nn.Module):
    """The training loss of one family, built from the config's weights.

    Args:
        family: ``ae``, ``vae`` or ``gan``.
        l1: Weight of the L1 term.
        ssim: Weight of the ``1 - SSIM`` term.
        beta_kl: Weight of the KL term (VAE only).
        perceptual: Weight of the VGG16 perceptual term (GAN only).
        adversarial: Weight of the adversarial term (GAN only, supplied per step).
        perceptual_pretrained: Load ImageNet weights for the perceptual backbone.
        perceptual_layers: Layers of the perceptual backbone to compare.

    Raises:
        ValueError: on an unknown family, or a negative weight.
    """

    def __init__(
        self,
        family: str,
        *,
        l1: float = 1.0,
        ssim: float = 1.0,
        beta_kl: float = 1e-3,
        perceptual: float = 0.1,
        adversarial: float = 0.1,
        perceptual_pretrained: bool = True,
        perceptual_layers: Sequence[str] = ("relu1_2", "relu2_2", "relu3_3", "relu4_3"),
    ) -> None:
        super().__init__()
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
        for name, value in (
            ("l1", l1),
            ("ssim", ssim),
            ("beta_kl", beta_kl),
            ("perceptual", perceptual),
            ("adversarial", adversarial),
        ):
            if value < 0:
                raise ValueError(f"loss weight {name} must not be negative, got {value}")
        self.family = family
        self.weights = {
            "l1": float(l1),
            "ssim": float(ssim),
            "kl": float(beta_kl),
            "perceptual": float(perceptual),
            "adversarial": float(adversarial),
        }
        self.perceptual = (
            PerceptualLoss(pretrained=perceptual_pretrained, layers=perceptual_layers)
            if family == "gan" and self.weights["perceptual"] > 0
            else None
        )

    def describe(self) -> dict[str, float | str]:
        """What this objective is, for the run summary."""
        terms = {
            "l1": self.weights["l1"],
            "ssim": self.weights["ssim"],
        }
        if self.family == "vae":
            terms["kl"] = self.weights["kl"]
        if self.family == "gan":
            terms["perceptual"] = self.weights["perceptual"]
            terms["adversarial"] = self.weights["adversarial"]
            terms["perceptual_weights"] = (
                "imagenet" if getattr(self.perceptual, "pretrained", False) else "untrained"
            )
        return terms

    def forward(
        self,
        output: RestorerOutput,
        target: torch.Tensor,
        *,
        fake_score: torch.Tensor | None = None,
    ) -> LossBreakdown:
        """Score one batch.

        Args:
            output: What the restorer returned; ``mu`` and ``logvar`` are read for
                the VAE.
            target: The bright reference.
            fake_score: The discriminator's score of ``output.restored``, which the
                GAN's generator step needs. Ignored by the other families.

        Returns:
            The weighted total and the unweighted value of each active term.

        Raises:
            ValueError: when the GAN is asked for a total without a discriminator
                score, which would silently train a GAN without its adversarial
                term.
        """
        restored = output.restored
        terms: dict[str, float] = {}
        total = torch.zeros((), device=restored.device, dtype=restored.dtype)

        l1_value = l1_loss(restored, target)
        total = total + self.weights["l1"] * l1_value
        terms["l1"] = float(l1_value.detach())

        ssim_value = ssim_loss(restored, target)
        total = total + self.weights["ssim"] * ssim_value
        terms["ssim"] = float(ssim_value.detach())

        if self.family == "vae":
            if output.mu is None or output.logvar is None:
                raise ValueError("the VAE objective needs the restorer's mu and logvar")
            kl_value = kl_divergence(output.mu, output.logvar)
            total = total + self.weights["kl"] * kl_value
            terms["kl"] = float(kl_value.detach())
            # The share of latent elements whose variance is at the numerical
            # floor. It no longer buys an escape - the KL still charges for the
            # log-variance below the floor - but a posterior that far collapsed is
            # worth seeing in the run's history.
            terms["kl_saturated"] = float((output.logvar <= LOGVAR_EXP_MIN).float().mean())

        if self.family == "gan":
            if self.perceptual is not None:
                perceptual_value = self.perceptual(restored, target)
                total = total + self.weights["perceptual"] * perceptual_value
                terms["perceptual"] = float(perceptual_value.detach())
            if fake_score is None:
                raise ValueError(
                    "the GAN objective needs the discriminator's score of the restored frame"
                )
            adversarial_value = adversarial_loss(fake_score, real=True)
            total = total + self.weights["adversarial"] * adversarial_value
            terms["adversarial"] = float(adversarial_value.detach())

        if self.family == "vae":
            # The share is the number that decides whether this family is a VAE at
            # all. A weighted KL that is a fraction of a percent of the total means
            # the regulariser is not training anything, and the run should say so
            # rather than leave it to be discovered from the loss curve.
            total_value = float(total.detach())
            weighted = float(self.weights["kl"] * kl_value.detach())
            terms["kl_weighted"] = weighted
            terms["kl_share"] = weighted / total_value if total_value else 0.0

        # The total is recorded first: it is the curve the figure draws, and the
        # individual terms explain it.
        terms = {"loss": float(total.detach()), **terms}
        return LossBreakdown(total=total, terms=terms)

    def as_mapping(self) -> Mapping[str, float]:
        """The weights, for logging."""
        return dict(self.weights)
