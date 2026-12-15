"""The one U-Net backbone all three families are built on.

Design, from the proposal (section 5.3):

* three down stages and three up stages, channel widths 32-64-128, so the
  bottleneck sits at an eighth of the input resolution;
* a spatial attention block after each stage (six in total: three in the encoder,
  three in the decoder);
* the families differ only in the latent head and therefore in the training
  objective, so their parameter counts stay within about one percent of one another
  (1.06 percent at the default 32-64-128 widths) and the comparison is about the
  objective, not about capacity.

What the three families share: everything except the 1x1 convolution that turns
the bottleneck features into the latent code.

* ``ae``  - a deterministic code, decoded straight away. Trained with L1 + SSIM.
* ``vae`` - a mean map and a log-variance map, sampled once per forward pass in
  training and read as the mean at evaluation time. Trained with the same
  reconstruction loss plus ``beta * KL``.
* ``gan`` - the same deterministic code as ``ae``. Trained adversarially, with a
  perceptual term and an L1 term.

The decoder output goes through a sigmoid, so a restored frame is in ``[0, 1]``,
the same range the dataloader produces. That keeps PSNR, SSIM and L1 in one
space, with no rescaling between training and evaluation to get wrong.

The VAE's latent is a spatial map, not a vector: the bottleneck is
``channels[-1] x H/8 x W/8`` (three down blocks halve the resolution three
times), the head produces two of those maps, and the KL is summed over the latent
dimensions and averaged over the batch - the textbook formulation, in
``src.losses.kl_divergence``. A vector latent would need a fully connected
head and would break the shared backbone, which is the one thing this design
cannot give up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from src.models.blocks import ConvBlock, DownBlock, SpatialAttention, UpBlock

__all__ = [
    "FAMILIES",
    "LOGVAR_EXP_MAX",
    "LOGVAR_EXP_MIN",
    "RestorerOutput",
    "UNetRestorer",
    "count_parameters",
]

#: The three families compared in the thesis.
FAMILIES: tuple[str, ...] = ("ae", "vae", "gan")

#: Encoder widths, from the proposal.
DEFAULT_CHANNELS: tuple[int, ...] = (32, 64, 128)

#: Bounds on the log-variance **inside the exponential only**: ``exp(logvar)`` is
#: evaluated between these, for overflow. The log-variance itself is not clamped,
#: because a clamped value has a zero gradient past the bound and that is exactly
#: the escape a collapsed posterior needs: it can drive the variance to nothing,
#: sit on the clamp, and stop paying the KL. Left unclamped, the ``-logvar`` term
#: keeps growing linearly with a gradient of -0.5 that never vanishes, which is what
#: a VAE's regulariser is supposed to do. The share of elements at the lower bound
#: is still reported (``kl_saturated``), because a posterior that far collapsed is
#: worth seeing even though it can no longer be hidden from the penalty.
LOGVAR_EXP_MIN: float = -30.0
LOGVAR_EXP_MAX: float = 20.0


@dataclass
class RestorerOutput:
    """What a restorer returns for one batch.

    Attributes:
        restored: ``(N, 3, H, W)`` frames in ``[0, 1]``.
        mu: VAE only, the mean of the latent; ``None`` for the other families.
        logvar: VAE only, the log-variance of the latent; ``None`` otherwise.
    """

    restored: torch.Tensor
    mu: torch.Tensor | None = None
    logvar: torch.Tensor | None = None


class UNetRestorer(nn.Module):
    """A three-down, three-up U-Net with spatial attention after every stage.

    Args:
        family: ``ae``, ``vae`` or ``gan``. Only the latent head changes.
        channels: Encoder widths, one per down stage. The decoder mirrors them.
        attention: Put a :class:`SpatialAttention` block after each stage.
        dropout: Spatial dropout probability on the bottleneck features, 0 for
            off. It carries no parameters, so it cannot move the three families
            apart on capacity, and it sits in the trunk they all share, so the
            comparison stays about the objective.
        in_channels: Input channels, 3 for RGB.
        out_channels: Output channels, 3 for RGB.

    Raises:
        ValueError: on an unknown family, or a channel list that is not three
            widths long, which is the depth the proposal fixes.
    """

    def __init__(
        self,
        family: str = "ae",
        channels: Sequence[int] = DEFAULT_CHANNELS,
        attention: bool = True,
        dropout: float = 0.0,
        in_channels: int = 3,
        out_channels: int = 3,
    ) -> None:
        super().__init__()
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
        widths = tuple(int(width) for width in channels)
        if len(widths) != 3:
            raise ValueError(f"channels must hold three widths, got {widths}")
        self.family = family
        self.channels = widths
        c1, c2, c3 = widths

        def gate() -> nn.Module:
            return SpatialAttention() if attention else nn.Identity()

        # --- encoder: three down stages -------------------------------------
        self.enc1 = ConvBlock(in_channels, c1)
        self.att1 = gate()
        self.down1 = DownBlock(c1, c2)
        self.enc2 = ConvBlock(c2, c2)
        self.att2 = gate()
        self.down2 = DownBlock(c2, c3)
        self.enc3 = ConvBlock(c3, c3)
        self.att3 = gate()
        self.down3 = DownBlock(c3, c3)

        # --- bottleneck ------------------------------------------------------
        self.bottleneck = ConvBlock(c3, c3)
        #: Dropped after the bottleneck, so the decoder never sees the same code
        #: twice in training. Off by default: the recipe that produced the first
        #: real run does not have it.
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        # The only per-family parameter difference: a VAE needs a mean and a
        # log-variance, so its 1x1 head has twice the output channels.
        latent_out = c3 * 2 if family == "vae" else c3
        # Built inside a forked RNG so that it cannot shift the initialisation of
        # everything after it. A 1x1 convolution with twice the output channels
        # consumes twice as many random numbers, so without the fork the VAE's
        # decoder started from a different draw than the autoencoder's and the
        # GAN's - a difference between families that has nothing to do with the
        # objective they are supposed to differ in. With it, every tensor the three
        # share is initialised identically at the same seed.
        with torch.random.fork_rng(devices=[]):
            self.latent = nn.Conv2d(c3, latent_out, kernel_size=1)

        # --- decoder: three up stages ---------------------------------------
        self.up3 = UpBlock(c3, c3, c3)
        self.att4 = gate()
        self.up2 = UpBlock(c3, c2, c2)
        self.att5 = gate()
        self.up1 = UpBlock(c2, c1, c1)
        self.att6 = gate()

        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)
        self._latent_channels = c3

    @property
    def latent_channels(self) -> int:
        """Channels per latent map (the VAE has two maps of this width)."""
        return self._latent_channels

    def encode(self, x: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Run the encoder and the bottleneck.

        Returns:
            The three skip connections (finest first) and the bottleneck
            features, which is what the decoder needs.
        """
        skip1 = self.att1(self.enc1(x))
        skip2 = self.att2(self.enc2(self.down1(skip1)))
        skip3 = self.att3(self.enc3(self.down2(skip2)))
        return (skip1, skip2, skip3), self.dropout(self.bottleneck(self.down3(skip3)))

    def decode(self, z: torch.Tensor, skips: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Run the decoder from a latent map and the three skip connections."""
        skip1, skip2, skip3 = skips
        x = self.att4(self.up3(z, skip3))
        x = self.att5(self.up2(x, skip2))
        x = self.att6(self.up1(x, skip1))
        return torch.sigmoid(self.head(x))

    def forward(self, x: torch.Tensor) -> RestorerOutput:
        """Restore one batch.

        In training mode the VAE samples from the posterior; in evaluation mode
        it uses the mean, so a reported PSNR does not depend on a random draw.
        """
        skips, features = self.encode(x)

        if self.family != "vae":
            return RestorerOutput(restored=self.decode(self.latent(features), skips))

        statistics = self.latent(features)
        mu, logvar = statistics.chunk(2, dim=1)
        # The log-variance is returned as it is, unclamped: the objective has to be
        # able to see, and to charge for, a posterior that runs away. Only the
        # exponential is bounded, here for the sampler's overflow and in the KL for
        # the same reason.
        if self.training:
            std = torch.exp(0.5 * torch.clamp(logvar, min=LOGVAR_EXP_MIN, max=LOGVAR_EXP_MAX))
            z = mu + std * torch.randn_like(std)
        else:
            z = mu
        return RestorerOutput(restored=self.decode(z, skips), mu=mu, logvar=logvar)


def count_parameters(module: nn.Module, *, trainable_only: bool = True) -> int:
    """Number of parameters in ``module``, in total.

    Batch-norm buffers are not parameters and are not counted. The discriminator
    of the GAN family is deliberately outside the budget: it is a training device
    that is thrown away after training, and counting it would make the GAN look
    several times larger than the autoencoder it shares a generator with.
    """
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad or not trainable_only
    )
