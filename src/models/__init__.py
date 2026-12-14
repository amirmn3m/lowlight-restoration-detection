"""The restoration networks of Stage 2.

``blocks``         the shared layers: convolution blocks, up/down sampling, spatial attention
``unet``           the one backbone all three families share, plus the parameter count
``discriminator``  the 70x70 PatchGAN that only the GAN family trains

``build_restorer`` and ``build_discriminator`` are the two constructors the
trainer and the tests use, so a model cannot be built one way in a test and
another way in a run.
"""

from __future__ import annotations

from typing import Sequence

from torch import nn

from src.models.discriminator import PatchDiscriminator
from src.models.unet import DEFAULT_CHANNELS, FAMILIES, RestorerOutput, UNetRestorer, count_parameters

__all__ = [
    "DEFAULT_CHANNELS",
    "FAMILIES",
    "PatchDiscriminator",
    "RestorerOutput",
    "UNetRestorer",
    "build_discriminator",
    "build_restorer",
    "count_parameters",
    "parameter_table",
]


def build_restorer(
    family: str,
    *,
    channels: Sequence[int] = DEFAULT_CHANNELS,
    attention: bool = True,
    dropout: float = 0.0,
) -> UNetRestorer:
    """Build one restoration network on the shared backbone."""
    return UNetRestorer(
        family=family, channels=channels, attention=attention, dropout=dropout
    )


def build_discriminator(
    *,
    channels: Sequence[int] = (64, 128, 256, 512),
    layers: int = 3,
) -> PatchDiscriminator:
    """Build the conditional PatchGAN discriminator used by the GAN family."""
    return PatchDiscriminator(in_channels=6, channels=channels, layers=layers)


def parameter_table(
    families: Sequence[str] = FAMILIES,
    *,
    channels: Sequence[int] = DEFAULT_CHANNELS,
    attention: bool = True,
) -> dict[str, int]:
    """Generator parameters per family, as the report and the run summary show them."""
    return {
        family: count_parameters(build_restorer(family, channels=channels, attention=attention))
        for family in families
    }
