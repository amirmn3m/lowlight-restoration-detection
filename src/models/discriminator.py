"""The 70x70 PatchGAN discriminator of the GAN family.

A PatchGAN does not answer "is this frame real?" once. It answers it for every
70x70 patch of the frame, which is what makes the adversarial signal local: the
generator is pushed to make each patch look like a patch of a bright reference,
not to hit one global statistic. That is the reason a PatchGAN is used for
restoration at all, and it is why the receptive field is stated as a number in
the config and asserted in the tests.

The layer stack is the one from pix2pix: three stride-2 convolutions, then two
stride-1 convolutions, each followed by instance norm (except the first and the
last) and a leaky ReLU. The receptive field of that stack is 70x70, which is the
name the paper gives it.

The discriminator is conditional: it sees the low-light frame and the frame it is
scoring (the reference during a real pass, the generator's output during a fake
pass), concatenated on the channel axis. Without the condition it would only
learn what bright photographs look like, which is not the question.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

__all__ = ["PatchDiscriminator", "receptive_field"]

#: Channels of the five layers, from the pix2pix PatchGAN.
DEFAULT_CHANNELS: tuple[int, ...] = (64, 128, 256, 512)


def receptive_field(kernel_sizes: Sequence[int], strides: Sequence[int]) -> int:
    """Receptive field of a stack of convolutions, in input pixels.

    Args:
        kernel_sizes: Kernel side per layer.
        strides: Stride per layer.

    Returns:
        The side of the input square that one output cell sees.

    Raises:
        ValueError: when the two sequences differ in length.
    """
    if len(kernel_sizes) != len(strides):
        raise ValueError(
            f"{len(kernel_sizes)} kernel sizes but {len(strides)} strides"
        )
    size = 1
    jump = 1
    for kernel, stride in zip(kernel_sizes, strides):
        size += (kernel - 1) * jump
        jump *= stride
    return size


class PatchDiscriminator(nn.Module):
    """Conditional 70x70 PatchGAN discriminator.

    Args:
        in_channels: Channels of the low-light frame (3) plus the frame being
            scored (3), so 6 by default.
        channels: Channels of the four convolutional stages.
        layers: Number of stride-2 stages before the two stride-1 ones. Three
            gives the 70x70 receptive field the config asks for.

    Shape:
        ``(N, 6, H, W)`` in, ``(N, 1, h, w)`` out with ``h = H // 8 - 2`` for the
        default stack. Each output cell is the score of one patch.
    """

    def __init__(
        self,
        in_channels: int = 6,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        layers: int = 3,
    ) -> None:
        super().__init__()
        widths = tuple(int(width) for width in channels)
        if len(widths) < layers + 1:
            raise ValueError(
                f"{len(widths)} channel widths cannot cover {layers} down stages plus the final block"
            )
        self.kernel_sizes: list[int] = []
        self.strides: list[int] = []

        blocks: list[nn.Module] = []
        previous = in_channels
        for index in range(layers):
            blocks.append(
                nn.Conv2d(previous, widths[index], kernel_size=4, stride=2, padding=1, bias=index == 0)
            )
            if index > 0:
                blocks.append(nn.InstanceNorm2d(widths[index], affine=True))
            blocks.append(nn.LeakyReLU(0.2, inplace=True))
            self.kernel_sizes.append(4)
            self.strides.append(2)
            previous = widths[index]

        # Two stride-1 convolutions: this is what widens the receptive field from
        # 22 to 70 without lowering the resolution any further.
        blocks.append(nn.Conv2d(previous, widths[layers], kernel_size=4, stride=1, padding=1, bias=False))
        blocks.append(nn.InstanceNorm2d(widths[layers], affine=True))
        blocks.append(nn.LeakyReLU(0.2, inplace=True))
        self.kernel_sizes.append(4)
        self.strides.append(1)
        previous = widths[layers]

        blocks.append(nn.Conv2d(previous, 1, kernel_size=4, stride=1, padding=1, bias=True))
        self.kernel_sizes.append(4)
        self.strides.append(1)

        self.layers = nn.Sequential(*blocks)

    @property
    def receptive_field(self) -> int:
        """Side of the input patch one output cell sees, in pixels."""
        return receptive_field(self.kernel_sizes, self.strides)

    def forward(self, low: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        """Score every patch of ``candidate``, given the low-light frame."""
        return self.layers(torch.cat([low, candidate], dim=1))
