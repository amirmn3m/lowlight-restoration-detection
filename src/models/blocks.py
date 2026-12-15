"""Layers shared by the three restoration families.

The comparison this project makes is only fair if the three networks differ in
their objective and in nothing else, so every layer here is used by all three.
The only per-family difference lives in :mod:`src.models.unet` (the latent head),
which is why the parameter counts stay within about one percent of one another
(1.06 percent at the default 32-64-128 widths).

Everything is built from three-argument pieces:

* :class:`ConvBlock` - two 3x3 convolutions, batch norm, ReLU. The workhorse of
  both the encoder and the decoder.
* :class:`DownBlock` - one 3x3 convolution with stride 2: halves the resolution.
* :class:`UpBlock` - nearest-neighbour upsampling, then a :class:`ConvBlock` over
  the concatenated skip connection.
* :class:`SpatialAttention` - a CBAM-style spatial gate: the channel maximum and
  the channel mean are pooled into two maps, a 7x7 convolution turns them into a
  single attention map, and the sigmoid of that map rescales every position.
  It has almost no parameters (2 * 49) and it is what lets a stage emphasise the
  regions that are dark rather than brightening the frame uniformly.

Batch norm rather than instance norm in the generator, because a restoration
batch is 8 images of the same size and batch statistics are stable at that size;
the discriminator uses instance norm, which is what makes a PatchGAN independent
of the batch it is scored in.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["ConvBlock", "DownBlock", "SpatialAttention", "UpBlock"]


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with batch norm and ReLU, padding preserved."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Halve the resolution with one strided convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """Double the resolution, concatenate the skip connection, then convolve.

    Nearest-neighbour upsampling followed by a convolution, not a transposed
    convolution: a transposed convolution with stride 2 puts a checkerboard in
    the output that a perceptual metric partly rewards, which is the last thing a
    restoration comparison needs.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat([self.up(x), skip], dim=1))


class SpatialAttention(nn.Module):
    """CBAM spatial attention: where in the frame the features matter.

    Args:
        kernel_size: Side of the convolution over the pooled maps. 7 is the value
            from the CBAM paper; it is odd, so the padding keeps the size.

    Shape:
        ``(N, C, H, W)`` in, the same shape out.
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=True)
        self.activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat(
            [x.max(dim=1, keepdim=True).values, x.mean(dim=1, keepdim=True)], dim=1
        )
        return x * self.activation(self.conv(pooled))
