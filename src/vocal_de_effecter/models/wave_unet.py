"""Waveform 1D U-Net with Oobleck/Demucs-style dilated residual blocks and zero-init head."""

from __future__ import annotations

from collections.abc import Sequence

import math
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vocal_de_effecter.models import register_model


def _norm1d(channels: int) -> nn.GroupNorm:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class DilatedResUnit1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1) -> None:
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.net = nn.Sequential(
            _norm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            _norm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class ResStack1d(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        dilations: Sequence[int] = (1, 3, 9),
    ) -> None:
        super().__init__()
        self.units = nn.Sequential(
            *(DilatedResUnit1d(channels, kernel_size, d) for d in dilations)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.units(x)


@register_model("wave_unet")
class WaveUNet(nn.Module):
    """1D U-Net over raw waveform with strided downsampling, dilated residual stacks, and
    zero-initialized residual output head (starts at exact ``wet`` at step 0).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        stride: int = 4,
        kernel_size: int = 7,
        residual: bool = True,
    ) -> None:
        super().__init__()
        if residual and in_channels != out_channels:
            raise ValueError("residual output requires in_channels == out_channels")
        self.depth = int(depth)
        self.stride = int(stride)
        self.residual = bool(residual)

        channels = int(base_channels)
        self.in_conv = nn.Conv1d(in_channels, channels, kernel_size, padding=kernel_size // 2)
        self.enc_stacks = nn.ModuleList()
        self.down = nn.ModuleList()
        down_k = 2 * self.stride
        down_pad = self.stride // 2
        for _ in range(self.depth):
            self.enc_stacks.append(ResStack1d(channels, kernel_size))
            self.down.append(
                nn.Conv1d(channels, channels * 2, kernel_size=down_k, stride=self.stride, padding=down_pad)
            )
            channels *= 2

        self.bottleneck = ResStack1d(channels, kernel_size, dilations=(1, 3, 9, 27))

        self.up = nn.ModuleList()
        self.up_proj = nn.ModuleList()
        self.dec_stacks = nn.ModuleList()
        for _ in range(self.depth):
            self.up.append(
                nn.ConvTranspose1d(
                    channels, channels // 2, kernel_size=down_k, stride=self.stride, padding=down_pad
                )
            )
            self.up_proj.append(nn.Conv1d(channels, channels // 2, kernel_size=1))
            self.dec_stacks.append(ResStack1d(channels // 2, kernel_size))
            channels //= 2

        self.out_norm = _norm1d(channels)
        self.out_act = nn.GELU()
        self.out_conv = nn.Conv1d(channels, out_channels, kernel_size=1)
        if self.residual:
            nn.init.zeros_(self.out_conv.weight)
            nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: Tensor) -> Tensor:
        length = x.shape[-1]
        rms = x.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-5)
        x_norm = x / rms

        multiple = int(math.pow(self.stride, self.depth))
        pad = (-length) % multiple
        h_in = F.pad(x_norm, (0, pad)) if pad else x_norm

        h = self.in_conv(h_in)
        skips = []
        for stack, down in zip(self.enc_stacks, self.down):
            h = stack(h)
            skips.append(h)
            h = down(h)

        h = self.bottleneck(h)

        for up, proj, stack, skip in zip(self.up, self.up_proj, self.dec_stacks, reversed(skips)):
            h = up(h)
            if h.shape[-1] != skip.shape[-1]:
                h = h[..., : skip.shape[-1]]
            h = stack(proj(torch.cat([h, skip], dim=1)))

        delta = self.out_conv(self.out_act(self.out_norm(h)))
        if pad:
            delta = delta[..., :length]
        out = x_norm + delta if self.residual else delta
        return out * rms


@register_model("identity")
class IdentityModel(nn.Module):
    """Returns the input unchanged (useful as a pipeline sanity baseline)."""

    def __init__(self, **_: object) -> None:
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return x
