"""2D Complex-STFT U-Net for wet -> dry vocal de-effecting."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vocal_de_effecter.models import register_model


def _norm2d(channels: int) -> nn.GroupNorm:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class ResBlock2d(nn.Module):
    """Residual 2D conv block over ``(B, C, F, T)`` with optional dilation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        dilation: tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        df, dt = dilation
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=(df, dt), dilation=(df, dt)
        )
        self.norm1 = _norm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=(df, dt), dilation=(df, dt)
        )
        self.norm2 = _norm2d(out_channels)
        self.act = nn.GELU()
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


@register_model("stft_unet")
class STFTUNet(nn.Module):
    """2D U-Net over normalized complex STFT predicting a bounded complex mask + residual.

    - Input/output: ``(B, C, T)`` waveform of any length ``T``.
    - Internal per-example RMS normalization makes the network scale-equivariant across input
      recording levels.
    - The final ``1x1`` output head is zero-initialized so at step 0 ``M = 1 + 0j, R = 0`` and
      the model reconstructs the exact input wet waveform (``SI-SDR > 100 dB`` vs ``wet``).
    - Dilated bottleneck blocks provide a multi-second temporal receptive field for reverb and
      delay tails plus wide frequency context across harmonics.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        n_fft: int = 1024,
        hop_length: int = 256,
        base_channels: int = 32,
        channel_mults: Sequence[int] = (1, 2, 4, 6, 8),
        mask_scale: float = 2.0,
    ) -> None:
        super().__init__()
        if in_channels != out_channels:
            raise ValueError("STFTUNet requires in_channels == out_channels")
        if len(channel_mults) < 2:
            raise ValueError("channel_mults must have at least 2 stages")

        self.audio_channels = int(in_channels)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.mask_scale = float(mask_scale)
        self.depth = len(channel_mults) - 1

        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)

        widths = [int(base_channels) * int(m) for m in channel_mults]
        # Per audio channel we feed (real, imag, log1p(mag)).
        self.stem = nn.Sequential(
            nn.Conv2d(3 * self.audio_channels, widths[0], kernel_size=3, padding=1),
            _norm2d(widths[0]),
            nn.GELU(),
        )

        self.enc_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(self.depth):
            self.enc_blocks.append(ResBlock2d(widths[i], widths[i]))
            self.downsamples.append(
                nn.Conv2d(widths[i], widths[i + 1], kernel_size=3, stride=2, padding=1)
            )

        bottleneck_ch = widths[-1]
        self.bottleneck = nn.Sequential(
            ResBlock2d(bottleneck_ch, bottleneck_ch, dilation=(1, 1)),
            ResBlock2d(bottleneck_ch, bottleneck_ch, dilation=(2, 2)),
            ResBlock2d(bottleneck_ch, bottleneck_ch, dilation=(2, 4)),
            ResBlock2d(bottleneck_ch, bottleneck_ch, dilation=(1, 8)),
        )

        self.upsamples = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for i in range(self.depth - 1, -1, -1):
            self.upsamples.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(widths[i + 1], widths[i], kernel_size=3, padding=1),
                )
            )
            self.dec_blocks.append(ResBlock2d(widths[i] * 2, widths[i]))

        # 4 outputs per audio channel: (delta_mask_re, delta_mask_im, residual_re, residual_im)
        self.head = nn.Conv2d(widths[0], 4 * self.audio_channels, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, length = x.shape
        if channels != self.audio_channels:
            raise ValueError(f"expected {self.audio_channels} channels, got {channels}")

        rms = x.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-5)
        x_norm = x / rms

        # Ensure length >= n_fft and divisible by hop_length for clean STFT/iSTFT framing.
        padded_len = max(length, self.n_fft)
        padded_len += (-padded_len) % self.hop_length
        if padded_len != length:
            x_norm = F.pad(x_norm, (0, padded_len - length))

        flat = x_norm.reshape(batch * channels, padded_len)
        spec = torch.stft(
            flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            normalized=True,
            return_complex=True,
        )
        ri = torch.view_as_real(spec)  # (B*C, F, T_frames, 2)
        freq_bins, time_frames = ri.shape[1], ri.shape[2]
        ri = ri.reshape(batch, channels, freq_bins, time_frames, 2)
        in_re = ri[..., 0]
        in_im = ri[..., 1]
        mag = torch.sqrt(in_re.pow(2) + in_im.pow(2) + 1e-8)
        log_mag = torch.log1p(mag)

        feats = torch.cat([in_re, in_im, log_mag], dim=1)  # (B, 3*C, F, T_frames)

        multiple = 1 << self.depth
        pad_f = (-freq_bins) % multiple
        pad_t = (-time_frames) % multiple
        if pad_f or pad_t:
            feats = F.pad(feats, (0, pad_t, 0, pad_f))

        h = self.stem(feats)
        skips = []
        for enc, down in zip(self.enc_blocks, self.downsamples):
            h = enc(h)
            skips.append(h)
            h = down(h)

        h = self.bottleneck(h)

        for up, dec, skip in zip(self.upsamples, self.dec_blocks, reversed(skips)):
            h = up(h)
            if h.shape[-2:] != skip.shape[-2:]:
                h = h[..., : skip.shape[-2], : skip.shape[-1]]
            h = dec(torch.cat([h, skip], dim=1))

        if pad_f or pad_t:
            h = h[..., :freq_bins, :time_frames]

        out = self.head(h).reshape(batch, 4, channels, freq_bins, time_frames)
        m_re = 1.0 + self.mask_scale * torch.tanh(out[:, 0])
        m_im = self.mask_scale * torch.tanh(out[:, 1])
        r_re = out[:, 2]
        r_im = out[:, 3]

        est_re = m_re * in_re - m_im * in_im + r_re
        est_im = m_re * in_im + m_im * in_re + r_im
        est_ri = torch.stack([est_re, est_im], dim=-1).reshape(
            batch * channels, freq_bins, time_frames, 2
        )
        est_spec = torch.view_as_complex(est_ri.contiguous())
        wav = torch.istft(
            est_spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            normalized=True,
            length=padded_len,
        )
        wav = wav.reshape(batch, channels, padded_len)[..., :length]
        return wav * rms
