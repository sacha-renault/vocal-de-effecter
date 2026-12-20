"""Waveform / spectral losses (with phase supervision) and metrics."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def si_sdr(estimate: Tensor, reference: Tensor, eps: float = 1e-8) -> Tensor:
    """Scale-invariant SDR in dB, reduced over the last dimension.

    Accepts ``(..., T)`` tensors; e.g. ``(B, T)`` returns ``(B,)`` and ``(B, 1, T)``
    returns ``(B, 1)``.
    """
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    reference = reference - reference.mean(dim=-1, keepdim=True)
    scale = (estimate * reference).sum(dim=-1, keepdim=True) / (
        reference.pow(2).sum(dim=-1, keepdim=True) + eps
    )
    target = scale * reference
    noise = estimate - target
    return 10.0 * torch.log10(
        (target.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps)
    )


class MultiResSTFTLoss(nn.Module):
    """Multi-resolution STFT loss returning both magnitude and phase-aware complex terms.

    Uses ``normalized=True`` STFTs so all FFT resolutions contribute at the same energy scale.
    - ``mag_loss``: spectral convergence + log-magnitude L1 (with a ``-60 dB`` floor so silent
      high-frequency bins don't dominate gradients).
    - ``complex_loss``: power-compressed complex STFT L1 (``|X|^c * X / |X|`` with ``c = 0.3``),
      which supervises fine harmonic phase alongside compressed magnitude.
    """

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (512, 1024, 2048),
        compression: float = 0.3,
        mag_floor: float = 1e-3,
    ) -> None:
        super().__init__()
        self.fft_sizes = tuple(int(n) for n in fft_sizes)
        self.compression = float(compression)
        self.mag_floor = float(mag_floor)

    def forward(self, pred: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        x = pred.reshape(-1, pred.shape[-1]).float()
        y = target.reshape(-1, target.shape[-1]).float()
        mag_losses = []
        complex_losses = []
        eps_sq = 1e-6  # sqrt(1e-6) = 1e-3 amplitude floor
        power = self.compression - 1.0

        for n_fft in self.fft_sizes:
            if x.shape[-1] < n_fft:
                continue
            window = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
            common = dict(
                n_fft=n_fft,
                hop_length=n_fft // 4,
                win_length=n_fft,
                window=window,
                center=True,
                normalized=True,
                return_complex=True,
            )
            sx = torch.view_as_real(torch.stft(x, **common))
            sy = torch.view_as_real(torch.stft(y, **common))

            mag_x = torch.sqrt(sx.pow(2).sum(dim=-1) + eps_sq)
            mag_y = torch.sqrt(sy.pow(2).sum(dim=-1) + eps_sq)

            diff = mag_x - mag_y
            spectral_convergence = torch.linalg.norm(diff, dim=(-2, -1)) / (
                torch.linalg.norm(mag_y, dim=(-2, -1)) + self.mag_floor
            )
            log_mag_l1 = F.l1_loss(
                torch.log(mag_x + self.mag_floor),
                torch.log(mag_y + self.mag_floor),
            )
            mag_losses.append(spectral_convergence.mean() + log_mag_l1)

            comp_x = sx * mag_x.unsqueeze(-1).pow(power)
            comp_y = sy * mag_y.unsqueeze(-1).pow(power)
            complex_losses.append(F.l1_loss(comp_x, comp_y))

        if not mag_losses:
            raise ValueError(
                f"audio crop too short for all fft sizes {self.fft_sizes} "
                f"(got {x.shape[-1]} samples)"
            )
        return torch.stack(mag_losses).mean(), torch.stack(complex_losses).mean()


class AudioLoss(nn.Module):
    """Balanced waveform L1 + multi-resolution magnitude & complex STFT loss."""

    def __init__(
        self,
        l1_weight: float = 15.0,
        stft_weight: float = 1.0,
        complex_weight: float = 10.0,
        fft_sizes: tuple[int, ...] = (512, 1024, 2048),
    ) -> None:
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.stft_weight = float(stft_weight)
        self.complex_weight = float(complex_weight)
        self.mrstft = MultiResSTFTLoss(fft_sizes)

    def forward(self, pred: Tensor, target: Tensor) -> dict[str, Tensor]:
        l1 = F.l1_loss(pred, target)
        if self.stft_weight > 0.0 or self.complex_weight > 0.0:
            mr_stft, complex_stft = self.mrstft(pred, target)
            total = (
                self.l1_weight * l1
                + self.stft_weight * mr_stft
                + self.complex_weight * complex_stft
            )
        else:
            mr_stft = torch.zeros((), device=pred.device, dtype=pred.dtype)
            complex_stft = torch.zeros((), device=pred.device, dtype=pred.dtype)
            total = self.l1_weight * l1
        return {
            "loss": total,
            "l1": l1.detach(),
            "mr_stft": mr_stft.detach(),
            "complex_stft": complex_stft.detach(),
        }
