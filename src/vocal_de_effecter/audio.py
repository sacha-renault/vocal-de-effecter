from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class Audio:
    """Audio waveform as a float tensor, mono ``(T,)`` or channels-first ``(C, T)``."""

    data: torch.Tensor
    sr: int

    def __post_init__(self) -> None:
        if not isinstance(self.data, torch.Tensor):
            self.data = torch.as_tensor(self.data)
        if self.data.ndim not in (1, 2):
            raise ValueError(f"expected 1D or 2D audio tensor, got shape {tuple(self.data.shape)}")
        if self.sr <= 0:
            raise ValueError(f"sample rate must be positive, got {self.sr}")

    @property
    def num_channels(self) -> int:
        return 1 if self.data.ndim == 1 else self.data.shape[0]

    @property
    def num_samples(self) -> int:
        return self.data.shape[-1]

    @property
    def duration(self) -> float:
        return self.num_samples / self.sr

    @property
    def mono(self) -> torch.Tensor:
        if self.data.ndim == 1:
            return self.data
        return self.data.mean(dim=0)

    @classmethod
    def from_file(cls, path: str | Path) -> Audio:
        from pedalboard.io import AudioFile

        with AudioFile(str(path)) as f:
            return cls(torch.from_numpy(f.read(f.frames)), sr=f.samplerate)

    def to(self, device: torch.device | str) -> Audio:
        return Audio(self.data.to(device), self.sr)


@dataclass
class Audios:
    """A dry/wet pair, optionally with the model's reconstruction of the dry signal."""

    dry: Audio
    wet: Audio
    reconstructed: Audio | None = None
    name: str | None = None
