"""On-the-fly paired (wet, dry) dataset for dry singing corpora such as VocalSet."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pedalboard.io import AudioFile
from torch.utils.data import Dataset

from vocal_de_effecter.audio import Audio
from vocal_de_effecter.recipes import DEFAULT_CATEGORY_WEIGHTS
from vocal_de_effecter.wet import get_store, wet

# Official VocalSet test singers, plus two held-out validation singers.
DEFAULT_TEST_SINGERS = ("female2", "female8", "male3", "male5", "male10")
DEFAULT_VAL_SINGERS = ("female6", "male11")


def _make_rng(seed: int, *parts: int) -> random.Random:
    key = ":".join(str(p) for p in (seed, *parts)).encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


@dataclass(frozen=True)
class WetConfig:
    min_effects: int = 1
    max_effects: int = 4
    p_identity: float = 0.05
    match_rms: bool = True
    uniform_weights: bool = False
    categories: tuple[str, ...] | None = None
    weights: Mapping[str, float] | None = None

    @classmethod
    def from_dict(cls, config: Mapping | None) -> WetConfig:
        if not config:
            return cls()
        cfg = dict(config)
        if "p_identity" not in cfg and "p_dry" in cfg:
            cfg["p_identity"] = cfg.pop("p_dry")
        if "p_dry" in cfg:
            cfg.pop("p_dry")
        categories = cfg.get("categories")
        if categories is not None:
            cfg["categories"] = tuple(categories)
        weights = cfg.get("weights")
        if weights is not None:
            cfg["weights"] = {str(k): float(v) for k, v in dict(weights).items()}
        return cls(**cfg)

    def resolved_weights(self) -> Mapping[str, float] | None:
        if self.uniform_weights:
            return None
        if self.weights is not None:
            return self.weights
        return DEFAULT_CATEGORY_WEIGHTS


class VocalSetDataset(Dataset):
    """Dry clips from VocalSet, wettened on the fly with random effect chains.

    Returns dicts with ``wet`` and ``dry`` tensors of shape ``(1, num_samples)`` plus the
    source ``path``. Training samples active crops and random chains per ``(seed, epoch, index)``;
    validation/test samples use a fixed active crop and chain per ``(seed, index)`` so metrics
    are comparable across epochs.
    """

    def __init__(
        self,
        root: str | Path,
        singers: Sequence[str],
        *,
        sample_rate: int = 32000,
        crop_seconds: float = 2.0,
        min_crop_rms: float = 0.01,
        crop_attempts: int = 8,
        target_rms: float = 0.08,
        training: bool = True,
        seed: int = 0,
        wet_config: WetConfig | None = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"dataset root not found: {self.root}")
        self.singers = tuple(singers)
        singer_set = set(self.singers)
        self.files = sorted(
            str(path)
            for path in self.root.rglob("*.wav")
            if not path.name.startswith("._")
            and path.relative_to(self.root).parts[0] in singer_set
        )
        if not self.files:
            raise ValueError(f"no .wav files found under {self.root} for singers {self.singers}")
        self.sample_rate = int(sample_rate)
        self.crop_seconds = float(crop_seconds)
        self.num_samples = int(round(self.crop_seconds * self.sample_rate))
        if self.num_samples <= 0:
            raise ValueError(f"invalid crop length: {self.crop_seconds}s at {self.sample_rate}Hz")
        self.min_crop_rms = float(min_crop_rms)
        self.crop_attempts = max(1, int(crop_attempts))
        self.target_rms = float(target_rms)
        self.training = bool(training)
        self.seed = int(seed)
        self.wet_config = wet_config or WetConfig()
        # Shared between the dataset and persistent DataLoader workers, so updating the epoch
        # in the main process propagates without re-spawning workers.
        self._epoch = mp.Value("i", 0, lock=False)
        self._validate_wet_config()

    def _validate_wet_config(self) -> None:
        cfg = self.wet_config
        if not 0.0 <= cfg.p_identity <= 1.0:
            raise ValueError(f"p_identity must be in [0, 1], got {cfg.p_identity}")
        if cfg.min_effects < 1:
            raise ValueError(f"min_effects must be >= 1, got {cfg.min_effects}")
        if cfg.max_effects < cfg.min_effects:
            raise ValueError(
                f"max_effects ({cfg.max_effects}) must be >= min_effects ({cfg.min_effects})"
            )
        store = get_store()
        if cfg.categories is not None:
            unknown = [c for c in cfg.categories if c not in store]
            if unknown:
                raise KeyError(
                    f"unknown wet categories {unknown}; available: {', '.join(sorted(store))}"
                )

    @property
    def epoch(self) -> int:
        return int(self._epoch.value)

    @epoch.setter
    def epoch(self, epoch: int) -> None:
        self._epoch.value = int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.files)

    def _load_crop(self, path: str, rng: random.Random) -> torch.Tensor:
        with AudioFile(path) as file:
            with file.resampled_to(self.sample_rate) as resampled:
                total = int(resampled.frames)
                if total <= self.num_samples:
                    resampled.seek(0)
                    array = np.asarray(resampled.read(total), dtype=np.float32)
                else:
                    best_array: np.ndarray | None = None
                    best_rms = -1.0
                    for _ in range(self.crop_attempts):
                        start = rng.randint(0, total - self.num_samples)
                        resampled.seek(start)
                        candidate = np.asarray(resampled.read(self.num_samples), dtype=np.float32)
                        rms = float(np.sqrt(np.mean(np.square(candidate))))
                        if rms > best_rms:
                            best_rms = rms
                            best_array = candidate
                        if rms >= self.min_crop_rms:
                            break
                    assert best_array is not None
                    array = best_array

        if array.ndim == 1:
            array = array[None, :]
        if array.shape[0] > 1:
            array = array.mean(axis=0, keepdims=True)
        if array.shape[-1] < self.num_samples:
            pad = self.num_samples - array.shape[-1]
            array = np.pad(array, ((0, 0), (0, pad)))
        elif array.shape[-1] > self.num_samples:
            array = array[..., : self.num_samples]
        return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))

    def _normalize_dry(self, dry: torch.Tensor, rng: random.Random) -> torch.Tensor:
        if self.target_rms <= 0.0:
            return dry
        rms = float(dry.pow(2).mean().sqrt().item())
        if rms < 1e-4:
            return dry
        target = self.target_rms * (rng.uniform(0.7, 1.3) if self.training else 1.0)
        scale = target / rms
        peak = float(dry.abs().max().item())
        if peak * scale > 0.95:
            scale = 0.95 / peak
        return dry * scale

    def __getitem__(self, index: int) -> dict:
        path = self.files[index]
        if self.training:
            rng = _make_rng(self.seed, self.epoch, index)
        else:
            rng = _make_rng(self.seed, -1, index)
        dry = self._normalize_dry(self._load_crop(path, rng), rng)

        cfg = self.wet_config
        if self.training and cfg.p_identity > 0.0 and rng.random() < cfg.p_identity:
            wet_tensor = dry.clone()
        else:
            store = get_store()
            if cfg.categories is not None:
                store = {category: store[category] for category in cfg.categories}
            wet_audio = wet(
                Audio(dry.clone(), self.sample_rate),
                min_effects=cfg.min_effects,
                max_effects=cfg.max_effects,
                weights=cfg.resolved_weights(),
                match_rms=cfg.match_rms,
                store=store,
                rng=rng,
            )
            wet_tensor = wet_audio.data

        return {"wet": wet_tensor, "dry": dry, "path": path}


def make_datasets(
    data_cfg: Mapping, *, seed: int = 0
) -> tuple[VocalSetDataset, VocalSetDataset, VocalSetDataset]:
    """Build train/val/test datasets from a config block (singer-disjoint splits)."""
    root = Path(data_cfg["root"])
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root not found: {root}")
    all_singers = sorted(p.name for p in root.iterdir() if p.is_dir())
    if not all_singers:
        raise ValueError(f"no singer directories found under {root}")

    test_singers = list(data_cfg.get("test_singers") or DEFAULT_TEST_SINGERS)
    val_singers = list(data_cfg.get("val_singers") or DEFAULT_VAL_SINGERS)
    train_singers = data_cfg.get("train_singers")
    if train_singers is None:
        train_singers = sorted(set(all_singers) - set(test_singers) - set(val_singers))
    else:
        train_singers = list(train_singers)

    for split_name, singers in (("train", train_singers), ("val", val_singers), ("test", test_singers)):
        missing = sorted(set(singers) - set(all_singers))
        if missing:
            raise ValueError(f"{split_name} singers not found under {root}: {missing}")
    overlaps = []
    if set(train_singers) & set(val_singers):
        overlaps.append("train/val")
    if set(train_singers) & set(test_singers):
        overlaps.append("train/test")
    if set(val_singers) & set(test_singers):
        overlaps.append("val/test")
    if overlaps:
        raise ValueError(f"singer splits overlap: {', '.join(overlaps)}")

    wet_config = WetConfig.from_dict(data_cfg.get("wet"))
    common = dict(
        sample_rate=int(data_cfg.get("sample_rate", 32000)),
        crop_seconds=float(data_cfg.get("crop_seconds", 2.0)),
        min_crop_rms=float(data_cfg.get("min_crop_rms", 0.01)),
        crop_attempts=int(data_cfg.get("crop_attempts", 8)),
        target_rms=float(data_cfg.get("target_rms", 0.08)),
        wet_config=wet_config,
    )
    train_ds = VocalSetDataset(root, train_singers, training=True, seed=seed, **common)
    val_ds = VocalSetDataset(root, val_singers, training=False, seed=seed + 1, **common)
    test_ds = VocalSetDataset(root, test_singers, training=False, seed=seed + 2, **common)
    return train_ds, val_ds, test_ds
