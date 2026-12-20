from __future__ import annotations

import functools
import os
import tempfile
import wave
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch

from vocal_de_effecter.audio import Audio, Audios

SHOW_AUDIO_ENV = "SHOW_AUDIO"

# (kind, attribute on Audios)
_KINDS = (("dry", "dry"), ("wet", "wet"), ("reconstructed", "reconstructed"))


def _display_enabled() -> bool:
    return os.environ.get(SHOW_AUDIO_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _hz_to_mel(freq: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(freq) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


@functools.lru_cache(maxsize=16)
def _mel_filterbank(
    sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float
) -> tuple[torch.Tensor, np.ndarray]:
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    mel_points = np.linspace(float(_hz_to_mel(fmin)), float(_hz_to_mel(fmax)), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    filters = np.zeros((n_mels, freqs.size), dtype=np.float32)
    for i in range(n_mels):
        lower, center, upper = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        rising = (freqs - lower) / max(center - lower, 1e-12)
        falling = (upper - freqs) / max(upper - center, 1e-12)
        filters[i] = np.maximum(0.0, np.minimum(rising, falling))
        # Slaney-style area normalisation so each mel band has comparable energy.
        filters[i] *= 2.0 / max(upper - lower, 1e-12)

    centers = hz_points[1:-1]
    return torch.from_numpy(filters), centers


def log_mel_spectrogram(
    audio: Audio,
    *,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(db, mel_center_freqs_hz)``; ``db`` has shape ``(n_mels, frames)``."""
    fmax = min(fmax if fmax is not None else audio.sr / 2.0, audio.sr / 2.0)
    x = audio.mono.detach().to(device="cpu", dtype=torch.float32)
    window = torch.hann_window(n_fft)
    stft = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        return_complex=True,
    )
    power = stft.abs().pow(2)  # (freq, frames)
    filters, centers = _mel_filterbank(int(audio.sr), n_fft, n_mels, fmin, float(fmax))
    mel = filters @ power
    db = 10.0 * torch.log10(mel.clamp_min(1e-10))
    return db.numpy(), centers


def _write_wav(path: str, audio: Audio, max_seconds: float | None = None) -> None:
    data = audio.data.detach().cpu().float()
    if data.ndim == 1:
        data = data[None]
    if max_seconds is not None:
        data = data[:, : int(max_seconds * audio.sr)]
    # (C, T) -> (T, C) interleaved int16 PCM.
    pcm = (data.clamp(-1.0, 1.0).T * 32767.0).round().to(torch.int16).contiguous().numpy()
    with wave.open(path, "wb") as w:
        w.setnchannels(data.shape[0])
        w.setsampwidth(2)
        w.setframerate(audio.sr)
        w.writeframes(pcm.tobytes())


def _show_players(audios: list[Audios], labels: list[str]) -> None:
    try:
        from IPython import get_ipython
        from IPython.display import Audio as IPyAudio
        from IPython.display import HTML, display
    except ImportError:
        return
    if get_ipython() is None:
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        for item, label in zip(audios, labels):
            for kind, attr in _KINDS:
                audio = getattr(item, attr)
                if audio is None:
                    continue
                path = os.path.join(tmpdir, f"{label}_{kind}.wav")
                _write_wav(path, audio)
                display(HTML(f"<b>{label} · {kind}</b>"))
                # filename + embed=True base64-encodes the wav into the notebook output.
                display(IPyAudio(filename=path, embed=True))


def show_audios(
    *audios: Audios,
    metrics: Mapping[str, Callable[[Audios], Any]] | None = None,
    play: bool = True,
) -> dict[str, dict[str, Any]]:
    """Plot log-mel spectrograms (and play audio in Jupyter) for dry/wet/reconstructed pairs.

    Display is a no-op unless ``SHOW_AUDIO=1`` is set in the environment. Metrics are still
    computed and returned, keyed by item label, so they can be logged without a GUI.

    ``metrics`` maps a metric name to a callable taking the ``Audios`` item and returning a
    number or string; metrics are only evaluated for items with a ``reconstructed`` audio.
    """
    audios = tuple(audios)
    if not audios:
        return {}

    labels = [
        f"[{i}] {a.name}" if a.name and len(audios) > 1 else (a.name or f"[{i}]")
        for i, a in enumerate(audios)
    ]

    results: dict[str, dict[str, Any]] = {}
    for label, item in zip(labels, audios):
        item_metrics: dict[str, Any] = {}
        if item.reconstructed is not None and metrics:
            for name, fn in metrics.items():
                item_metrics[name] = fn(item)
        results[label] = item_metrics

    if not _display_enabled():
        return results

    import matplotlib.pyplot as plt

    has_reconstructed = any(a.reconstructed is not None for a in audios)
    kinds = [(k, attr) for k, attr in _KINDS if k != "reconstructed" or has_reconstructed]

    # Compute all spectrograms first so every subplot shares one colour scale.
    spectrograms: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, int]] = {}
    all_db: list[np.ndarray] = []
    for i, item in enumerate(audios):
        for kind, attr in kinds:
            audio = getattr(item, attr)
            if audio is None:
                continue
            db, centers = log_mel_spectrogram(audio)
            spectrograms[(i, kind)] = (db, centers, audio.sr)
            all_db.append(db.ravel())
    if all_db:
        global_max = float(max(arr.max() for arr in all_db))
        vmax = global_max
        vmin = global_max - 80.0
    else:
        vmin, vmax = -80.0, 0.0

    n_rows, n_cols = len(audios), len(kinds)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.6 * n_cols, 2.3 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    hop_length = 512
    image = None
    for i, (item, label) in enumerate(zip(audios, labels)):
        metric_text = ""
        if results[label]:
            metric_text = " | ".join(f"{k}: {v:.4g}" if isinstance(v, (int, float)) else f"{k}: {v}" for k, v in results[label].items())
        for j, (kind, _attr) in enumerate(kinds):
            ax = axes[i, j]
            if (i, kind) not in spectrograms:
                ax.axis("off")
                ax.text(0.5, 0.5, "no reconstructed", ha="center", va="center", color="gray", transform=ax.transAxes)
                ax.set_title(f"{label} · {kind}", loc="left")
                continue
            db, centers, sr = spectrograms[(i, kind)]
            duration = db.shape[1] * hop_length / sr
            ax.imshow(
                db,
                origin="lower",
                aspect="auto",
                cmap="magma",
                vmin=vmin,
                vmax=vmax,
                extent=(0.0, duration, 0.0, centers.size),
            )
            image = ax.images[-1]
            title = f"{label} · {kind}"
            if j == 0 and metric_text:
                title += f"\n{metric_text}"
            ax.set_title(title, loc="left", fontsize=9)
            ax.set_xlabel("time (s)")
            ax.set_ylabel("mel bin")
            # A few frequency ticks in Hz, placed at the nearest mel bin.
            max_hz = sr / 2.0
            hz_ticks = [f for f in (100, 250, 500, 1000, 2000, 4000, 8000, 16000) if f < max_hz]
            tick_pos = [int(np.argmin(np.abs(centers - f))) for f in hz_ticks]
            ax.set_yticks(tick_pos, [f"{f}" if f < 1000 else f"{f // 1000}k" for f in hz_ticks], fontsize=7)

    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="dB")

    plt.show()

    if play:
        _show_players(list(audios), labels)

    return results
