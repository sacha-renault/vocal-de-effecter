"""Generate WAVs, spectrogram PNGs, and a listenable HTML page for a training run.

Usage:
    uv run python scripts/make_preview.py --run runs/stft_unet_v1
"""

from __future__ import annotations

import argparse
import html
import os
import random
import shutil
import wave
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
from pedalboard import (
    Bitcrush,
    Chorus,
    Delay,
    Distortion,
    Gain,
    HighpassFilter,
    LowpassFilter,
    Pedalboard,
    Phaser,
    Reverb,
)

from vocal_de_effecter.audio import Audio
from vocal_de_effecter.config import load_config
from vocal_de_effecter.dataset import make_datasets
from vocal_de_effecter.losses import si_sdr
from vocal_de_effecter.models import build_model
from vocal_de_effecter.wet import wet


def _sdr(audio: torch.Tensor, reference: torch.Tensor) -> float:
    return float(si_sdr(audio[0], reference[0]).item())


def _apply_extreme(
    dry: torch.Tensor,
    sr: int,
    plugin: Pedalboard,
    *,
    seed: int = 0,
) -> torch.Tensor:
    return wet(
        Audio(dry.clone(), sr),
        category="extreme",
        store={"extreme": [plugin]},
        match_rms=True,
        rng=random.Random(seed),
    ).data


def _write_wav(path: Path, tensor: torch.Tensor, sr: int) -> None:
    data = tensor.detach().cpu().float()
    if data.ndim == 1:
        data = data[None]
    pcm = (data.clamp(-1.0, 1.0).T * 32767.0).round().to(torch.int16).contiguous().numpy()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(data.shape[0])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _log_mel(tensor: torch.Tensor, sr: int, n_fft: int = 1024, hop: int = 256, n_mels: int = 128) -> tuple[np.ndarray, np.ndarray]:
    x = tensor.detach().cpu().float()
    if x.ndim == 2:
        x = x.mean(dim=0)
    window = torch.hann_window(n_fft)
    stft = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=window,
        center=True,
        return_complex=True,
    )
    power = stft.abs().pow(2).numpy()

    freq_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, freq_bins)
    mel_points = np.linspace(_hz_to_mel(20.0), _hz_to_mel(sr / 2.0), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    filters = np.zeros((n_mels, freq_bins), dtype=np.float32)
    for i in range(n_mels):
        lower, center, upper = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        rising = (freqs - lower) / max(center - lower, 1e-12)
        falling = (upper - freqs) / max(upper - center, 1e-12)
        filters[i] = np.maximum(0.0, np.minimum(rising, falling)) * 2.0 / max(upper - lower, 1e-12)
    db = 10.0 * np.log10(np.maximum(filters @ power, 1e-10))
    return db, hz_points[1:-1]


def _hz_to_mel(freq: float) -> float:
    return float(2595.0 * np.log10(1.0 + freq / 700.0))


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _plot_samples(path: Path, samples: list[dict], sr: int) -> None:
    import matplotlib.pyplot as plt

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 3, figsize=(3.6 * 3, 2.2 * n_rows), squeeze=False, constrained_layout=True)
    dbs = []
    specs = []
    for s in samples:
        row = []
        for kind in ("dry", "wet", "pred"):
            db, centers = _log_mel(s[kind], sr)
            row.append((kind, db, centers))
            dbs.append(db.ravel())
        specs.append((s, row))
    global_max = float(max(a.max() for a in dbs))
    vmin, vmax = global_max - 80.0, global_max
    hop = 256
    image = None
    for i, (s, row) in enumerate(specs):
        for j, (kind, db, centers) in enumerate(row):
            ax = axes[i, j]
            duration = db.shape[1] * hop / sr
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
            title = f"{s['name']} · {kind}"
            if j == 0:
                title += f"\nwet {s['wet_sdr']:+.2f} dB | pred {s['pred_sdr']:+.2f} dB | gain {s['gain']:+.2f} dB"
            ax.set_title(title, loc="left", fontsize=8)
            ax.set_xlabel("time (s)", fontsize=8)
            ax.set_ylabel("mel bin", fontsize=8)
            hz_ticks = [f for f in (100, 250, 500, 1000, 2000, 4000, 8000, 16000) if f < sr / 2.0]
            tick_pos = [int(np.argmin(np.abs(centers - f))) for f in hz_ticks]
            ax.set_yticks(tick_pos, [f"{f}" if f < 1000 else f"{f // 1000}k" for f in hz_ticks], fontsize=7)
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="dB")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def _write_html(preview: Path, groups: dict[str, list[dict]], title: str) -> None:
    sections = []
    for group_name, samples in groups.items():
        cards = []
        for s in samples:
            rows = []
            for kind, suffix in (("dry", "dry"), ("wet", "wet"), ("pred", "pred")):
                rows.append(
                    f'<div class="row"><span class="label">{kind}</span>'
                    f'<audio controls preload="none" src="{html.escape(s["name"])}_{suffix}.wav"></audio></div>'
                )
            cards.append(
                f'<section><h3>{html.escape(s["name"])}</h3>'
                f'<p class="metrics">wet SI-SDR {s["wet_sdr"]:+.2f} dB &nbsp;|&nbsp; '
                f'pred SI-SDR {s["pred_sdr"]:+.2f} dB &nbsp;|&nbsp; '
                f'<b>gain {s["gain"]:+.2f} dB</b></p>'
                f'{"".join(rows)}</section>'
            )
        sections.append(
            f'<h2>{html.escape(group_name)}</h2><div class="cards">{"".join(cards)}</div>'
        )
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>vocal-de-effecter preview</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#16161a; color:#eee; max-width:1100px; margin:2rem auto; padding:0 1rem; }}
h1 {{ margin-bottom:.2rem; }} .sub {{ color:#aaa; margin-top:.2rem; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:1rem; }}
section {{ background:#222228; border-radius:12px; padding:.9rem 1.1rem; }}
h2 {{ margin-top:2rem; }} h3 {{ margin:.1rem 0 .3rem; font-size:.95rem; font-weight:600; }}
.metrics {{ color:#bbb; font-size:.82rem; margin:.1rem 0 .7rem; }}
.row {{ display:flex; align-items:center; gap:1rem; margin:.4rem 0; }}
.label {{ width:3.5rem; text-transform:uppercase; font-size:.75rem; color:#bbb; }}
audio {{ flex:1; }}
</style></head><body>
<h1>vocal-de-effecter — {html.escape(title)}</h1>
<p class="sub">dry vs wet vs model reconstruction. SI-SDR is phase-sensitive; judge phaser/flanger by ear too.</p>
{"".join(sections)}
</body></html>"""
    (preview / "listen.html").write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/stft_unet_v1")
    args = parser.parse_args()
    run_dir = Path(args.run)
    preview = run_dir / "preview"
    if preview.exists():
        shutil.rmtree(preview)
    preview.mkdir(parents=True)

    cfg = load_config(run_dir / "config.yaml")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch")
    model = build_model(ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"best.pt epoch={epoch} device={device}")

    _, _, test_ds = make_datasets(cfg["data"], seed=cfg["run"]["seed"])
    sr = test_ds.sample_rate

    examples: list[dict] = []

    # 1) Standard fixed test-split samples (random training distribution chains).
    standard_indices = [0, 137, 250, 411, 688, 800]
    seen = set()
    for idx in standard_indices:
        idx = min(idx, len(test_ds) - 1)
        if idx in seen:
            continue
        seen.add(idx)
        item = test_ds[idx]
        name = f"test_{idx:03d}_{Path(item['path']).stem}"
        examples.append({"group": "Standard test samples (random chains)", "name": name, "dry": item["dry"], "wet": item["wet"]})

    # 2) Extreme / out-of-distribution chains on two dry test crops.
    dry_a = test_ds[min(411, len(test_ds) - 1)]["dry"]
    dry_b = test_ds[min(137, len(test_ds) - 1)]["dry"]
    extremes = [
        ("extreme_01_hall_reverb", dry_a, Pedalboard([Reverb(room_size=0.98, damping=0.1, wet_level=0.85, dry_level=0.35)])),
        ("extreme_02_long_feedback_delay", dry_a, Pedalboard([Delay(delay_seconds=0.33, feedback=0.72, mix=0.55)])),
        ("extreme_03_heavy_flanger", dry_b, Pedalboard([Chorus(rate_hz=0.45, depth=0.85, centre_delay_ms=1.5, feedback=0.78, mix=0.7)])),
        ("extreme_04_deep_phaser", dry_b, Pedalboard([Phaser(rate_hz=0.35, depth=0.95, centre_frequency_hz=700.0, feedback=0.75, mix=0.8)])),
        ("extreme_05_heavy_distortion", dry_a, Pedalboard([HighpassFilter(80.0), Distortion(drive_db=32.0), LowpassFilter(4500.0), Gain(-18.0)])),
        ("extreme_06_bitcrush_lofi", dry_b, Pedalboard([Bitcrush(bit_depth=3.0), LowpassFilter(5000.0)])),
        (
            "extreme_07_megachain",
            dry_a,
            Pedalboard(
                [
                    Reverb(room_size=0.8, damping=0.3, wet_level=0.5, dry_level=0.5),
                    Chorus(rate_hz=0.8, depth=0.5, mix=0.4),
                    Distortion(drive_db=15.0),
                    Delay(delay_seconds=0.25, feedback=0.4, mix=0.4),
                    Reverb(room_size=0.9, damping=0.2, wet_level=0.4, dry_level=0.6),
                ]
            ),
        ),
    ]
    for i, (name, dry, plugin) in enumerate(extremes):
        wet_t = _apply_extreme(dry, sr, plugin, seed=i)
        examples.append({"group": "Extreme / out-of-distribution chains", "name": name, "dry": dry, "wet": wet_t})

    # Run model, compute metrics, save WAVs.
    grouped: dict[str, list[dict]] = {}
    with torch.no_grad():
        for ex in examples:
            wet_t = ex["wet"]
            pred = model(wet_t[None].to(device))[0].detach().cpu()
            ex["pred"] = pred
            ex["wet_sdr"] = _sdr(wet_t, ex["dry"])
            ex["pred_sdr"] = _sdr(pred, ex["dry"])
            ex["gain"] = ex["pred_sdr"] - ex["wet_sdr"]
            name = ex["name"]
            _write_wav(preview / f"{name}_dry.wav", ex["dry"], sr)
            _write_wav(preview / f"{name}_wet.wav", ex["wet"], sr)
            _write_wav(preview / f"{name}_pred.wav", pred, sr)
            grouped.setdefault(ex["group"], []).append(ex)

    # Save spectrogram figures (also to assets/ so the run note can embed them).
    assets = run_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for gi, samples in enumerate(grouped.values()):
        fig_name = "standard_mel.png" if gi == 0 else "extreme_mel.png"
        _plot_samples(preview / fig_name, samples, sr)
        shutil.copy2(preview / fig_name, assets / fig_name)

    _write_html(preview, grouped, f"best.pt epoch {epoch}")

    for group, samples in grouped.items():
        gains = sorted(s["gain"] for s in samples)
        print(f"{group}: n={len(samples)} median_gain={gains[len(gains)//2]:+.2f} dB")
        for s in samples:
            print(f"  {s['name']:38s} wet={s['wet_sdr']:+6.2f} pred={s['pred_sdr']:+6.2f} gain={s['gain']:+5.2f} dB")
    print("preview written to", preview)


if __name__ == "__main__":
    main()
