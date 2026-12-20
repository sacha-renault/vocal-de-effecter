# stft_unet_v1

First trained baseline for wet-to-dry vocal de-effecting: a fully convolutional 2D U-Net over the complex STFT. Trained on VocalSet with on-the-fly synthetic effect chains. This is an early research baseline, not a final or SOTA system.

## Folder contents

| File | Description |
|---|---|
| `best.pt` | Best training checkpoint (epoch 28; weights, config, optimizer state), 108 MB |
| `last.pt` | Final-epoch training checkpoint, 108 MB |
| `config.yaml` | Full training config |
| `metrics.jsonl` | Complete train/val/test metric history |
| `best_test_metrics.json` | Full test-split metrics for `best.pt` |
| `assets/training_curves.png` | Validation SI-SDR, gain, loss curves |
| `assets/standard_mel.png` | Test sample spectrograms (dry / wet / predicted) |
| `assets/extreme_mel.png` | Out-of-distribution extreme chain spectrograms |
| `preview/listen.html` | Browser page with dry/wet/predicted audio players and WAVs |

Open `preview/listen.html` in a browser to listen. Run artifacts (checkpoints, logs, WAVs, preview, TensorBoard) are git-ignored; `note.md` and its `assets/` images are trackable.

## Model

- **Name**: `stft_unet` (registered in `src/vocal_de_effecter/models/stft_unet.py`)
- **Parameters**: 8.99M
- **Input / output**: `(B, 1, T)` waveform at 32 kHz, arbitrary length `T`; output same shape and length
- **Architecture**: normalized complex STFT (`n_fft=1024`, `hop_length=256`), 2D U-Net (`base_channels=32`, `channel_mults=[1, 2, 4, 6, 8]`) with dilated bottleneck blocks, per-audio RMS normalization, predicts bounded complex mask (`mask_scale=2.0`) + complex residual, iSTFT reconstruction. Output head is zero-initialized so step 0 reconstructs the wet input exactly.
- **Residual path**: starts from exact copy of wet input; learns corrections.

Load it with:

```python
import torch
from vocal_de_effecter.models import build_model

ckpt = torch.load("runs/stft_unet_v1/best.pt", map_location="cpu", weights_only=False)
model = build_model(ckpt["model_cfg"])
model.load_state_dict(ckpt["model"])
model.eval()
```

## Data and wetting

- **Dataset**: VocalSet (`dataset/VocalSet/FULL`), 44.1 kHz mono resampled to 32 kHz.
- **Splits** (singer-disjoint):
  - Train: 13 singers, 2330 files
  - Validation: `female6`, `male11`, 369 files
  - Test: official test singers `female2`, `female8`, `male3`, `male5`, `male10`, 914 files
- **Crops**: random 2.0 s active crops; target dry RMS normalized to ~0.08; validation/test use fixed crops and chains per sample.
- **Wetting**: built-in pedalboard store categories with weighted random chains of 1–4 effects (`reverb`, `delay`, `chorus`, `flanger`, `phaser`, `distortion`, `saturation`, `bitcrush`, `filter`, `compressor`), RMS matched to the dry input; 5% identity examples during training; pitch shift excluded.
- **Loss**: `15 * waveform L1 + 1 * multi-resolution STFT magnitude (512/1024/2048) + 10 * compressed complex STFT L1`.
- **Optimizer**: AdamW, lr `3e-4`, weight decay `0.01`, gradient clip `1.0`, cosine schedule with 150 warmup steps, min lr ratio `0.05`.
- **Runtime**: 30 epochs, 8760 steps, batch size 8, ~2.75 h on Apple Silicon MPS.

## Results

Best checkpoint: epoch 28 (step 8468). Validation was selected on SI-SDR; epochs 27–29 are effectively tied (median SI-SDR gain plateaued at +2.8 dB).

### Validation (369 files, fixed wet chains)

| Metric | Wet baseline | Model (epoch 28) |
|---|---|---|
| Mean SI-SDR (dB) | 6.70 | 9.84 |
| Median SI-SDR (dB) | 4.83 | 9.32 |
| Mean per-clip SI-SDR gain (dB) | — | +3.14 |
| Median per-clip SI-SDR gain (dB) | — | +2.82 |
| Loss | ~1.28* | 0.932 |
| L1 | ~0.031* | 0.0220 |
| MR-STFT | ~0.449* | 0.3165 |
| Complex STFT | ~0.037* | 0.0286 |

\* Approximate wet-baseline values measured with the current loss weights; loss weights changed during the run setup, so comparison is directional.

### Test (914 files, unseen singers, `best.pt`)

| Metric | Wet baseline | Model (epoch 28) |
|---|---|---|
| Mean SI-SDR (dB) | 5.42 | 8.29 |
| Median SI-SDR (dB) | 3.88 | 7.92 |
| Mean per-clip SI-SDR gain (dB) | — | +2.87 |
| Median per-clip SI-SDR gain (dB) | — | +2.68 |
| Loss | — | 0.991 |
| L1 | — | 0.0240 |
| MR-STFT | — | 0.3392 |
| Complex STFT | — | 0.0292 |

### Preview subset

Selected 6 standard test clips (preview page): median SI-SDR gain **+6.02 dB**.

Extreme / out-of-distribution probes (not trained on such strong settings):

| Chain | Wet SI-SDR (dB) | Pred SI-SDR (dB) | Gain (dB) |
|---|---|---|---|
| Hall reverb (drowned) | -10.01 | -8.61 | +1.40 |
| Long feedback delay | -3.89 | -6.14 | -2.25 |
| Heavy flanger | -11.08 | -14.15 | -3.07 |
| Deep phaser | -10.25 | -8.71 | +1.54 |
| Heavy distortion | +3.69 | +4.76 | +1.07 |
| 3-bit bitcrush | +7.33 | +7.85 | +0.52 |
| 5-effect megachain | -9.10 | -6.31 | +2.79 |

SI-SDR is phase-sensitive and waveform-level; it systematically under-credits improvements on phaser/flanger and other phase-heavy effects. Listen to the preview to judge those.

![Training curves](assets/training_curves.png)

![Standard test samples](assets/standard_mel.png)

![Extreme chains](assets/extreme_mel.png)

## Reproduce

```bash
uv run train --config configs/train.yaml
uv run python scripts/make_preview.py --run runs/stft_unet_v1
```

## Limitations / next steps

- Vanilla 2D STFT U-Net baseline; SOTA music/voice restoration uses band-split transformers (BS-RoFormer/Mel-RoFormer/SubRoformer), multi-stage pipelines, and/or hybrid discriminative + generative models.
- Training only covers built-in pedalboard effects and synthetic chains (no third-party VSTs, no pitch shift); extreme out-of-distribution chains remain hard.
- Only ~8.8 h of dry VocalSet data used; MADVSD (~670 h) is the obvious next data lever.
- Evaluation relies on SI-SDR and spectral losses; adding mel-SNR, FAD/perceptual metrics, and better listening tests is needed.
- Deterministic regression may over-smooth hard effects; latent VAE + flow matching / bridge models are the main candidate for a generative upgrade after the deterministic baseline.
