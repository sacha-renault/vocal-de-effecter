# vocal-de-effecter

Turn a wet vocal into a dry vocal.

Most audio restoration models remove noise or add effects. This project targets the opposite direction of typical vocal processing: given a vocal recording that has been processed with effects (reverb, delay, chorus, saturation, compression, filters, etc.), recover the clean, unprocessed dry voice.

## Goal

Real vocal tracks are rarely a single effect. A wet vocal is usually the result of a chain of several effects, sometimes with multiple instances of the same effect (`short reverb -> distortion -> long reverb`).

The project trains a supervised model on aligned `(wet, dry)` pairs:

- Dry vocals come from dry singing datasets (VocalSet).
- Wet vocals are generated on the fly from the dry audio using random effect chains.
- The model learns to invert the effects and reconstruct the dry vocal.

Wet audio generation is built on [pedalboard](https://github.com/spotify/pedalboard), so the effect store can mix built-in effects with local VST3/AU plugins. Machine-specific plugins live in a git-ignored `plugins.py`; `plugins.py.example` documents the format.

## Current approach

- **Model**: fully convolutional complex-STFT 2D U-Net (`stft_unet`), with any-length input support.
- **Data**: singer-disjoint train/validation/test splits, active 2s crops, on-the-fly multi-effect wetting with realistic category weights and RMS matching.
- **Loss**: waveform L1, multi-resolution STFT magnitude loss, and phase-aware complex STFT loss.
- **Metrics**: SI-SDR (mean/median and gain over the wet baseline), plus spectral losses.
- **Infrastructure**: plain PyTorch training loop on MPS/CUDA/CPU, configurable via YAML, TensorBoard logging, resumable checkpoints, `tqdm` progress bars, and a preview generator (`scripts/make_preview.py`) producing WAVs, spectrogram PNGs, and a listenable HTML page.

This is an early research prototype. Architectures, effect chains, and evaluation will evolve.

## Quick start

```bash
uv sync
cp src/vocal_de_effecter/plugins.py.example src/vocal_de_effecter/plugins.py  # optional local store
uv run train --config configs/train.yaml
```

Useful commands:

```bash
# quick run
uv run train --config configs/train.yaml --set train.epochs=2

# generate WAVs, spectrogram PNGs, and a listenable HTML page for a run
uv run python scripts/make_preview.py --run runs/stft_unet_v1
```

Runs write to `runs/<name>/` (checkpoints, TensorBoard logs, metrics, previews). Run artifacts, datasets, and local plugin configuration are not tracked in git.
