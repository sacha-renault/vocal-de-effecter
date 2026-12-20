"""Generic training / validation / test loop for wet -> dry vocal de-effecting."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from vocal_de_effecter.audio import Audio, Audios
from vocal_de_effecter.config import apply_overrides, load_config
from vocal_de_effecter.dataset import VocalSetDataset, make_datasets
from vocal_de_effecter.losses import AudioLoss, si_sdr
from vocal_de_effecter.models import build_model
from vocal_de_effecter.show import show_audios


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    name = (name or "auto").lower()
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return device


def _mono(x: torch.Tensor) -> torch.Tensor:
    return x[:, 0] if x.ndim == 3 else x


def _make_loader(
    dataset: VocalSetDataset,
    batch_size: int,
    num_workers: int,
    *,
    shuffle: bool,
    seed: int | None = None,
) -> DataLoader:
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": False,
        "drop_last": False,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
    if shuffle and seed is not None:
        kwargs["generator"] = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, **kwargs)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: AudioLoss,
    device: torch.device,
    *,
    limit_batches: int | None = None,
    progress_desc: str | None = None,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {
        "loss": 0.0,
        "l1": 0.0,
        "mr_stft": 0.0,
        "complex_stft": 0.0,
    }
    pred_sdrs: list[torch.Tensor] = []
    wet_sdrs: list[torch.Tensor] = []
    count = 0
    total_batches = len(loader)
    if limit_batches is not None:
        total_batches = min(total_batches, int(limit_batches))
    batches = enumerate(loader)
    if progress_desc:
        batches = tqdm(
            batches, total=total_batches, desc=progress_desc, leave=False, dynamic_ncols=True
        )
    for batch_idx, batch in batches:
        if limit_batches is not None and batch_idx >= limit_batches:
            break
        wet = batch["wet"].to(device)
        dry = batch["dry"].to(device)
        pred = model(wet)
        losses = loss_fn(pred, dry)
        batch_size = dry.shape[0]
        totals["loss"] += float(losses["loss"].item()) * batch_size
        totals["l1"] += float(losses["l1"].item()) * batch_size
        totals["mr_stft"] += float(losses["mr_stft"].item()) * batch_size
        totals["complex_stft"] += float(losses["complex_stft"].item()) * batch_size
        pred_sdrs.append(si_sdr(_mono(pred), _mono(dry)).detach().cpu())
        wet_sdrs.append(si_sdr(_mono(wet), _mono(dry)).detach().cpu())
        count += batch_size
    if count == 0:
        return {}

    pred_all = torch.cat(pred_sdrs)
    wet_all = torch.cat(wet_sdrs)
    gain_all = pred_all - wet_all
    return {
        "loss": totals["loss"] / count,
        "l1": totals["l1"] / count,
        "mr_stft": totals["mr_stft"] / count,
        "complex_stft": totals["complex_stft"] / count,
        "si_sdr": float(pred_all.mean().item()),
        "si_sdr_med": float(pred_all.median().item()),
        "wet_si_sdr": float(wet_all.mean().item()),
        "wet_si_sdr_med": float(wet_all.median().item()),
        "si_sdr_gain": float(gain_all.mean().item()),
        "si_sdr_gain_med": float(gain_all.median().item()),
    }


@torch.no_grad()
def show_dataset_samples(
    model: torch.nn.Module,
    dataset: VocalSetDataset,
    *,
    count: int,
    device: torch.device,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    if count <= 0 or len(dataset) == 0:
        return {}
    model.eval()
    n = min(int(count), len(dataset))
    indices = sorted(random.Random(seed).sample(range(len(dataset)), n))
    items = []
    for idx in indices:
        item = dataset[idx]
        wet_tensor = item["wet"][None].to(device)
        pred = model(wet_tensor)[0].detach().cpu()
        items.append(
            Audios(
                dry=Audio(item["dry"], dataset.sample_rate),
                wet=Audio(item["wet"], dataset.sample_rate),
                reconstructed=Audio(pred, dataset.sample_rate),
                name=Path(item["path"]).stem,
            )
        )

    def _metric(a: Audios, attr: str) -> float:
        audio = getattr(a, attr)
        return float(si_sdr(audio.mono[None], a.dry.mono[None])[0].item())

    return show_audios(
        *items,
        metrics={
            "wet SI-SDR (dB)": lambda a: _metric(a, "wet"),
            "SI-SDR (dB)": lambda a: _metric(a, "reconstructed"),
        },
    )


def _save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    config: dict[str, Any],
    epoch: int,
    global_step: int,
    best_val_score: float,
) -> None:
    payload = {
        "model": model.state_dict(),
        "model_cfg": config["model"],
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "config": config,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_score": float(best_val_score),
    }
    torch.save(payload, path)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _format_metrics(metrics: dict[str, float]) -> str:
    return " ".join(f"{k}={v:.4f}" for k, v in metrics.items())


def train(config: dict[str, Any], *, resume: str | None = None) -> dict[str, Any]:
    seed = int(config["run"].get("seed", 42))
    seed_everything(seed)
    device = resolve_device(config["run"].get("device", "auto"))
    if device.type == "mps":
        print(f"Using device: {device} (MPS)")

    run_dir = Path(config["run"].get("dir", "runs")) / str(config["run"].get("name", "run"))
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    metrics_path = run_dir / "metrics.jsonl"
    writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))

    data_cfg = config["data"]
    train_ds, val_ds, test_ds = make_datasets(data_cfg, seed=seed)
    batch_size = int(data_cfg.get("batch_size", 8))
    num_workers = int(data_cfg.get("num_workers", 0))
    train_loader = _make_loader(train_ds, batch_size, num_workers, shuffle=True, seed=seed)
    val_loader = _make_loader(val_ds, batch_size, num_workers, shuffle=False)
    test_loader = _make_loader(test_ds, batch_size, num_workers, shuffle=False)
    print(
        f"Dataset: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
        f"files | crop={train_ds.crop_seconds}s @ {train_ds.sample_rate}Hz"
    )

    model = build_model(config["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {config['model']['name']} ({n_params / 1e6:.2f}M params)")

    loss_cfg = config.get("loss", {})
    loss_fn = AudioLoss(
        l1_weight=float(loss_cfg.get("l1_weight", 15.0)),
        stft_weight=float(loss_cfg.get("stft_weight", 1.0)),
        complex_weight=float(loss_cfg.get("complex_weight", 10.0)),
        fft_sizes=tuple(int(n) for n in loss_cfg.get("fft_sizes", (512, 1024, 2048))),
    )

    train_cfg = config["train"]
    epochs = int(train_cfg.get("epochs", 10))
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    log_every = int(train_cfg.get("log_every", 20))
    val_every = int(train_cfg.get("val_every", 1))
    sample_every = int(train_cfg.get("sample_every", 0))
    n_show_samples = int(train_cfg.get("n_show_samples", 4))
    limit_train = train_cfg.get("limit_train_batches")
    limit_val = train_cfg.get("limit_val_batches")
    limit_test = train_cfg.get("limit_test_batches")
    patience = int(train_cfg.get("early_stopping_patience", 0))
    max_steps = train_cfg.get("max_steps")

    steps_per_epoch = len(train_loader)
    if limit_train is not None:
        steps_per_epoch = min(steps_per_epoch, int(limit_train))
    if steps_per_epoch <= 0:
        raise ValueError("train loader has zero steps (check batch_size/limit_train_batches)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = steps_per_epoch * epochs
    scheduler_type = str(train_cfg.get("scheduler", "cosine")).lower()
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    if scheduler_type == "cosine":
        warmup_steps = int(train_cfg.get("warmup_steps", 0))
        min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.05))

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / warmup_steps
            if total_steps <= warmup_steps:
                return 1.0
            progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
            return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
                1.0 + math.cos(math.pi * progress)
            )

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    elif scheduler_type not in ("none", "constant", ""):
        raise ValueError(f"unknown scheduler {scheduler_type!r}")

    start_epoch = 0
    global_step = 0
    best_val_score = float("-inf")
    epochs_without_improvement = 0
    if resume:
        ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_val_score = float(
            ckpt.get("best_val_score", ckpt.get("best_val_si_sdr", float("-inf")))
        )
        print(f"Resumed from {resume} at epoch {start_epoch} (step {global_step})")

    stop_training = False
    for epoch in range(start_epoch, epochs):
        train_ds.set_epoch(epoch)
        model.train()
        t0 = time.time()
        running = {"loss": 0.0, "l1": 0.0, "mr_stft": 0.0, "complex_stft": 0.0}
        seen = 0
        progress = tqdm(
            enumerate(train_loader),
            total=steps_per_epoch,
            desc=f"train {epoch + 1}/{epochs}",
            leave=False,
            dynamic_ncols=True,
        )
        for batch_idx, batch in progress:
            if limit_train is not None and batch_idx >= int(limit_train):
                break
            wet = batch["wet"].to(device)
            dry = batch["dry"].to(device)
            pred = model(wet)
            losses = loss_fn(pred, dry)
            loss = losses["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            global_step += 1
            batch_size_actual = dry.shape[0]
            seen += batch_size_actual
            for key in running:
                running[key] += float(losses[key].item()) * batch_size_actual
            avg = {key: value / seen for key, value in running.items()}
            lr_now = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0
            samples_per_s = seen / max(elapsed, 1e-6)
            progress.set_postfix(
                loss=f"{avg['loss']:.3f}",
                l1=f"{avg['l1']:.3f}",
                stft=f"{avg['mr_stft']:.2f}",
                cplx=f"{avg['complex_stft']:.2f}",
                lr=f"{lr_now:.1e}",
                sps=f"{samples_per_s:.0f}",
            )
            if log_every > 0 and global_step % log_every == 0:
                tqdm.write(
                    f"epoch {epoch} step {global_step} "
                    f"({batch_idx + 1}/{steps_per_epoch}) "
                    f"loss={avg['loss']:.4f} l1={avg['l1']:.4f} "
                    f"stft={avg['mr_stft']:.4f} cplx={avg['complex_stft']:.4f} "
                    f"lr={lr_now:.2e} {samples_per_s:.1f} samples/s"
                )
                writer.add_scalar("train/loss", avg["loss"], global_step)
                writer.add_scalar("train/l1", avg["l1"], global_step)
                writer.add_scalar("train/mr_stft", avg["mr_stft"], global_step)
                writer.add_scalar("train/complex_stft", avg["complex_stft"], global_step)
                writer.add_scalar("train/lr", lr_now, global_step)
            if max_steps is not None and global_step >= int(max_steps):
                stop_training = True
                break
        progress.close()

        train_metrics = {key: value / seen for key, value in running.items()} if seen else {}
        if train_metrics:
            record = {"type": "train", "epoch": epoch, "step": global_step, **train_metrics}
            _append_jsonl(metrics_path, record)
            print(
                f"epoch {epoch} train done in {time.time() - t0:.1f}s: "
                f"{_format_metrics(train_metrics)}"
            )

        did_val = val_every > 0 and ((epoch + 1) % val_every == 0 or epoch == epochs - 1)
        if did_val:
            val_metrics = evaluate(
                model,
                val_loader,
                loss_fn,
                device,
                limit_batches=limit_val,
                progress_desc=f"val {epoch + 1}/{epochs}",
            )
            if val_metrics:
                print(f"epoch {epoch} val: {_format_metrics(val_metrics)}")
                for key, value in val_metrics.items():
                    writer.add_scalar(f"val/{key}", value, epoch)
                _append_jsonl(
                    metrics_path,
                    {"type": "val", "epoch": epoch, "step": global_step, **val_metrics},
                )
                # Use median SI-SDR gain so near-identity clips (huge positive SDR) don't
                # dominate checkpoint selection.
                val_score = val_metrics["si_sdr_gain_med"]
                if val_score > best_val_score:
                    best_val_score = val_score
                    epochs_without_improvement = 0
                    _save_checkpoint(
                        run_dir / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        config=config,
                        epoch=epoch,
                        global_step=global_step,
                        best_val_score=best_val_score,
                    )
                else:
                    epochs_without_improvement += 1
                if sample_every > 0 and (epoch + 1) % sample_every == 0:
                    show_dataset_samples(
                        model, val_ds, count=n_show_samples, device=device, seed=seed + epoch
                    )

        _save_checkpoint(
            run_dir / "last.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            epoch=epoch,
            global_step=global_step,
            best_val_score=best_val_score,
        )
        if patience > 0 and epochs_without_improvement >= patience:
            print(
                f"Early stopping at epoch {epoch} "
                f"(no val SI-SDR improvement for {patience} epochs)"
            )
            break
        if stop_training:
            break

    best_path = run_dir / "best.pt"
    if best_path.is_file():
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model"])

    test_metrics = evaluate(
        model, test_loader, loss_fn, device, limit_batches=limit_test, progress_desc="test"
    )
    if test_metrics:
        print(f"test: {_format_metrics(test_metrics)}")
        for key, value in test_metrics.items():
            writer.add_scalar(f"test/{key}", value, 0)
        _append_jsonl(metrics_path, {"type": "test", "step": global_step, **test_metrics})
    if n_show_samples > 0:
        show_dataset_samples(
            model, test_ds, count=n_show_samples, device=device, seed=seed + 10_000
        )
    writer.close()
    return test_metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml", help="YAML config path")
    parser.add_argument("--resume", default=None, help="checkpoint path to resume from")
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="*",
        default=[],
        help="dotted overrides, e.g. --set train.epochs=2 data.batch_size=4",
    )
    args = parser.parse_args(argv)
    config = apply_overrides(load_config(args.config), args.overrides)
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
