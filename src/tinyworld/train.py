"""Training loop for latent dynamics model."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from tinyworld.dataset import build_video_dataset
from tinyworld.latent_cache import LatentDataset, build_latent_cache
from tinyworld.metrics import MetricsLogger
from tinyworld.model import build_model_from_config
from tinyworld.utils import load_checkpoint, load_config, pick_device, save_checkpoint, set_seed
from tinyworld.vae import FrozenLatentVAE


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: dict,
    *,
    start_epoch: int,
    total_epochs: int,
):
    """Cosine decay over remaining epochs (works for fresh runs and resume)."""
    train_cfg = cfg["train"]
    schedule = train_cfg.get("lr_schedule", "none")
    if schedule == "none":
        return None
    if schedule != "cosine":
        raise ValueError(f"Unknown lr_schedule: {schedule!r}. Use 'cosine' or 'none'.")

    min_lr = float(train_cfg.get("min_lr", 1e-6))
    remaining = total_epochs - start_epoch + 1
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=remaining,
        eta_min=min_lr,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train tiny latent world model")
    p.add_argument("--config", type=str, default="configs/tiny.yaml")
    p.add_argument("--output", type=str, default="runs/tiny")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None, help="mps, cuda, or cpu")
    p.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    p.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    p.add_argument("--batch-size", type=int, default=None, help="Override config batch size")
    p.add_argument(
        "--no-cache-latents",
        action="store_true",
        help="Disable latent pre-cache (encode VAE every step)",
    )
    return p.parse_args(argv)


def dynamics_loss(
    model: torch.nn.Module,
    latents: torch.Tensor,
    cfg: dict | None = None,
    *,
    weighted: bool = True,
) -> torch.Tensor:
    pred = model(latents)
    target = model.prediction_target(latents)
    boost = 0.0
    if weighted and cfg is not None:
        boost = float(cfg["train"].get("motion_loss_boost", 0.0))
    if boost > 0:
        motion = (latents[:, 1:] - latents[:, :-1]).pow(2)
        weight = 1.0 + boost * motion
        return (weight * (pred - target).pow(2)).mean()
    return F.mse_loss(pred, target)


def short_rollout_loss(
    model: torch.nn.Module,
    latents: torch.Tensor,
    steps: int,
    *,
    detach_history: bool = False,
) -> torch.Tensor | None:
    """Match eval: predict `steps` frames from GT prefix, using model's own outputs."""
    if steps <= 0 or latents.shape[1] <= steps:
        return None
    ctx_len = latents.shape[1] - steps
    rolled = model.rollout_train(
        latents[:, :ctx_len], steps=steps, detach_history=detach_history
    )
    pred = rolled[:, ctx_len:]
    target = latents[:, ctx_len : ctx_len + steps]
    return F.mse_loss(pred, target)


def training_loss(model: torch.nn.Module, latents: torch.Tensor, cfg: dict) -> torch.Tensor:
    loss = dynamics_loss(model, latents, cfg)
    steps = int(cfg["train"].get("rollout_train_steps", 0))
    if steps > 0:
        detach = bool(cfg["train"].get("rollout_detach_history", True))
        rloss = short_rollout_loss(model, latents, steps, detach_history=detach)
        if rloss is not None:
            weight = float(cfg["train"].get("rollout_loss_weight", 0.5))
            loss = loss + weight * rloss
    return loss


@torch.no_grad()
def evaluate_latents(
    model: torch.nn.Module, loader: DataLoader, device: torch.device, cfg: dict
) -> float:
    model.eval()
    total, n = 0.0, 0
    for latents in loader:
        latents = latents.to(device)
        total += dynamics_loss(model, latents, cfg, weighted=False).item()
        n += 1
    model.train()
    return total / max(n, 1)


@torch.no_grad()
def evaluate_video(
    vae: FrozenLatentVAE, model: torch.nn.Module, loader: DataLoader, device: torch.device, cfg: dict
) -> float:
    model.eval()
    total, n = 0.0, 0
    for video in loader:
        latents = vae.encode(video.to(device))
        total += dynamics_loss(model, latents, cfg, weighted=False).item()
        n += 1
    model.train()
    return total / max(n, 1)


def save_run_config(cfg: dict, config_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = output_dir / "config.yaml"
    with open(resolved, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    if config_path.resolve() != resolved.resolve():
        shutil.copy2(config_path, output_dir / "config.source.yaml")


def train_one_epoch_latents(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    cfg: dict,
    epoch: int,
    global_step: int,
    device: torch.device,
) -> tuple[float, int]:
    model.train()
    pbar = tqdm(loader, desc=f"epoch {epoch}")
    train_loss = 0.0

    for latents in pbar:
        latents = latents.to(device, non_blocking=True)
        loss = training_loss(model, latents, cfg)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg["train"]["grad_clip"] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
        optimizer.step()

        train_loss += loss.item()
        global_step += 1
        if global_step % cfg["train"]["log_every"] == 0:
            pbar.set_postfix(mse=f"{loss.item():.5f}")

    return train_loss / len(loader), global_step


def train_one_epoch_video(
    vae: FrozenLatentVAE,
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    cfg: dict,
    epoch: int,
    global_step: int,
    device: torch.device,
) -> tuple[float, int]:
    model.train()
    pbar = tqdm(loader, desc=f"epoch {epoch}")
    train_loss = 0.0

    for video in pbar:
        with torch.no_grad():
            latents = vae.encode(video.to(device))
        loss = training_loss(model, latents, cfg)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg["train"]["grad_clip"] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
        optimizer.step()

        train_loss += loss.item()
        global_step += 1
        if global_step % cfg["train"]["log_every"] == 0:
            pbar.set_postfix(mse=f"{loss.item():.5f}")

    return train_loss / len(loader), global_step


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config_path = Path(args.config)
    cfg = load_config(config_path)

    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size

    cache_latents = cfg["train"].get("cache_latents", True) and not args.no_cache_latents
    cache_batch_size = cfg["train"].get("cache_batch_size", 16)
    encode_frame_chunk = cfg["train"].get("encode_frame_chunk", 8)

    set_seed(args.seed)
    device = torch.device(args.device) if args.device else pick_device()
    out = Path(args.output)
    save_run_config(cfg, config_path, out)

    print(f"Device: {device}")
    print(f"Run: {out}")
    print(f"Config: {config_path}")
    print(f"Batch size: {cfg['train']['batch_size']} | Cache latents: {cache_latents}")

    vae = FrozenLatentVAE(cfg["vae"]["model_id"], cfg["vae"]["scale_factor"]).to(device)
    model = build_model_from_config(cfg, vae.downsample, cfg["data"]["resolution"]).to(device)

    res = cfg["data"]["resolution"]
    lh = res // vae.downsample
    print(
        f"Dynamics params: {model.count_parameters() / 1e6:.2f}M | "
        f"latent grid: {lh}x{lh} | tokens/frame: {model.n_tokens} | "
        f"predict_delta: {model.predict_delta} | "
        f"rollout_train_steps: {cfg['train'].get('rollout_train_steps', 0)} | "
        f"dataset: {cfg['data'].get('dataset', 'synthetic')}"
    )

    train_video_ds = build_video_dataset(cfg, cfg["data"]["train_clips"], args.seed)
    val_video_ds = build_video_dataset(cfg, cfg["data"]["val_clips"], args.seed + 1)

    if cache_latents:
        train_latents = build_latent_cache(
            vae,
            train_video_ds,
            device,
            cache_batch_size,
            frame_chunk=encode_frame_chunk,
            desc="Caching train latents",
        )
        val_latents = build_latent_cache(
            vae,
            val_video_ds,
            device,
            cache_batch_size,
            frame_chunk=encode_frame_chunk,
            desc="Caching val latents",
        )
        train_ds = LatentDataset(train_latents)
        val_ds = LatentDataset(val_latents)
        mb = (train_latents.numel() + val_latents.numel()) * 4 / 1e6
        print(f"Latent cache: {mb:.1f} MB in RAM — VAE skipped during training")
        del vae
        if device.type == "mps":
            torch.mps.empty_cache()
        vae = None
    else:
        train_ds = train_video_ds
        val_ds = val_video_ds

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    start_epoch = 1
    global_step = 0
    best_val = float("inf")
    ckpt: dict | None = None

    if args.resume:
        ckpt = load_checkpoint(Path(args.resume), model, device)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float(ckpt.get("val_loss", best_val))
        print(f"Resumed from {args.resume} (epoch {start_epoch - 1}, val_mse={best_val:.5f})")

    total_epochs = cfg["train"]["epochs"]
    scheduler = build_lr_scheduler(
        optimizer, cfg, start_epoch=start_epoch, total_epochs=total_epochs
    )
    if ckpt is not None and scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scheduler is not None:
        remaining = total_epochs - start_epoch + 1
        min_lr = float(cfg["train"].get("min_lr", 1e-6))
        print(
            f"LR schedule: cosine  start_lr={optimizer.param_groups[0]['lr']:.2e} "
            f"-> min_lr={min_lr:.2e} over {remaining} epoch(s)"
        )

    metrics = MetricsLogger(out)
    if metrics.records:
        print(f"Loaded {len(metrics.records)} prior epoch(s) from {metrics.history_path}")

    for epoch in range(start_epoch, cfg["train"]["epochs"] + 1):
        if cache_latents:
            train_loss, global_step = train_one_epoch_latents(
                model, train_loader, optimizer, cfg, epoch, global_step, device
            )
            val_loss = evaluate_latents(model, val_loader, device, cfg)
        else:
            assert vae is not None
            train_loss, global_step = train_one_epoch_video(
                vae, model, train_loader, optimizer, cfg, epoch, global_step, device
            )
            val_loss = evaluate_video(vae, model, val_loader, device, cfg)

        lr = optimizer.param_groups[0]["lr"]
        metrics.log_epoch(epoch, train_loss, val_loss, lr)
        print(
            f"epoch {epoch}: train_mse={train_loss:.5f} val_mse={val_loss:.5f} lr={lr:.2e} "
            f"| plot={metrics.plot_path}"
        )

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(out / "best.pt", model, optimizer, epoch, cfg, val_loss, scheduler)

        save_checkpoint(out / "latest.pt", model, optimizer, epoch, cfg, val_loss, scheduler)

        if scheduler is not None:
            scheduler.step()

    print(f"Done. Best val MSE: {best_val:.5f}")
    print(f"Checkpoints: {out}")
    print(f"Metrics: {metrics.history_path}")
    print(f"Plot:    {metrics.plot_path}")


if __name__ == "__main__":
    main()
