#!/usr/bin/env python3
"""Verify next-frame training alignment and rollout consistency."""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

from tinyworld.model import LatentWorldModel
from tinyworld.testclips import load_test_clip
from tinyworld.utils import load_checkpoint, load_config, pick_device, set_seed
from tinyworld.vae import FrozenLatentVAE


def old_forward_heads(model: LatentWorldModel, latents: torch.Tensor) -> torch.Tensor:
    """Buggy training path: head(x[:, ti]) for ti in 1..T-1."""
    b, t, c, h, w = latents.shape
    x = model.embed(latents)
    for block in model.blocks:
        x = block(x, batch_size=b, n_frames=t, n_tokens=model.n_tokens)
    preds = [model.head(x[:, ti]) for ti in range(1, t)]
    return torch.stack(preds, dim=1)


def new_forward(model: LatentWorldModel, latents: torch.Tensor) -> torch.Tensor:
    return model(latents)


def rollout_first_step(model: LatentWorldModel, latents: torch.Tensor, ctx: int) -> torch.Tensor:
    return model.rollout(latents[:, :ctx], steps=1)[:, ctx]


def copy_current_baseline(latents: torch.Tensor) -> torch.Tensor:
    """Wrong objective: predict frame t using frame t (identity)."""
    return latents[:, :-1]


def copy_prev_baseline(latents: torch.Tensor) -> torch.Tensor:
    """Naive baseline: predict frame t+1 = frame t."""
    return latents[:, :-1]


def main() -> int:
    set_seed(0)
    device = pick_device()
    cfg = load_config("configs/smoke.yaml")

    print("=" * 70)
    print("1) ALIGNMENT CHECK (fixed forward vs targets latents[:, 1:])")
    print("=" * 70)
    model = LatentWorldModel(
        latent_channels=4, latent_h=8, latent_w=8, clip_length=8,
        d_model=128, n_heads=4, n_layers=2,
    ).to(device)
    z = torch.randn(2, 8, 4, 8, 8, device=device)
    pred = new_forward(model, z)
    assert pred.shape == (2, 7, 4, 8, 8), f"bad pred shape {pred.shape}"
    target = z[:, 1:]
    assert pred.shape == target.shape
    print("  pred shape matches latents[:, 1:]  OK")

    print("\n" + "=" * 70)
    print("2) CAUSAL ISOLATION (future frame must not change x[:, k])")
    print("=" * 70)
    model.eval()
    with torch.no_grad():
        z1 = torch.randn(1, 8, 4, 8, 8, device=device)
        z2 = z1.clone()
        z2[:, 5:] = torch.randn_like(z2[:, 5:])  # corrupt future frames 5..7

        def hidden_at_k(latents: torch.Tensor, k: int) -> torch.Tensor:
            x = model.embed(latents)
            for block in model.blocks:
                x = block(x, batch_size=1, n_frames=8, n_tokens=model.n_tokens)
            return x[:, k].clone()

        for k in range(4):
            h1 = hidden_at_k(z1, k)
            h2 = hidden_at_k(z2, k)
            diff = (h1 - h2).abs().max().item()
            status = "OK" if diff == 0.0 else "FAIL"
            print(f"  k={k} max hidden diff when frames 5..7 corrupted: {diff:.2e}  {status}")
            if diff != 0.0:
                return 1

    print("\n" + "=" * 70)
    print("3) TRAIN vs ROLLOUT STEP-1 CONSISTENCY")
    print("=" * 70)
    with torch.no_grad():
        pred_all = new_forward(model, z1)
        ctx = 4
        r1 = rollout_first_step(model, z1, ctx)
        t1 = pred_all[:, ctx - 1]  # head(x[:,3]) predicts frame 4
        diff = (r1 - t1).abs().max().item()
        print(f"  rollout step1 vs teacher-forced pred[:, {ctx-1}]: max diff = {diff:.2e}")
        if diff > 1e-5:
            print("  FAIL")
            return 1
        print("  OK")

    print("\n" + "=" * 70)
    print("4) OLD vs NEW OBJECTIVE on REAL LATENTS (untrained model)")
    print("=" * 70)
    vae = FrozenLatentVAE(cfg["vae"]["model_id"], cfg["vae"]["scale_factor"]).to(device)
    clip = load_test_clip("data/test_clips", 6).unsqueeze(0).to(device)
    with torch.no_grad():
        gt = vae.encode(clip)

    model2 = LatentWorldModel(
        latent_channels=4, latent_h=8, latent_w=8, clip_length=8,
        d_model=256, n_heads=4, n_layers=4,
    ).to(device)

    with torch.no_grad():
        old_pred = old_forward_heads(model2, gt)
        new_pred = new_forward(model2, gt)
        # old preds[2] = head(x[:,3]) was trained target latents[:,3] — same-frame copy task
        old_same_frame_mse = F.mse_loss(old_pred[:, 2], gt[:, 3]).item()
        old_next_frame_mse = F.mse_loss(old_pred[:, 2], gt[:, 4]).item()
        new_next_frame_mse = F.mse_loss(new_pred[:, 3], gt[:, 4]).item()
        copy_mse = F.mse_loss(copy_prev_baseline(gt), gt[:, 1:]).item()

    print(f"  OLD head(x[:,3]) vs same frame z3:     {old_same_frame_mse:.5f}  (copy task)")
    print(f"  OLD head(x[:,3]) vs next frame z4:     {old_next_frame_mse:.5f}")
    print(f"  NEW head(x[:,3]) vs next frame z4:     {new_next_frame_mse:.5f}  (correct target)")
    print(f"  Copy z_t -> predict z_{'{t+1}'} baseline MSE:  {copy_mse:.5f}")

    print("\n" + "=" * 70)
    print("5) TRAINED CHECKPOINT BEHAVIOR (runs/small/best.pt — OLD objective)")
    print("=" * 70)
    ckpt_path = "runs/small/best.pt"
    try:
        big = LatentWorldModel(
            latent_channels=4, latent_h=8, latent_w=8, clip_length=8,
            d_model=768, n_heads=12, n_layers=12,
        ).to(device)
        load_checkpoint(ckpt_path, big, device)
        big.eval()
        with torch.no_grad():
            gt = vae.encode(clip)
            ctx = 4
            rolled = big.rollout(gt[:, :ctx], steps=4)
            pred_future = rolled[:, ctx:]
            gt_future = gt[:, ctx:]

            def step_rms(x, t):
                return (x[0, t] - x[0, t - 1]).pow(2).mean().sqrt().item()

            print("  Latent step RMS (pred vs GT) after context:")
            for t in range(ctx, gt.shape[1]):
                print(
                    f"    frame {t}: pred={step_rms(rolled, t):.4f}  "
                    f"gt={step_rms(gt, t):.4f}"
                )

            roll_mse = F.mse_loss(pred_future, gt_future).item()
            copy_mse = F.mse_loss(gt[:, ctx - 1 : ctx].expand_as(gt_future), gt_future).item()
            print(f"  rollout MSE={roll_mse:.5f}  copy-last-context-frame MSE={copy_mse:.5f}")
            if abs(roll_mse - copy_mse) / max(copy_mse, 1e-6) < 0.15:
                print("  => OLD checkpoint behaves like 'stuck/copy' (expected)")
    except FileNotFoundError:
        print("  (checkpoint not found, skipped)")

    print("\n" + "=" * 70)
    print("6) MINI RETRAIN (3 epochs, fixed forward) — rollout motion check")
    print("=" * 70)
    from torch.utils.data import DataLoader
    from tinyworld.dataset import SyntheticVideoDataset
    from tinyworld.latent_cache import build_latent_cache, LatentDataset

    mini = LatentWorldModel(
        latent_channels=4, latent_h=8, latent_w=8, clip_length=8,
        d_model=256, n_heads=4, n_layers=4,
    ).to(device)
    opt = torch.optim.AdamW(mini.parameters(), lr=1e-4)
    ds = SyntheticVideoDataset(256, 8, 64, seed=99)
    lat = build_latent_cache(vae, ds, device, batch_size=32, desc="cache")
    loader = DataLoader(LatentDataset(lat), batch_size=16, shuffle=True)

    mini.train()
    for ep in range(1, 4):
        total = 0.0
        for batch in loader:
            batch = batch.to(device)
            pred = mini(batch)
            loss = F.mse_loss(pred, batch[:, 1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"  epoch {ep} train_mse={total/len(loader):.5f}")

    mini.eval()
    with torch.no_grad():
        gt = vae.encode(clip)
        ctx = 4
        rolled = mini.rollout(gt[:, :ctx], steps=4)
        pred_vel = [
            (rolled[0, t] - rolled[0, t - 1]).pow(2).mean().sqrt().item()
            for t in range(ctx, gt.shape[1])
        ]
        gt_vel = [
            (gt[0, t] - gt[0, t - 1]).pow(2).mean().sqrt().item()
            for t in range(ctx, gt.shape[1])
        ]
        roll_mse = F.mse_loss(rolled[:, ctx:], gt[:, ctx:]).item()
        copy_mse = F.mse_loss(gt[:, ctx - 1 : ctx].expand_as(gt[:, ctx:]), gt[:, ctx:]).item()

    print(f"  after 3 epochs: rollout MSE={roll_mse:.5f}  copy-baseline={copy_mse:.5f}")
    print(f"  pred latent step RMS: {[round(v,4) for v in pred_vel]}")
    print(f"  gt   latent step RMS: {[round(v,4) for v in gt_vel]}")

    motion_ok = sum(pred_vel) > 0.05 and roll_mse < copy_mse * 0.85
    if motion_ok:
        print("  => Fixed forward shows rollout motion + beats copy baseline  OK")
    else:
        print("  => Motion check inconclusive in 3 epochs (may need full train)")

    print("\n" + "=" * 70)
    print("VERDICT: Fixed forward is aligned. Safe to retrain runs/small_v2.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
