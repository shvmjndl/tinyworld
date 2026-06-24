#!/usr/bin/env python3
"""Quick checkpoint diagnostics: forward alignment, rollout motion, old-bug check."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from tinyworld.model import LatentWorldModel
from tinyworld.testclips import load_test_clip
from tinyworld.utils import load_checkpoint, pick_device
from tinyworld.vae import FrozenLatentVAE


def old_forward_heads(model: LatentWorldModel, latents: torch.Tensor) -> torch.Tensor:
    b, t, _, _, _ = latents.shape
    x = model.embed(latents)
    for block in model.blocks:
        x = block(x, batch_size=b, n_frames=t, n_tokens=model.n_tokens)
    return torch.stack([model.head(x[:, ti]) for ti in range(1, t)], dim=1)


def main() -> int:
    config = sys.argv[1] if len(sys.argv) > 1 else "configs/tiny.yaml"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "runs/tiny/best.pt"
    clip_id = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    device = pick_device()
    cfg = yaml.safe_load(Path(config).read_text())
    m = cfg["model"]
    res = cfg["data"]["resolution"]

    vae = FrozenLatentVAE(cfg["vae"]["model_id"], cfg["vae"]["scale_factor"]).to(device)
    model = LatentWorldModel(
        latent_channels=4,
        latent_h=res // vae.downsample,
        latent_w=res // vae.downsample,
        clip_length=cfg["data"]["clip_length"],
        patch_size=m["patch_size"],
        d_model=m["d_model"],
        n_heads=m["n_heads"],
        n_layers=m["n_layers"],
        dropout=m.get("dropout", 0.0),
        predict_delta=m.get("predict_delta", False),
    ).to(device)
    load_checkpoint(Path(ckpt), model, device)
    model.eval()

    clip = load_test_clip("data/test_clips", clip_id).unsqueeze(0).to(device)
    ctx = cfg["rollout"]["context_frames"]
    steps = cfg["rollout"].get("predict_frames", 4)

    with torch.no_grad():
        gt = vae.encode(clip)
        new_pred = model(gt)
        old_pred = old_forward_heads(model, gt)
        rolled = model.rollout(gt[:, :ctx], steps=steps)

        step1_diff = (rolled[:, ctx] - new_pred[:, ctx - 1]).abs().max().item()
        new_mse = F.mse_loss(new_pred, gt[:, 1:]).item()
        old_mse = F.mse_loss(old_pred, gt[:, 1:]).item()
        old_copy_mse = F.mse_loss(old_pred[:, ctx - 1], gt[:, ctx - 1]).item()
        roll_mse = F.mse_loss(rolled[:, ctx : ctx + steps], gt[:, ctx : ctx + steps]).item()
        copy_mse = F.mse_loss(
            gt[:, ctx - 1 : ctx].expand_as(gt[:, ctx : ctx + steps]),
            gt[:, ctx : ctx + steps],
        ).item()

        pred_vel = [
            (rolled[0, t] - rolled[0, t - 1]).pow(2).mean().sqrt().item()
            for t in range(ctx, ctx + steps)
        ]
        gt_vel = [
            (gt[0, t] - gt[0, t - 1]).pow(2).mean().sqrt().item()
            for t in range(ctx, ctx + steps)
        ]

    print(f"checkpoint: {ckpt}")
    print(f"clip_id: {clip_id}")
    print(f"forward/rollout step1 max diff: {step1_diff:.2e}  {'OK' if step1_diff < 1e-4 else 'BAD'}")
    print(f"NEW forward MSE (correct target): {new_mse:.5f}")
    print(f"OLD buggy forward MSE:            {old_mse:.5f}")
    print(f"OLD head same-frame @ ctx-1:        {old_copy_mse:.5f}  (low => model learned copy bug)")
    print(f"rollout MSE: {roll_mse:.5f}  copy-last-frame: {copy_mse:.5f}")
    print(f"pred step RMS: {pred_vel}")
    print(f"gt   step RMS: {gt_vel}")
    frozen = sum(pred_vel) < 0.01
    print(f"rollout frozen? {frozen}  beats copy? {roll_mse < copy_mse}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
