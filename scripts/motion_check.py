#!/usr/bin/env python3
"""Per-frame pixel/latent motion for GT vs rollout decode."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml

from tinyworld.model import build_model_from_config
from tinyworld.testclips import load_test_clip
from tinyworld.utils import load_checkpoint, pick_device
from tinyworld.vae import FrozenLatentVAE


def main() -> int:
    config = sys.argv[1] if len(sys.argv) > 1 else "configs/tiny.yaml"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "runs/small_fine/best.pt"
    clip_ids = [int(x) for x in (sys.argv[3:] if len(sys.argv) > 3 else ["2", "3"])]

    device = pick_device()
    cfg = yaml.safe_load(Path(config).read_text())
    vae = FrozenLatentVAE(cfg["vae"]["model_id"], cfg["vae"]["scale_factor"]).to(device)
    model = build_model_from_config(cfg, vae.downsample, cfg["data"]["resolution"]).to(device)
    load_checkpoint(Path(ckpt), model, device)
    model.eval()
    ctx = cfg["rollout"]["context_frames"]

    for clip_id in clip_ids:
        video = load_test_clip("data/test_clips", clip_id).unsqueeze(0).to(device)
        with torch.no_grad():
            gt_lat = vae.encode(video)
            rolled = model.rollout(gt_lat[:, :ctx], steps=4)
            gt_rgb = vae.decode(gt_lat)[0]
            pred_rgb = vae.decode(rolled)[0]

        print(f"\n=== clip {clip_id} (context = frames 0-{ctx-1}) ===")
        print("pixel |frame diff| vs prev:")
        for name, rgb in [("GT  ", gt_rgb), ("PRED", pred_rgb)]:
            parts = []
            for t in range(1, 8):
                parts.append(f"{t}:{(rgb[t] - rgb[t - 1]).abs().mean().item():.4f}")
            print(f"  {name}  " + "  ".join(parts))
        print("latent step RMS:")
        for name, lat in [("GT  ", gt_lat[0]), ("PRED", rolled[0])]:
            parts = []
            for t in range(1, 8):
                parts.append(f"{t}:{(lat[t] - lat[t - 1]).pow(2).mean().sqrt().item():.4f}")
            print(f"  {name}  " + "  ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
