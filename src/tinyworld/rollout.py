"""Autoregressive latent rollout and GIF export."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio
import torch

from tinyworld.dataset import SyntheticVideoDataset
from tinyworld.model import build_model_from_config
from tinyworld.testclips import load_test_clip
from tinyworld.utils import load_checkpoint, load_config, pick_device, set_seed
from tinyworld.vae import FrozenLatentVAE


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Roll out latent world model")
    p.add_argument("--config", type=str, default="configs/tiny.yaml")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output", type=str, default="runs/tiny/rollout.gif")
    p.add_argument(
        "--test-dir",
        type=str,
        default=None,
        help="Use a fixed test clip from data/test_clips (recommended)",
    )
    p.add_argument("--clip-id", type=int, default=0, help="Test clip index when --test-dir is set")
    p.add_argument("--sample-idx", type=int, default=0, help="Synthetic clip index (if no --test-dir)")
    p.add_argument("--seed", type=int, default=123, help="Synthetic dataset seed (if no --test-dir)")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args(argv)


def tensor_to_uint8(frame: torch.Tensor):
    x = frame.detach().cpu().clamp(-1, 1)
    return ((x + 1) * 127.5).byte().permute(1, 2, 0).numpy()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else pick_device()

    vae = FrozenLatentVAE(cfg["vae"]["model_id"], cfg["vae"]["scale_factor"]).to(device)
    model = build_model_from_config(cfg, vae.downsample, cfg["data"]["resolution"]).to(device)
    load_checkpoint(Path(args.checkpoint), model, device)
    model.eval()

    if args.test_dir:
        gt_video = load_test_clip(args.test_dir, args.clip_id).unsqueeze(0).to(device)
        source = f"{args.test_dir}/clip_{args.clip_id:02d}.pt"
    else:
        ds = SyntheticVideoDataset(
            1, cfg["data"]["clip_length"], cfg["data"]["resolution"], seed=args.seed
        )
        gt_video = ds[args.sample_idx].unsqueeze(0).to(device)
        source = f"synthetic seed={args.seed} idx={args.sample_idx}"

    ctx = cfg["rollout"]["context_frames"]
    steps = cfg["rollout"]["predict_frames"]

    with torch.no_grad():
        gt_latents = vae.encode(gt_video)
        context = gt_latents[:, :ctx]
        rolled = model.rollout(context, steps=steps)
        gt_rgb = vae.decode(gt_latents)[0]
        pred_rgb = vae.decode(rolled)[0]

    frames = []
    total = max(gt_rgb.shape[0], pred_rgb.shape[0])
    for t in range(total):
        left = gt_rgb[min(t, gt_rgb.shape[0] - 1)]
        right = pred_rgb[min(t, pred_rgb.shape[0] - 1)]
        combined = torch.cat([left, right], dim=2)
        frames.append(tensor_to_uint8(combined))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out, frames, duration=120, loop=0)
    print(f"Saved {out}  (left=GT, right=rollout)")
    print(f"Source: {source}")


if __name__ == "__main__":
    main()
