#!/usr/bin/env python3
"""Export sample GIFs from the configured dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio
import torch

from tinyworld.dataset import build_video_dataset
from tinyworld.utils import load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Export dataset sample GIFs")
    p.add_argument("--config", type=str, default="configs/tiny.yaml")
    p.add_argument("--output-dir", type=str, default="runs/data_samples")
    p.add_argument("--num-samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def frame_to_uint8(frame: torch.Tensor):
    x = frame.detach().cpu().clamp(-1, 1)
    return ((x + 1) * 127.5).byte().permute(1, 2, 0).numpy()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(args.seed)

    ds = build_video_dataset(cfg, args.num_samples, seed=args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kind = cfg["data"].get("dataset", "procedural")
    for i in range(args.num_samples):
        clip = ds[i]
        frames = [frame_to_uint8(clip[t]) for t in range(clip.shape[0])]
        path = out_dir / f"{kind}_{i:02d}.gif"
        iio.imwrite(path, frames, duration=100, loop=0)
        print(f"Wrote {path}  ({clip.shape[0]}f {clip.shape[2]}x{clip.shape[3]})")

    print(f"Done — {args.num_samples} GIFs in {out_dir}")


if __name__ == "__main__":
    main()
