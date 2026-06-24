"""Create fixed test clip dataset on disk."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio

from tinyworld.testclips import create_test_clips, load_test_clip
from tinyworld.utils import load_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create fixed test clips for evaluation")
    p.add_argument("--config", type=str, default="configs/tiny.yaml")
    p.add_argument("--output-dir", type=str, default="data/test_clips")
    p.add_argument("--num-clips", type=int, default=10)
    p.add_argument("--dataset-seed", type=int, default=0)
    p.add_argument("--export-gifs", action="store_true", help="Also save preview GIFs")
    p.add_argument(
        "--complex",
        action="store_true",
        help="Use procedural_complex dataset (single-object fast bounces) for stress tests",
    )
    p.add_argument(
        "--start-index",
        type=int,
        default=None,
        help="First source clip index (default 9000, or 10000 with --complex)",
    )
    return p.parse_args(argv)


def frame_to_uint8(frame):
    import torch

    x = frame.detach().cpu().clamp(-1, 1)
    return ((x + 1) * 127.5).byte().permute(1, 2, 0).numpy()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.complex:
        cfg = {
            **cfg,
            "data": {
                **cfg["data"],
                "dataset": "procedural_complex",
                "curated_test": True,
            },
        }
    start = args.start_index if args.start_index is not None else (10000 if args.complex else 9000)
    clip_indices = list(range(start, start + args.num_clips))

    out = Path(args.output_dir)

    create_test_clips(
        out,
        cfg,
        num_clips=args.num_clips,
        dataset_seed=args.dataset_seed,
        clip_indices=clip_indices,
    )

    print(f"Created {args.num_clips} test clips in {out}")
    print(f"  manifest: {out / 'manifest.json'}")

    if args.export_gifs:
        for i in range(args.num_clips):
            clip = load_test_clip(out, i)
            frames = [frame_to_uint8(clip[t]) for t in range(clip.shape[0])]
            gif = out / f"clip_{i:02d}.gif"
            iio.imwrite(gif, frames, duration=120, loop=0)
            print(f"  preview: {gif}")


if __name__ == "__main__":
    main()
