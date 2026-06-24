"""Evaluate on fixed test clips: MSE metrics + rollout GIFs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import torch
import torch.nn.functional as F

from tinyworld.model import build_model_from_config
from tinyworld.testclips import load_all_test_clips, load_manifest, load_test_clip
from tinyworld.utils import load_checkpoint, load_config, pick_device, set_seed
from tinyworld.vae import FrozenLatentVAE


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate on fixed test clips")
    p.add_argument("--config", type=str, required=True, help="Same config used for training")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--test-dir", type=str, default="data/test_clips")
    p.add_argument("--output-dir", type=str, default=None, help="Defaults to <checkpoint_dir>/eval")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args(argv)


def tensor_to_uint8(frame: torch.Tensor):
    x = frame.detach().cpu().clamp(-1, 1)
    return ((x + 1) * 127.5).byte().permute(1, 2, 0).numpy()


@torch.no_grad()
def one_step_mse(model, latents: torch.Tensor) -> float:
    pred_next = model.predict_next_latents(latents)
    return float(F.mse_loss(pred_next, latents[:, 1:]).item())


@torch.no_grad()
def copy_prev_mse(latents: torch.Tensor) -> float:
    return float(F.mse_loss(latents[:, :-1], latents[:, 1:]).item())


def rollout_steps(num_frames: int, context_frames: int, predict_frames: int | None) -> int:
    """Autoregressive steps: clip tail, optionally capped by config."""
    steps = num_frames - context_frames
    if predict_frames is not None:
        steps = min(steps, predict_frames)
    return max(steps, 0)


@torch.no_grad()
def rollout_mse(
    model,
    latents: torch.Tensor,
    context_frames: int,
    predict_frames: int | None = None,
) -> float:
    ctx = latents[:, :context_frames]
    steps = rollout_steps(latents.shape[1], context_frames, predict_frames)
    rolled = model.rollout(ctx, steps=steps)
    pred_future = rolled[:, context_frames : context_frames + steps]
    gt_future = latents[:, context_frames : context_frames + steps]
    return float(F.mse_loss(pred_future, gt_future).item())


def save_rollout_gif(
    vae: FrozenLatentVAE,
    model: torch.nn.Module,
    video: torch.Tensor,
    context_frames: int,
    out_path: Path,
    predict_frames: int | None = None,
) -> None:
    """Side-by-side GT | rollout GIF for one clip [T,3,H,W]."""
    device = next(model.parameters()).device
    video = video.unsqueeze(0).to(device)

    gt_latents = vae.encode(video)
    steps = rollout_steps(gt_latents.shape[1], context_frames, predict_frames)
    rolled = model.rollout(gt_latents[:, :context_frames], steps=steps)
    gt_rgb = vae.decode(gt_latents)[0]
    pred_rgb = vae.decode(rolled)[0]

    frames = []
    total = max(gt_rgb.shape[0], pred_rgb.shape[0])
    for t in range(total):
        left = gt_rgb[min(t, gt_rgb.shape[0] - 1)]
        right = pred_rgb[min(t, pred_rgb.shape[0] - 1)]
        frames.append(tensor_to_uint8(torch.cat([left, right], dim=2)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out_path, frames, duration=120, loop=0)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    device = torch.device(args.device) if args.device else pick_device()
    test_dir = Path(args.test_dir)
    manifest = load_manifest(test_dir)

    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sanity: test clip resolution must match config
    if manifest["resolution"] != cfg["data"]["resolution"]:
        raise ValueError(
            f"Test clips are {manifest['resolution']}px but config expects "
            f"{cfg['data']['resolution']}px. Recreate test clips or match config."
        )
    if manifest["clip_length"] != cfg["data"]["clip_length"]:
        raise ValueError(
            f"Test clips have {manifest['clip_length']} frames but config expects "
            f"{cfg['data']['clip_length']}."
        )

    vae = FrozenLatentVAE(cfg["vae"]["model_id"], cfg["vae"]["scale_factor"]).to(device)
    model = build_model_from_config(cfg, vae.downsample, cfg["data"]["resolution"]).to(device)
    load_checkpoint(ckpt_path, model, device)
    model.eval()

    context_frames = cfg["rollout"]["context_frames"]
    predict_frames = cfg["rollout"].get("predict_frames")
    videos = load_all_test_clips(test_dir)  # [N, T, 3, H, W]

    results = []
    print(f"Evaluating {videos.shape[0]} test clips from {test_dir}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Rollout: {context_frames} context + {predict_frames or (videos.shape[1] - context_frames)} predict frames")
    print(f"Output: {out_dir}\n")

    for i in range(videos.shape[0]):
        video = videos[i : i + 1].to(device)
        latents = vae.encode(video)

        mse_1step = one_step_mse(model, latents)
        mse_copy = copy_prev_mse(latents)
        mse_roll = rollout_mse(model, latents, context_frames, predict_frames)

        gif_path = out_dir / f"rollout_{i:02d}.gif"
        save_rollout_gif(vae, model, videos[i], context_frames, gif_path, predict_frames)

        src_idx = manifest["clips"][i]["source_index"]
        row = {
            "clip_id": i,
            "source_index": src_idx,
            "one_step_mse": mse_1step,
            "copy_prev_mse": mse_copy,
            "rollout_mse": mse_roll,
            "gif": str(gif_path.relative_to(out_dir)),
        }
        results.append(row)
        print(
            f"  clip {i:02d} (src idx {src_idx}): "
            f"1-step MSE={mse_1step:.5f}  copy={mse_copy:.5f}  "
            f"rollout MSE={mse_roll:.5f}  -> {gif_path.name}"
        )

    summary = {
        "checkpoint": str(ckpt_path),
        "config": args.config,
        "test_dir": str(test_dir),
        "context_frames": context_frames,
        "predict_frames": predict_frames,
        "mean_one_step_mse": sum(r["one_step_mse"] for r in results) / len(results),
        "mean_copy_prev_mse": sum(r["copy_prev_mse"] for r in results) / len(results),
        "mean_rollout_mse": sum(r["rollout_mse"] for r in results) / len(results),
        "clips": results,
    }

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nMean 1-step MSE:   {summary['mean_one_step_mse']:.5f}\n"
        f"Mean copy-prev:    {summary['mean_copy_prev_mse']:.5f}  (baseline)\n"
        f"Mean rollout MSE:  {summary['mean_rollout_mse']:.5f}\n"
        f"Metrics: {metrics_path}"
    )


if __name__ == "__main__":
    main()
