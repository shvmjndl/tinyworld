"""Fixed test clips — create once, evaluate reproducibly."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from tinyworld.dataset import build_video_dataset


def default_test_indices(num_clips: int = 10, start: int = 9000) -> list[int]:
    """Indices far from train (0..1999) and val (0..127) clip ranges."""
    return list(range(start, start + num_clips))


def create_test_clips(
    output_dir: str | Path,
    cfg: dict[str, Any],
    *,
    num_clips: int = 10,
    dataset_seed: int = 0,
    clip_indices: list[int] | None = None,
) -> Path:
    """Generate and save fixed test clips. Uses dataset type from cfg."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = cfg["data"]
    clip_length = data["clip_length"]
    resolution = data["resolution"]
    dataset_name = data.get("dataset", "synthetic")

    indices = clip_indices or default_test_indices(num_clips)
    if len(indices) != num_clips:
        raise ValueError(f"Expected {num_clips} indices, got {len(indices)}")

    max_idx = max(indices)
    ds = build_video_dataset(cfg, max_idx + 1, seed=dataset_seed)

    clips_meta = []
    for out_i, src_idx in enumerate(indices):
        clip = ds[src_idx]
        fname = f"clip_{out_i:02d}.pt"
        torch.save(clip, output_dir / fname)
        clips_meta.append({"file": fname, "source_index": src_idx})

    manifest = {
        "num_clips": num_clips,
        "clip_length": clip_length,
        "resolution": resolution,
        "dataset": dataset_name,
        "dataset_seed": dataset_seed,
        "clip_indices": indices,
        "clips": clips_meta,
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    return output_dir


def load_manifest(test_dir: str | Path) -> dict:
    test_dir = Path(test_dir)
    manifest_path = test_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No manifest at {manifest_path}. Run: tinyworld-create-test-clips"
        )
    with open(manifest_path) as f:
        return json.load(f)


def load_test_clip(test_dir: str | Path, clip_id: int) -> torch.Tensor:
    """Load clip tensor [T, 3, H, W]."""
    manifest = load_manifest(test_dir)
    if clip_id < 0 or clip_id >= manifest["num_clips"]:
        raise IndexError(f"clip_id must be in [0, {manifest['num_clips']}), got {clip_id}")
    path = Path(test_dir) / manifest["clips"][clip_id]["file"]
    return torch.load(path, weights_only=True)


def load_all_test_clips(test_dir: str | Path) -> torch.Tensor:
    """Stack all clips -> [N, T, 3, H, W]."""
    manifest = load_manifest(test_dir)
    clips = [load_test_clip(test_dir, i) for i in range(manifest["num_clips"])]
    return torch.stack(clips, dim=0)
