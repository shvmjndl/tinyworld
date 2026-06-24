"""Single-object fast physics — random scenes for train, curated hard scenes for test."""

from __future__ import annotations

import random

import torch
from torch.utils.data import Dataset

from tinyworld.procedural import MARGIN, PALETTE, ProceduralVideoDataset

# Fixed stress-test scenes (one shape each) — used only with curated_test=True
CURATED_SCENES = (
    "corner_shot",
    "wall_ricochet",
    "gravity_pinball",
    "fast_bounce_lr",
    "fast_bounce_ud",
    "diagonal_pinball",
    "steep_drop",
    "high_arc",
    "corner_to_corner",
    "wall_graze",
)


class ProceduralComplexVideoDataset(Dataset):
    """
    Exactly one shape per clip, faster motion than default procedural.
    - curated_test=False (training): random bounce / fall / projectile @ motion_scale
    - curated_test=True (test clips): 10 fixed hard single-object scenes
    """

    def __init__(
        self,
        num_clips: int,
        clip_length: int = 8,
        resolution: int = 64,
        seed: int = 0,
        motion_scale: float = 1.35,
        curated_test: bool = False,
    ):
        self.num_clips = num_clips
        self.clip_length = clip_length
        self.resolution = resolution
        self.curated_test = curated_test
        self._rng = random.Random(seed)
        self._base = ProceduralVideoDataset(
            num_clips, clip_length, resolution, seed=seed, motion_scale=motion_scale
        )

    def __len__(self) -> int:
        return self.num_clips

    def _rng_for(self, idx: int) -> random.Random:
        return random.Random(self._rng.randint(0, 2**31 - 1) ^ (idx * 9733))

    def _bounds(self, size: float) -> tuple[float, float]:
        lo = MARGIN + size
        hi = 1.0 - MARGIN - size
        return lo, hi

    def _init_curated(self, idx: int) -> dict:
        rng = self._rng_for(idx)
        kind = CURATED_SCENES[idx % len(CURATED_SCENES)]
        shape = ProceduralVideoDataset.SHAPES[idx % len(ProceduralVideoDataset.SHAPES)]
        color = PALETTE[(idx * 7 + 3) % len(PALETTE)]
        size = rng.uniform(0.08, 0.11)
        lo, hi = self._bounds(size)
        mid = (lo + hi) * 0.5
        g = 0.0

        if kind == "corner_shot":
            x, y, vx, vy = lo + 0.02, lo + 0.02, 0.24, 0.22
        elif kind == "wall_ricochet":
            x, y, vx, vy = mid, hi - 0.05, 0.22, -0.26
            g = rng.uniform(0.020, 0.028)
        elif kind == "gravity_pinball":
            x, y, vx, vy = mid, lo + 0.05, 0.20, 0.05
            g = rng.uniform(0.014, 0.020)
        elif kind == "fast_bounce_lr":
            x, y, vx, vy = lo + 0.02, mid, 0.26, rng.uniform(-0.05, 0.05)
        elif kind == "fast_bounce_ud":
            x, y, vx, vy = mid + rng.uniform(-0.05, 0.05), lo + 0.02, 0.05, 0.25
        elif kind == "diagonal_pinball":
            x, y, vx, vy = lo + 0.03, mid - 0.08, 0.21, 0.18
        elif kind == "steep_drop":
            x = rng.uniform(mid - 0.12, mid + 0.12)
            y, vx, vy = lo + 0.02, rng.uniform(-0.06, 0.06), 0.0
            g = rng.uniform(0.028, 0.038)
        elif kind == "high_arc":
            from_left = idx % 2 == 0
            x = lo + 0.04 if from_left else hi - 0.04
            y = hi - rng.uniform(0.06, 0.14)
            vx = rng.uniform(0.18, 0.24) if from_left else rng.uniform(-0.24, -0.18)
            vy = rng.uniform(-0.28, -0.20)
            g = rng.uniform(0.020, 0.030)
        elif kind == "corner_to_corner":
            x, y, vx, vy = lo + 0.02, hi - 0.02, 0.23, -0.21
        else:  # wall_graze
            x, y, vx, vy = lo + 0.02, mid + 0.12, 0.24, -0.06

        return {
            "shape": shape,
            "color": color,
            "scene": kind,
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "size": size,
            "g": g,
            "restitution": rng.uniform(0.90, 0.98),
        }

    def __getitem__(self, idx: int) -> torch.Tensor:
        if not self.curated_test:
            return self._base[idx]

        obj = self._init_curated(idx)
        frames: list[torch.Tensor] = []
        for _ in range(self.clip_length):
            frames.append(self._base._render(obj).clamp(-1, 1).clone())
            self._base._step(obj)
        return torch.stack(frames, dim=0)

    def scene_label(self, idx: int) -> str:
        if self.curated_test:
            return CURATED_SCENES[idx % len(CURATED_SCENES)]
        return self._base._init_object(idx)["scene"]
