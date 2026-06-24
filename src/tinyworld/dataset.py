from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from tinyworld.procedural import ProceduralVideoDataset
from tinyworld.procedural_complex import ProceduralComplexVideoDataset


@dataclass
class MovingShape:
    shape: str
    x: float
    y: float
    vx: float
    vy: float
    size: float
    color: tuple[float, float, float]


class SyntheticVideoDataset(Dataset):
    """
    Procedurally generated clips: bouncing shapes on a solid background.
    Returns RGB tensors in [-1, 1], shape [T, 3, H, W].
    """

    def __init__(
        self,
        num_clips: int,
        clip_length: int = 8,
        resolution: int = 64,
        seed: int = 0,
    ):
        self.num_clips = num_clips
        self.clip_length = clip_length
        self.resolution = resolution
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return self.num_clips

    def _make_scene(self, idx: int) -> list[MovingShape]:
        rng = random.Random(self.rng.randint(0, 2**31 - 1) ^ idx)
        n = rng.randint(1, 3)
        shapes = []
        for _ in range(n):
            shapes.append(
                MovingShape(
                    shape=rng.choice(["circle", "square"]),
                    x=rng.uniform(0.15, 0.85),
                    y=rng.uniform(0.15, 0.85),
                    vx=rng.uniform(-0.04, 0.04),
                    vy=rng.uniform(-0.04, 0.04),
                    size=rng.uniform(0.08, 0.18),
                    color=(
                        rng.uniform(0.2, 1.0),
                        rng.uniform(0.2, 1.0),
                        rng.uniform(0.2, 1.0),
                    ),
                )
            )
        return shapes

    def _render_frame(self, shapes: list[MovingShape], res: int) -> torch.Tensor:
        canvas = torch.full((3, res, res), -0.8)
        yy, xx = torch.meshgrid(
            torch.linspace(0, 1, res),
            torch.linspace(0, 1, res),
            indexing="ij",
        )
        for s in shapes:
            if s.shape == "circle":
                mask = (xx - s.x) ** 2 + (yy - s.y) ** 2 <= s.size**2
            else:
                mask = (xx - s.x).abs() <= s.size / 2
                mask = mask & ((yy - s.y).abs() <= s.size / 2)
            for c in range(3):
                canvas[c] = torch.where(mask, torch.tensor(s.color[c]), canvas[c])
        return canvas

    def _step(self, shapes: list[MovingShape]) -> None:
        for s in shapes:
            s.x += s.vx
            s.y += s.vy
            if s.x - s.size < 0.05 or s.x + s.size > 0.95:
                s.vx *= -1
            if s.y - s.size < 0.05 or s.y + s.size > 0.95:
                s.vy *= -1
            s.x = min(max(s.x, 0.05), 0.95)
            s.y = min(max(s.y, 0.05), 0.95)

    def __getitem__(self, idx: int) -> torch.Tensor:
        shapes = self._make_scene(idx)
        frames = []
        for _ in range(self.clip_length):
            frames.append(self._render_frame(shapes, self.resolution))
            self._step(shapes)
        return torch.stack(frames, dim=0)


def _frame_to_tensor(img: np.ndarray, resolution: int) -> torch.Tensor:
    """HWC uint8 RGB -> [3, H, W] in [-1, 1]."""
    if img.shape[0] != resolution or img.shape[1] != resolution:
        import torch.nn.functional as F

        t = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0)
        t = F.interpolate(t, size=(resolution, resolution), mode="bilinear", align_corners=False)
        img_t = t.squeeze(0)
    else:
        img_t = torch.from_numpy(img).permute(2, 0, 1).float()
    return img_t / 127.5 - 1.0


class PushTVideoDataset(Dataset):
    """
    PushT gym rollouts at 256x256 — contact physics, T-block + agent.
    Requires: pip install gymnasium gym-pusht
    """

    def __init__(
        self,
        num_clips: int,
        clip_length: int = 16,
        resolution: int = 256,
        seed: int = 0,
    ):
        import gymnasium as gym
        import gym_pusht  # noqa: F401

        self.num_clips = num_clips
        self.clip_length = clip_length
        self.resolution = resolution
        self.seed = seed
        self._gym = gym

    def _make_env(self):
        return self._gym.make(
            "gym_pusht/PushT-v0",
            obs_type="state",
            render_mode="rgb_array",
            visualization_width=self.resolution,
            visualization_height=self.resolution,
        )

    def _sample_actions(self, rng: random.Random, steps: int) -> list[np.ndarray]:
        """Smooth random push trajectories — contact-rich motion."""
        actions = []
        angle = rng.uniform(0, 2 * np.pi)
        for t in range(steps):
            # slowly rotate push direction + noise
            angle += rng.uniform(-0.4, 0.4)
            mag = rng.uniform(0.4, 1.0)
            actions.append(np.array([np.cos(angle) * mag, np.sin(angle) * mag], dtype=np.float32))
        return actions

    def __len__(self) -> int:
        return self.num_clips

    def __getitem__(self, idx: int) -> torch.Tensor:
        rng = random.Random(self.seed + idx * 9973)
        env = self._make_env()
        try:
            env.reset(seed=rng.randint(0, 2**31 - 1))
            frames = []
            actions = self._sample_actions(rng, self.clip_length - 1)
            img = env.render()
            frames.append(_frame_to_tensor(img, self.resolution))
            for act in actions:
                env.step(act)
                img = env.render()
                frames.append(_frame_to_tensor(img, self.resolution))
            return torch.stack(frames, dim=0)
        finally:
            env.close()


def build_video_dataset(cfg: dict, num_clips: int, seed: int) -> Dataset:
    data = cfg["data"]
    kind = data.get("dataset", "procedural")
    clip_length = data["clip_length"]
    resolution = data["resolution"]

    if kind == "procedural":
        motion_scale = float(data.get("motion_scale", 1.0))
        return ProceduralVideoDataset(
            num_clips, clip_length, resolution, seed=seed, motion_scale=motion_scale
        )
    if kind == "procedural_complex":
        motion_scale = float(data.get("motion_scale", 1.35))
        curated_test = bool(data.get("curated_test", False))
        return ProceduralComplexVideoDataset(
            num_clips,
            clip_length,
            resolution,
            seed=seed,
            motion_scale=motion_scale,
            curated_test=curated_test,
        )
    if kind == "pusht":
        return PushTVideoDataset(num_clips, clip_length, resolution, seed=seed)
    if kind == "synthetic":
        return SyntheticVideoDataset(num_clips, clip_length, resolution, seed=seed)
    raise ValueError(f"Unknown dataset: {kind!r}. Use procedural, procedural_complex, synthetic, or pusht.")
