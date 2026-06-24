"""Single-object clips: circle / square / triangle, varied colors, bounce / fall / projectile."""

from __future__ import annotations

import random

import torch
from torch.utils.data import Dataset

PALETTE: list[tuple[float, float, float]] = [
    (0.10, 0.55, 0.95),   # blue
    (0.95, 0.22, 0.22),   # red
    (0.25, 0.88, 0.35),   # green
    (0.98, 0.62, 0.12),   # orange
    (0.72, 0.35, 0.95),   # purple
    (0.98, 0.88, 0.20),   # yellow
    (0.20, 0.90, 0.90),   # cyan
    (0.95, 0.45, 0.65),   # pink
]

BG = (-0.90, -0.88, -0.86)
WALL = (0.40, 0.42, 0.46)
MARGIN = 0.06


class ProceduralVideoDataset(Dataset):
    """
    Exactly one shape per clip on a dark background with thin wall border.
    Scene types: bounce (elastic walls), fall (drop + floor), projectile (arc + gravity).
    """

    SHAPES = ("circle", "square", "triangle")
    SCENES = ("bounce", "fall", "projectile")

    def __init__(
        self,
        num_clips: int,
        clip_length: int = 8,
        resolution: int = 64,
        seed: int = 0,
        trail_decay: float = 0.82,
        motion_scale: float = 1.0,
    ):
        self.num_clips = num_clips
        self.clip_length = clip_length
        self.resolution = resolution
        self.rng = random.Random(seed)
        self.trail_decay = trail_decay
        self.motion_scale = motion_scale
        yy, xx = torch.meshgrid(
            torch.linspace(0, 1, resolution),
            torch.linspace(0, 1, resolution),
            indexing="ij",
        )
        self.xx = xx
        self.yy = yy

    def __len__(self) -> int:
        return self.num_clips

    def _rng_for(self, idx: int) -> random.Random:
        return random.Random(self.rng.randint(0, 2**31 - 1) ^ (idx * 7919))

    def _bounds(self, size: float) -> tuple[float, float]:
        lo = MARGIN + size
        hi = 1.0 - MARGIN - size
        return lo, hi

    def _init_object(self, idx: int) -> dict:
        rng = self._rng_for(idx)
        # Spread shape / color / scene across clips (test indices 9000+ all differ)
        shape = self.SHAPES[idx % len(self.SHAPES)]
        color = PALETTE[(idx * 7 + 3) % len(PALETTE)]
        scene = self.SCENES[(idx * 11 + 1) % len(self.SCENES)]
        size = rng.uniform(0.08, 0.14)
        lo, hi = self._bounds(size)
        mid = (lo + hi) * 0.5

        if scene == "bounce":
            # Start near a wall, move toward opposite wall — guaranteed wall hit
            edge = rng.choice(("left", "right", "top", "bottom"))
            speed = rng.uniform(0.14, 0.22)
            jitter = rng.uniform(-0.04, 0.04)
            if edge == "left":
                x, y, vx, vy = lo + 0.01, mid + jitter, speed, jitter
            elif edge == "right":
                x, y, vx, vy = hi - 0.01, mid + jitter, -speed, jitter
            elif edge == "top":
                x, y, vx, vy = mid + jitter, lo + 0.01, jitter, speed
            else:
                x, y, vx, vy = mid + jitter, hi - 0.01, jitter, -speed
            g = 0.0
        elif scene == "fall":
            # Drop from top with slight horizontal drift
            x = rng.uniform(mid - 0.15, mid + 0.15)
            y = lo + rng.uniform(0.0, 0.08)
            vx = rng.uniform(-0.03, 0.03)
            vy = rng.uniform(0.0, 0.02)
            g = rng.uniform(0.018, 0.030)
        else:
            # Projectile: launch from lower-left or lower-right, arc up then down
            from_left = rng.choice((True, False))
            x = lo + rng.uniform(0.02, 0.12) if from_left else hi - rng.uniform(0.02, 0.12)
            y = hi - rng.uniform(0.05, 0.18)
            vx = rng.uniform(0.10, 0.18) if from_left else rng.uniform(-0.18, -0.10)
            vy = rng.uniform(-0.22, -0.14)
            g = rng.uniform(0.016, 0.026)

        s = self.motion_scale
        return {
            "shape": shape,
            "color": color,
            "scene": scene,
            "x": x,
            "y": y,
            "vx": vx * s,
            "vy": vy * s,
            "size": size,
            "g": g * s,
            "restitution": rng.uniform(0.88, 0.96),
        }

    def _reflect_walls(self, obj: dict) -> None:
        lo, hi = self._bounds(obj["size"])
        r = obj["restitution"]
        if obj["x"] < lo:
            obj["x"] = lo
            obj["vx"] = abs(obj["vx"]) * r
        if obj["x"] > hi:
            obj["x"] = hi
            obj["vx"] = -abs(obj["vx"]) * r
        if obj["y"] < lo:
            obj["y"] = lo
            obj["vy"] = abs(obj["vy"]) * r
        if obj["y"] > hi:
            obj["y"] = hi
            obj["vy"] = -abs(obj["vy"]) * r

    def _step(self, obj: dict) -> None:
        if obj["scene"] in ("fall", "projectile"):
            obj["vy"] += obj["g"]
        obj["x"] += obj["vx"]
        obj["y"] += obj["vy"]
        self._reflect_walls(obj)

    def _stamp_walls(self, canvas: torch.Tensor) -> None:
        px = 1.0 / self.resolution
        t = max(2.0 * px, 0.006)
        for c in range(3):
            top = (self.yy < MARGIN + t).float()
            bot = (self.yy > 1.0 - MARGIN - t).float()
            left = (self.xx < MARGIN + t).float()
            right = (self.xx > 1.0 - MARGIN - t).float()
            edge = torch.clamp(top + bot + left + right, 0.0, 1.0)
            canvas[c] = canvas[c] * (1 - edge) + WALL[c] * edge

    def _stamp_circle(self, canvas: torch.Tensor, obj: dict) -> None:
        cx, cy, r = obj["x"], obj["y"], obj["size"]
        color = obj["color"]
        dist = torch.sqrt((self.xx - cx) ** 2 + (self.yy - cy) ** 2 + 1e-8)
        px = 1.0 / self.resolution
        fill = torch.clamp((r - dist) / px + 0.5, 0.0, 1.0)
        for c in range(3):
            canvas[c] = canvas[c] * (1 - fill) + color[c] * fill

    def _stamp_square(self, canvas: torch.Tensor, obj: dict) -> None:
        cx, cy, h = obj["x"], obj["y"], obj["size"]
        color = obj["color"]
        px = 1.0 / self.resolution
        ax = torch.clamp((h - (self.xx - cx).abs()) / px + 0.5, 0.0, 1.0)
        ay = torch.clamp((h - (self.yy - cy).abs()) / px + 0.5, 0.0, 1.0)
        fill = ax * ay
        for c in range(3):
            canvas[c] = canvas[c] * (1 - fill) + color[c] * fill

    def _stamp_triangle(self, canvas: torch.Tensor, obj: dict) -> None:
        cx, cy, s = obj["x"], obj["y"], obj["size"]
        color = obj["color"]
        x0, y0 = cx, cy - s
        x1, y1 = cx - s * 0.866, cy + s * 0.5
        x2, y2 = cx + s * 0.866, cy + s * 0.5

        def edge(pxx: torch.Tensor, pyy: torch.Tensor, ax: float, ay: float, bx: float, by: float) -> torch.Tensor:
            return (pxx - ax) * (by - ay) - (pyy - ay) * (bx - ax)

        e0 = edge(self.xx, self.yy, x0, y0, x1, y1)
        e1 = edge(self.xx, self.yy, x1, y1, x2, y2)
        e2 = edge(self.xx, self.yy, x2, y2, x0, y0)
        inside = (e0 >= 0) & (e1 >= 0) & (e2 >= 0)
        for c in range(3):
            canvas[c] = torch.where(inside, torch.full_like(canvas[c], color[c]), canvas[c])

    def _stamp_shape(self, canvas: torch.Tensor, obj: dict) -> None:
        if obj["shape"] == "circle":
            self._stamp_circle(canvas, obj)
        elif obj["shape"] == "square":
            self._stamp_square(canvas, obj)
        else:
            self._stamp_triangle(canvas, obj)

    def _render(self, obj: dict) -> torch.Tensor:
        canvas = torch.tensor(BG, dtype=torch.float32).view(3, 1, 1).expand(
            3, self.resolution, self.resolution
        ).clone()
        self._stamp_walls(canvas)
        self._stamp_shape(canvas, obj)
        return canvas

    def __getitem__(self, idx: int) -> torch.Tensor:
        obj = self._init_object(idx)
        frames: list[torch.Tensor] = []
        for _ in range(self.clip_length):
            frames.append(self._render(obj).clamp(-1, 1).clone())
            self._step(obj)
        return torch.stack(frames, dim=0)
