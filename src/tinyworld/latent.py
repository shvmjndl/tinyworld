from __future__ import annotations

import torch
import torch.nn as nn


class LatentPatchEmbed(nn.Module):
    """Patchify VAE latents and project to model dimension."""

    def __init__(
        self,
        latent_channels: int,
        patch_size: int,
        d_model: int,
        max_spatial_patches: int,
        max_frames: int,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            latent_channels,
            d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.spatial_pos = nn.Parameter(torch.zeros(1, max_spatial_patches, d_model))
        self.temporal_pos = nn.Parameter(torch.zeros(1, max_frames, d_model))
        nn.init.trunc_normal_(self.spatial_pos, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """[B, T, C, H, W] -> [B, T, N, D]"""
        b, t, c, h, w = latents.shape
        x = latents.reshape(b * t, c, h, w)
        x = self.proj(x)
        _, d, gh, gw = x.shape
        n = gh * gw
        x = x.flatten(2).transpose(1, 2).reshape(b, t, n, d)

        if n > self.spatial_pos.shape[1]:
            raise ValueError(
                f"Need {n} spatial patches but positional table holds "
                f"{self.spatial_pos.shape[1]}. Increase resolution or patch_size."
            )
        if t > self.temporal_pos.shape[1]:
            raise ValueError(
                f"Clip has {t} frames but temporal positional table holds "
                f"{self.temporal_pos.shape[1]}."
            )

        x = x + self.spatial_pos[:, :n]
        x = x + self.temporal_pos[:, :t].unsqueeze(2)
        return x


class LatentPatchHead(nn.Module):
    """Project tokens back to latent patches."""

    def __init__(
        self,
        d_model: int,
        latent_channels: int,
        patch_size: int,
        grid_h: int,
        grid_w: int,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.out_dim = latent_channels * patch_size * patch_size
        self.proj = nn.Linear(d_model, self.out_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """[B, N, D] -> [B, C, H, W]"""
        b, n, _ = tokens.shape
        expected = self.grid_h * self.grid_w
        if n != expected:
            raise ValueError(f"Expected {expected} tokens, got {n}")

        x = self.proj(tokens)
        c = self.out_dim // (self.patch_size * self.patch_size)
        x = x.reshape(b, self.grid_h, self.grid_w, c, self.patch_size, self.patch_size)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        h = self.grid_h * self.patch_size
        w = self.grid_w * self.patch_size
        return x.reshape(b, c, h, w)
