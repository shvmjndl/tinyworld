from __future__ import annotations

import torch
import torch.nn as nn
from diffusers import AutoencoderKL


class FrozenLatentVAE(nn.Module):
    """Wrap a pretrained Stable Diffusion VAE; encode/decode only, no gradients."""

    def __init__(self, model_id: str = "stabilityai/sd-vae-ft-mse", scale_factor: float = 0.18215):
        super().__init__()
        self.vae = AutoencoderKL.from_pretrained(model_id)
        self.scale_factor = scale_factor
        for p in self.vae.parameters():
            p.requires_grad = False
        self.vae.eval()

    @property
    def latent_channels(self) -> int:
        return int(self.vae.config.latent_channels)

    @property
    def downsample(self) -> int:
        return 2 ** (len(self.vae.config.block_out_channels) - 1)

    def _cast(self, x: torch.Tensor) -> torch.Tensor:
        dtype = next(self.vae.parameters()).dtype
        if x.dtype != dtype:
            x = x.to(dtype=dtype)
        return x

    @torch.no_grad()
    def encode(self, video: torch.Tensor, frame_chunk: int = 8) -> torch.Tensor:
        """RGB video [B, T, 3, H, W] in [-1, 1] -> latents [B, T, C, h, w] (float32)."""
        b, t, c, h, w = video.shape
        chunks: list[torch.Tensor] = []
        for start in range(0, t, frame_chunk):
            end = min(start + frame_chunk, t)
            tc = end - start
            x = self._cast(video[:, start:end].reshape(b * tc, c, h, w))
            latents = self.vae.encode(x).latent_dist.sample()
            latents = latents.float() * self.scale_factor
            _, lc, lh, lw = latents.shape
            chunks.append(latents.reshape(b, tc, lc, lh, lw))
        return torch.cat(chunks, dim=1)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents [B, T, C, h, w] -> RGB [B, T, 3, H, W] in [-1, 1]."""
        b, t, c, h, w = latents.shape
        x = self._cast((latents.reshape(b * t, c, h, w) / self.scale_factor))
        rgb = self.vae.decode(x).sample.clamp(-1, 1).float()
        _, rc, rh, rw = rgb.shape
        return rgb.reshape(b, t, rc, rh, rw)
