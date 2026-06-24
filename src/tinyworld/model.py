from __future__ import annotations

import torch
import torch.nn as nn

from tinyworld.latent import LatentPatchEmbed, LatentPatchHead


class SpatialAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*T, N, D]
        y, _ = self.attn(x, x, x, need_weights=False)
        return self.norm(x + y)


class TemporalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, causal: bool = True):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.causal = causal

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*N, T, D]
        attn_mask = None
        if self.causal:
            t = x.shape[1]
            attn_mask = torch.triu(
                torch.full((t, t), float("-inf"), device=x.device),
                diagonal=1,
            )
        y, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        return self.norm(x + y)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(d_model * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.net(x))


class STBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, causal: bool = True):
        super().__init__()
        self.spatial = SpatialAttention(d_model, n_heads, dropout)
        self.temporal = TemporalAttention(d_model, n_heads, dropout, causal=causal)
        self.ffn = FeedForward(d_model, dropout=dropout)

    def forward(self, x: torch.Tensor, batch_size: int, n_frames: int, n_tokens: int) -> torch.Tensor:
        # x: [B, T, N, D]
        bt, n, d = batch_size * n_frames, n_tokens, x.shape[-1]
        xs = x.reshape(bt, n, d)
        xs = self.spatial(xs)
        x = xs.reshape(batch_size, n_frames, n, d)

        bn = batch_size * n_tokens
        xt = x.permute(0, 2, 1, 3).reshape(bn, n_frames, d)
        xt = self.temporal(xt)
        x = xt.reshape(batch_size, n_tokens, n_frames, d).permute(0, 2, 1, 3)

        return self.ffn(x)


class LatentWorldModel(nn.Module):
    """
    Spatiotemporal transformer over VAE latent patches.
    Trained with next-frame latent prediction (causal temporal attention).
    """

    def __init__(
        self,
        latent_channels: int = 4,
        latent_h: int = 8,
        latent_w: int = 8,
        clip_length: int = 8,
        patch_size: int = 2,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 8,
        dropout: float = 0.0,
        causal: bool = True,
        predict_delta: bool = False,
    ):
        super().__init__()
        if latent_h % patch_size or latent_w % patch_size:
            raise ValueError("Latent spatial size must be divisible by patch_size")

        self.latent_h = latent_h
        self.latent_w = latent_w
        self.clip_length = clip_length
        self.patch_size = patch_size
        self.predict_delta = predict_delta
        self.grid_h = latent_h // patch_size
        self.grid_w = latent_w // patch_size
        self.n_tokens = self.grid_h * self.grid_w

        max_spatial = self.n_tokens
        self.embed = LatentPatchEmbed(
            latent_channels=latent_channels,
            patch_size=patch_size,
            d_model=d_model,
            max_spatial_patches=max_spatial,
            max_frames=clip_length,
        )
        self.blocks = nn.ModuleList(
            [
                STBlock(d_model, n_heads, dropout, causal=causal)
                for _ in range(n_layers)
            ]
        )
        self.head = LatentPatchHead(
            d_model=d_model,
            latent_channels=latent_channels,
            patch_size=patch_size,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
        )

    def _encode(self, latents: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = latents.shape
        x = self.embed(latents)
        for block in self.blocks:
            x = block(x, batch_size=b, n_frames=t, n_tokens=self.n_tokens)
        return x

    def _raw_head_outputs(self, x: torch.Tensor, t: int) -> torch.Tensor:
        outs = [self.head(x[:, ti]) for ti in range(t - 1)]
        return torch.stack(outs, dim=1)

    def prediction_target(self, latents: torch.Tensor) -> torch.Tensor:
        """Training target aligned with forward() output."""
        if self.predict_delta:
            return latents[:, 1:] - latents[:, :-1]
        return latents[:, 1:]

    def to_next_latents(self, latents: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        """Convert raw head output to absolute next-frame latents."""
        if self.predict_delta:
            return latents[:, :-1] + raw
        return raw

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """
        latents: [B, T, C, H, W]
        returns raw head outputs [B, T-1, C, H, W]:
          absolute next latents, or per-frame deltas if predict_delta=True.
        """
        b, t, c, h, w = latents.shape
        if t < 2:
            raise ValueError("Need at least 2 frames for next-frame prediction")
        x = self._encode(latents)
        return self._raw_head_outputs(x, t)

    @torch.no_grad()
    def predict_next_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Absolute next-frame latents [B, T-1, C, H, W]."""
        return self.to_next_latents(latents, self.forward(latents))

    def rollout_train(
        self,
        context_latents: torch.Tensor,
        steps: int,
        *,
        detach_history: bool = False,
    ) -> torch.Tensor:
        """Differentiable short rollout for training (matches inference loop).

        With detach_history=True, only backprop through the latest step (truncated
        BPTT) — much lower memory when steps > 1 on unified-memory GPUs.
        """
        seq = context_latents
        for _ in range(steps):
            window = seq[:, -self.clip_length :]
            if detach_history:
                window = window.detach()
            x = self._encode(window)
            raw = self.head(x[:, -1])
            if self.predict_delta:
                base = seq[:, -1].detach() if detach_history else seq[:, -1]
                next_latent = (base + raw).unsqueeze(1)
            else:
                next_latent = raw.unsqueeze(1)
            if detach_history:
                seq = torch.cat([seq.detach(), next_latent], dim=1)
            else:
                seq = torch.cat([seq, next_latent], dim=1)
        return seq

    @torch.no_grad()
    def rollout(
        self,
        context_latents: torch.Tensor,
        steps: int,
    ) -> torch.Tensor:
        """
        Autoregressively predict `steps` future latents.
        context_latents: [B, T_ctx, C, H, W]
        returns: [B, T_ctx + steps, C, H, W]
        """
        self.eval()
        return self.rollout_train(context_latents, steps)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model_from_config(cfg: dict, vae_downsample: int, resolution: int) -> LatentWorldModel:
    latent_h = resolution // vae_downsample
    latent_w = resolution // vae_downsample
    m = cfg["model"]
    return LatentWorldModel(
        latent_channels=4,
        latent_h=latent_h,
        latent_w=latent_w,
        clip_length=cfg["data"]["clip_length"],
        patch_size=m["patch_size"],
        d_model=m["d_model"],
        n_heads=m["n_heads"],
        n_layers=m["n_layers"],
        dropout=m.get("dropout", 0.0),
        causal=m.get("causal", True),
        predict_delta=m.get("predict_delta", False),
    )
