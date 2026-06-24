"""Pre-compute VAE latents so training skips encode each step."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from tinyworld.vae import FrozenLatentVAE


class LatentDataset(Dataset):
    """In-memory latent clips [T, C, H, W]."""

    def __init__(self, latents: torch.Tensor):
        self.latents = latents

    def __len__(self) -> int:
        return self.latents.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.latents[idx]


@torch.no_grad()
def build_latent_cache(
    vae: FrozenLatentVAE,
    dataset: Dataset,
    device: torch.device,
    batch_size: int = 16,
    frame_chunk: int = 8,
    desc: str = "Caching latents",
) -> torch.Tensor:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    chunks: list[torch.Tensor] = []
    for video in tqdm(loader, desc=desc):
        latents = vae.encode(video.to(device), frame_chunk=frame_chunk)
        chunks.append(latents.cpu())
        if device.type == "mps":
            torch.mps.empty_cache()
    return torch.cat(chunks, dim=0)
