"""Minimal stereo temporal world model for the object-permanence probe.

It is intentionally close to the JEPA pipeline: shared image encoders produce
latents, a causal transformer builds a temporal context, a JEPA-style head
predicts the next latent, and an object-state probe reads the object position
from the temporal representation.  The current version is action-free.
"""
from __future__ import annotations

import torch
from torch import nn

from .encoder import ConvEncoder


class StereoJEPA(nn.Module):
    def __init__(
        self,
        image_size: int = 64,
        embed_dim: int = 64,
        width: int = 16,
        n_layers: int = 2,
        n_heads: int = 4,
        mono: bool = False,
        max_len: int = 64,
    ) -> None:
        super().__init__()
        self.mono = bool(mono)
        self.encoder = ConvEncoder(image_size=image_size, embed_dim=embed_dim, width=width)
        self.fusion = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=2 * embed_dim,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.pos = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.pos_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, 3)
        )
        self.next_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim)
        )

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        # pixels: [B, T, 2, 3, H, W]
        b, t, v, c, h, w = pixels.shape
        if self.mono:
            left = pixels[:, :, 0]
            zl = self.encoder(left.reshape(b * t, c, h, w))
            zr = torch.zeros_like(zl)
        else:
            z = self.encoder(pixels.reshape(b * t * v, c, h, w))
            z = z.reshape(b, t, v, -1)
            zl, zr = z[:, :, 0], z[:, :, 1]
        fused = self.fusion(torch.cat([zl, zr], dim=-1))
        return fused.reshape(b, t, -1)

    def forward(self, pixels: torch.Tensor):
        z = self.encode(pixels)
        b, t, d = z.shape
        h = z + self.pos[:, :t]
        mask = torch.ones(t, t, device=z.device, dtype=torch.bool).triu(1)
        h = self.temporal(h, mask=mask)
        pos_pred = self.pos_head(h)
        next_pred = self.next_head(h[:, :-1]) if t > 1 else None
        return {"z": z, "h": h, "pos_pred": pos_pred, "next_pred": next_pred}
