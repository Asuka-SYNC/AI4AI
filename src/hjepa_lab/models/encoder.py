"""Observation and latent encoders for the JEPA testbed."""
from __future__ import annotations

import torch
from torch import nn


class ConvEncoder(nn.Module):
    """Small strided CNN for 48x48 RGB frames.

    The encoder is deliberately compact so the whole pipeline can be smoke-tested
    on CPU.  On a GPU, switch ``encoder.type`` to ``vit`` or increase widths.
    """

    def __init__(self, image_size: int = 48, embed_dim: int = 128, width: int = 32):
        super().__init__()
        self.image_size = image_size
        self.embed_dim = embed_dim
        c = width
        self.net = nn.Sequential(
            nn.Conv2d(3, c, 4, stride=2, padding=1),
            nn.GroupNorm(8, c), nn.SiLU(),
            nn.Conv2d(c, 2 * c, 4, stride=2, padding=1),
            nn.GroupNorm(8, 2 * c), nn.SiLU(),
            nn.Conv2d(2 * c, 4 * c, 4, stride=2, padding=1),
            nn.GroupNorm(8, 4 * c), nn.SiLU(),
            nn.Conv2d(4 * c, 4 * c, 4, stride=2, padding=1),
            nn.GroupNorm(8, 4 * c), nn.SiLU(),
        )
        # Four stride-2 convs: 48 -> 3, 32 -> 2, 64 -> 4.
        spatial = max(1, int(image_size) // 16)
        flat = 4 * c * spatial * spatial
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept [B, C, H, W] or [B, T, C, H, W].
        lead = x.shape[:-3]
        y = self.head(self.net(x.reshape(-1, *x.shape[-3:])))
        return y.reshape(*lead, -1)


class ViTEncoder(nn.Module):
    """Small ViT encoder (patch size 8, CLS token) for higher-fidelity runs."""

    def __init__(
        self,
        image_size: int = 48,
        patch_size: int = 8,
        embed_dim: int = 128,
        depth: int = 2,
        heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.n_patches = (image_size // patch_size) ** 2
        self.patch = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept [B, C, H, W] or [B, T, C, H, W].
        lead = x.shape[:-3]
        flat = x.reshape(-1, *x.shape[-3:])
        b = flat.shape[0]
        tok = self.patch(flat).flatten(2).transpose(1, 2)  # B, N, D
        cls = self.cls.expand(b, -1, -1)
        tok = torch.cat([cls, tok], dim=1) + self.pos[:, : 1 + tok.shape[1]]
        tok = self.encoder(tok)
        y = self.norm(tok[:, 0])
        return y.reshape(*lead, -1)


class LatentEncoder(nn.Module):
    """Pointwise encoder used by upper hierarchy levels (and goal latents)."""

    def __init__(self, input_dim: int, output_dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept [B, D] or [B, T, D] by flattening the leading dimensions.
        shape = x.shape[:-1]
        y = self.net(x.reshape(-1, x.shape[-1]))
        return y.reshape(*shape, -1)


def build_encoder(cfg: dict, image_size: int | None = None, embed_dim: int | None = None) -> nn.Module:
    enc_type = str(cfg.get("type", "cnn")).lower()
    embed_dim = int(embed_dim if embed_dim is not None else cfg.get("embed_dim", 128))
    if enc_type == "cnn":
        return ConvEncoder(
            image_size=int(image_size or cfg.get("image_size", 48)),
            embed_dim=embed_dim,
            width=int(cfg.get("width", 32)),
        )
    if enc_type == "vit":
        return ViTEncoder(
            image_size=int(image_size or cfg.get("image_size", 48)),
            patch_size=int(cfg.get("patch_size", 8)),
            embed_dim=embed_dim,
            depth=int(cfg.get("depth", 2)),
            heads=int(cfg.get("heads", 4)),
            mlp_ratio=float(cfg.get("mlp_ratio", 2.0)),
            dropout=float(cfg.get("dropout", 0.0)),
        )
    raise ValueError(f"unknown encoder type {enc_type!r}")
