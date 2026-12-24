"""Metacognitive gate: decide when the fast system should ask for slow help."""
from __future__ import annotations

import torch
from torch import nn


class MetacognitiveGate(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int = 128, n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        layers = []
        in_dim = feature_dim
        for _ in range(n_layers):
            layers += [nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout)]
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(features)).squeeze(-1)
