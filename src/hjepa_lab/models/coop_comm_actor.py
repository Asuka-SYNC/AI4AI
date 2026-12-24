"""Torch actor used for imitation learning in the cooperative Stage-2 task."""
from __future__ import annotations

from torch import nn
import torch


class CoopCommActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        n_actions: int = 9,
        n_messages: int = 12,
        hidden_dim: int = 256,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.n_messages = int(n_messages)
        layers = []
        in_dim = self.obs_dim
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, self.n_actions + self.n_messages))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor):
        raw = self.net(obs)
        logits = raw[..., : self.n_actions]
        messages = torch.tanh(raw[..., self.n_actions :])
        return logits, messages
