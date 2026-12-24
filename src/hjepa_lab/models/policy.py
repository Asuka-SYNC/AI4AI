"""Goal-conditioned amortized policies (the fast action mapper)."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class GoalPolicy(nn.Module):
    """Maps (current latent, goal/subgoal latent) to an action chunk.

    A single MLP can ingest either a level-1 goal or an abstract level-2 goal,
    which is how we test the "high-level cognition sets a latent goal; the fast
    system fills in the actions" hypothesis.
    """

    def __init__(
        self,
        current_dim: int,
        goal_dim: int,
        action_dim: int,
        horizon: int = 4,
        hidden_dim: int = 256,
        n_layers: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.current_dim = int(current_dim)
        self.goal_dim = int(goal_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        layers = []
        in_dim = current_dim + goal_dim
        for _ in range(n_layers):
            layers += [nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout)]
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, horizon * action_dim)
        nn.init.zeros_(self.head.bias)

    def forward(self, current: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        x = torch.cat([current, goal], dim=-1)
        h = self.backbone(x)
        y = self.head(h)
        return torch.tanh(y).reshape(*y.shape[:-1], self.horizon, self.action_dim)


class PolicyEnsemble(nn.Module):
    """Optional ensemble wrapper for epistemic uncertainty estimates."""

    def __init__(self, policies: list[nn.Module]):
        super().__init__()
        self.policies = nn.ModuleList(policies)

    def forward(self, current: torch.Tensor, goal: torch.Tensor):
        outputs = torch.stack([p(current, goal) for p in self.policies], dim=0)
        return outputs.mean(dim=0), outputs.std(dim=0)
