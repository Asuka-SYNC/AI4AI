"""Tiny numpy MLP policy used by the generational ecology prototype.

Evolution operates on the flattened parameter vector.  Keeping the policy in
numpy makes the evolutionary loop fast and independent of the torch world model;
a future version can evolve a policy over JEPA latents instead of the compact
sensor vector.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


class EcoPolicy:
    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 3,
        hidden_dim: int = 32,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        rng = rng or np.random.default_rng(0)
        self.shapes: List[Tuple[int, int]] = [
            (self.obs_dim, self.hidden_dim),
            (self.hidden_dim, self.hidden_dim),
            (self.hidden_dim, self.action_dim),
        ]
        params = []
        for i, (a, b) in enumerate(self.shapes):
            scale = np.sqrt(2.0 / a) if i < 2 else 0.1
            params.append(rng.normal(0, scale, (a, b)).astype(np.float32))
            params.append(np.zeros(b, dtype=np.float32))
        self.params = params

    # ------------------------------------------------------------------
    def flat(self) -> np.ndarray:
        return np.concatenate([p.reshape(-1) for p in self.params]).astype(np.float32)

    def set_flat(self, vector: np.ndarray) -> None:
        offset = 0
        new = []
        for shape in self.shapes:
            n = shape[0] * shape[1]
            new.append(np.asarray(vector[offset : offset + n], dtype=np.float32).reshape(shape))
            offset += n
            bias = shape[1]
            new.append(np.asarray(vector[offset : offset + bias], dtype=np.float32))
            offset += bias
        if offset != len(vector):
            raise ValueError(f"parameter vector length {len(vector)} != {offset}")
        self.params = new

    def forward(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        W1, b1, W2, b2, W3, b3 = self.params
        x = np.tanh(x @ W1 + b1)
        x = np.tanh(x @ W2 + b2)
        return np.tanh(x @ W3 + b3).astype(np.float32)

    def clone(self) -> "EcoPolicy":
        p = EcoPolicy(self.obs_dim, self.action_dim, self.hidden_dim, rng=np.random.default_rng(0))
        p.set_flat(self.flat().copy())
        return p
