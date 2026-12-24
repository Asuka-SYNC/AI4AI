"""Larger numpy MLP policy for the 3-D gridworld curriculum."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


class CoopPolicy:
    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 9,
        hidden_dim: int = 256,
        n_layers: int = 2,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        rng = rng or np.random.default_rng(0)
        dims = [self.obs_dim] + [self.hidden_dim] * self.n_layers + [self.action_dim]
        self.shapes: List[Tuple[int, int]] = list(zip(dims[:-1], dims[1:]))
        params = []
        for i, (a, b) in enumerate(self.shapes):
            scale = np.sqrt(2.0 / a) if i < len(self.shapes) - 1 else 0.1
            params.append(rng.normal(0, scale, (a, b)).astype(np.float32))
            params.append(np.zeros(b, dtype=np.float32))
        self.params = params

    def flat(self) -> np.ndarray:
        return np.concatenate([p.reshape(-1) for p in self.params]).astype(np.float32)

    def set_flat(self, vector: np.ndarray) -> None:
        offset = 0
        new = []
        for shape in self.shapes:
            n = shape[0] * shape[1]
            new.append(np.asarray(vector[offset : offset + n], dtype=np.float32).reshape(shape))
            offset += n
            b = shape[1]
            new.append(np.asarray(vector[offset : offset + b], dtype=np.float32))
            offset += b
        if offset != len(vector):
            raise ValueError(f"parameter vector length {len(vector)} != {offset}")
        self.params = new

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        for i in range(self.n_layers):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            x = np.tanh(x @ W + b)
        W, b = self.params[2 * self.n_layers], self.params[2 * self.n_layers + 1]
        return x @ W + b

    def act(self, obs: np.ndarray) -> int:
        return int(np.argmax(self.logits(obs)))
