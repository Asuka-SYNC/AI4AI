"""Shared leader/follower policy with 12 continuous communication channels."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


class CoopCommPolicy:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int = 9,
        n_messages: int = 12,
        hidden_dim: int = 128,
        n_layers: int = 2,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.n_messages = int(n_messages)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.out_dim = self.n_actions + self.n_messages
        rng = rng or np.random.default_rng(0)
        dims = [self.obs_dim] + [self.hidden_dim] * self.n_layers + [self.out_dim]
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

    def _raw(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        for i in range(self.n_layers):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            x = np.tanh(x @ W + b)
        W, b = self.params[2 * self.n_layers], self.params[2 * self.n_layers + 1]
        return x @ W + b

    def act(self, obs: np.ndarray):
        raw = self._raw(obs)
        action = int(np.argmax(raw[: self.n_actions]))
        message = np.tanh(raw[self.n_actions :]).astype(np.float32)
        return action, message

    def act_batch(self, observations: np.ndarray):
        actions, messages = [], []
        for obs in observations:
            a, m = self.act(obs)
            actions.append(a)
            messages.append(m)
        return np.array(actions, dtype=np.int64), np.stack(messages, axis=0)
