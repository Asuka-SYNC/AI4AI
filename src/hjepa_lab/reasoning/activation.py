"""Dynamic activation memory and fast attention/retrieval.

This module is a deliberately small, inspectable prototype of the "activated
memory" picture: every slot has content, activation, urgency, confidence,
timestamp and source.  New events raise activation; old activation decays; a
lightweight attention controller selects which slots enter the slow workspace.
It is designed to be trained later, but the first version uses transparent
hand-set weights so that the control path can be tested before RL.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple
import heapq
import math

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Event:
    """An external or internal event entering the system."""

    type: str
    payload: Any = None
    key: Optional[torch.Tensor] = None
    priority: float = 0.0
    urgency: float = 0.0
    source: str = "external"
    timestamp: float = 0.0
    confidence: float = 1.0


class EventQueue:
    """Priority queue for interrupts and external events."""

    def __init__(self) -> None:
        self._heap: List[Tuple[float, int, Event]] = []
        self._counter = 0

    def push(self, event: Event) -> None:
        # Higher priority first; stable order for ties.
        heapq.heappush(self._heap, (-float(event.priority), self._counter, event))
        self._counter += 1

    def pop(self) -> Event:
        if not self._heap:
            raise IndexError("empty event queue")
        return heapq.heappop(self._heap)[2]

    def peek(self) -> Optional[Event]:
        return self._heap[0][2] if self._heap else None

    def __len__(self) -> int:
        return len(self._heap)


def fourier_features(x: torch.Tensor, n_freqs: int = 8) -> torch.Tensor:
    """Deterministic positional/instruction features for 2-D coordinates."""
    x = torch.as_tensor(x, dtype=torch.float32).reshape(-1)
    feats = []
    for f in range(n_freqs):
        w = (2.0 ** f) * math.pi
        feats.append(torch.sin(w * x))
        feats.append(torch.cos(w * x))
    out = torch.cat(feats, dim=0)
    return F.normalize(out, dim=0)


class ActivationMemory:
    """Tensor-backed associative memory with activation dynamics.

    Each slot stores a key and a value (often a JEPA latent), plus metadata.
    Activation is increased by event priority/urgency and novelty, then decays
    over time.  The memory is intentionally small and non-differentiable; it is
    a working-memory cache, not the learned world model.
    """

    FEATURE_NAMES = ["similarity", "activation", "urgency", "confidence", "recency", "novelty"]

    def __init__(
        self,
        key_dim: int,
        value_dim: Optional[int] = None,
        capacity: int = 2048,
        decay_rate: float = 0.15,
        recency_tau: float = 8.0,
        novelty_weight: float = 0.25,
    ) -> None:
        self.key_dim = int(key_dim)
        self.value_dim = value_dim
        self.capacity = int(capacity)
        self.decay_rate = float(decay_rate)
        self.recency_tau = float(recency_tau)
        self.novelty_weight = float(novelty_weight)
        self.keys: List[torch.Tensor] = []
        self.values: List[torch.Tensor] = []
        self.payloads: List[Any] = []
        self.sources: List[str] = []
        self.activations: List[float] = []
        self.urgency: List[float] = []
        self.confidence: List[float] = []
        self.timestamps: List[float] = []
        self.last_update: List[float] = []
        self.novelty: List[float] = [1.0] * 0

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.keys)

    def _normalise(self, key: torch.Tensor) -> torch.Tensor:
        key = torch.as_tensor(key, dtype=torch.float32).reshape(-1)
        if key.numel() != self.key_dim:
            raise ValueError(f"key dim {key.numel()} != {self.key_dim}")
        return F.normalize(key, dim=0)

    def similarity(self, query: torch.Tensor) -> torch.Tensor:
        q = self._normalise(query)
        if not self.keys:
            return torch.zeros(0)
        keys = torch.stack([self._normalise(k) for k in self.keys], dim=0)
        return keys @ q

    def recency(self, now: float) -> torch.Tensor:
        ts = torch.tensor(self.timestamps, dtype=torch.float32)
        return torch.exp(-(float(now) - ts).clamp_min(0.0) / max(self.recency_tau, 1e-6))

    def features(self, query: torch.Tensor, now: float) -> torch.Tensor:
        sim = self.similarity(query)
        n = len(self)
        if n == 0:
            return torch.zeros(0, len(self.FEATURE_NAMES))
        act = torch.tensor(self.activations, dtype=torch.float32)
        urg = torch.tensor(self.urgency, dtype=torch.float32)
        conf = torch.tensor(self.confidence, dtype=torch.float32)
        rec = self.recency(now)
        nov = torch.tensor(self.novelty, dtype=torch.float32)
        return torch.stack([sim, act, urg, conf, rec, nov], dim=-1)

    # ------------------------------------------------------------------
    def add(
        self,
        key: torch.Tensor,
        value: Optional[torch.Tensor] = None,
        payload: Any = None,
        source: str = "observation",
        priority: float = 0.0,
        urgency: float = 0.0,
        confidence: float = 1.0,
        timestamp: float = 0.0,
        novelty: Optional[float] = None,
    ) -> int:
        key_n = self._normalise(key)
        if value is None:
            value = key_n.clone()
        value_t = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
        if novelty is None:
            if self.keys:
                novelty = float(1.0 - torch.max(self.similarity(key_n)).item())
            else:
                novelty = 1.0
        novelty = float(max(0.0, min(1.0, novelty)))
        activation = float(priority + urgency + self.novelty_weight * novelty)
        self.keys.append(key_n)
        self.values.append(value_t)
        self.payloads.append(payload)
        self.sources.append(source)
        self.activations.append(activation)
        self.urgency.append(float(urgency))
        self.confidence.append(float(confidence))
        self.timestamps.append(float(timestamp))
        self.last_update.append(float(timestamp))
        self.novelty.append(novelty)
        if len(self.keys) > self.capacity:
            # Evict the weakest slot; indices in checkpoints are invalidated, so
            # the demo keeps capacity generously large.
            idx = min(range(len(self.keys)), key=lambda i: self.activations[i])
            self.remove(idx)
            return len(self.keys) - 1
        return len(self.keys) - 1

    def remove(self, index: int) -> None:
        for attr in ("keys", "values", "payloads", "sources", "activations", "urgency", "confidence", "timestamps", "last_update", "novelty"):
            getattr(self, attr).pop(index)

    def decay(self, now: float) -> None:
        for i in range(len(self.keys)):
            dt = max(0.0, float(now) - self.last_update[i])
            self.activations[i] *= math.exp(-self.decay_rate * dt)
            self.last_update[i] = float(now)

    def boost(self, index: int, amount: float) -> None:
        self.activations[index] += float(amount)

    def get(self, index: int):
        return {
            "key": self.keys[index],
            "value": self.values[index],
            "payload": self.payloads[index],
            "source": self.sources[index],
            "activation": self.activations[index],
            "urgency": self.urgency[index],
            "confidence": self.confidence[index],
            "timestamp": self.timestamps[index],
            "novelty": self.novelty[index],
        }

    def indices_by_source(self, source: str) -> List[int]:
        return [i for i, s in enumerate(self.sources) if s == source]


class AttentionController(nn.Module):
    """Fast feature-based attention over ActivationMemory.

    The weights are trainable; with no training they implement a transparent
    preference for content similarity, activation, urgency and confidence.
    """

    def __init__(self, weights: Optional[Sequence[float]] = None, temperature: float = 0.08):
        super().__init__()
        default = [1.5, 0.6, 0.8, 0.3, 0.2, 0.2]
        if weights is None:
            weights = default
        if len(weights) != len(ActivationMemory.FEATURE_NAMES):
            raise ValueError("attention weights must match feature names")
        self.weights = nn.Parameter(torch.tensor(weights, dtype=torch.float32))
        self.temperature = float(temperature)

    def scores(self, memory: ActivationMemory, query: torch.Tensor, now: float) -> torch.Tensor:
        feats = memory.features(query, now)
        if feats.shape[0] == 0:
            return torch.zeros(0)
        return feats @ self.weights

    def probabilities(self, memory: ActivationMemory, query: torch.Tensor, now: float) -> torch.Tensor:
        scores = self.scores(memory, query, now)
        if scores.numel() == 0:
            return scores
        return torch.softmax(scores / max(self.temperature, 1e-4), dim=0)
