"""A persistent, interruptible reasoning workspace over activation memory.

The workspace:
  * receives external events;
  * asks the fast attention controller which memory slots to read;
  * runs iterative evidence accumulation over candidate goals;
  * can be interrupted, checkpointed and resumed;
  * commits a goal/decision.

It is deliberately separate from JEPA: JEPA is queried through an oracle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import copy
import torch

from .activation import ActivationMemory, AttentionController, Event


@dataclass
class WorkspaceState:
    query: torch.Tensor
    target: Optional[torch.Tensor]
    hypotheses: Dict[int, float]
    step_count: int
    event: Optional[Event]


class ReasoningWorkspace:
    def __init__(
        self,
        memory: ActivationMemory,
        attention: AttentionController,
        verifier: Optional[Callable[[torch.Tensor, torch.Tensor], float]] = None,
        top_k: int = 4,
        threshold: float = 0.8,
        max_steps: int = 4,
        min_steps: int = 1,
        verifier_weight: float = 0.6,
        temperature: float = 0.08,
    ) -> None:
        self.memory = memory
        self.attention = attention
        self.verifier = verifier
        self.top_k = int(top_k)
        self.threshold = float(threshold)
        self.max_steps = int(max_steps)
        self.min_steps = int(min_steps)
        self.verifier_weight = float(verifier_weight)
        self.temperature = float(temperature)

        self.status = "idle"
        self.query: Optional[torch.Tensor] = None
        self.target: Optional[torch.Tensor] = None
        self.hypotheses: Dict[int, float] = {}
        self.step_count = 0
        self.active_event: Optional[Event] = None
        self.checkpoints: List[WorkspaceState] = []
        self.last_commit: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    def _goal_indices(self) -> List[int]:
        idx = self.memory.indices_by_source("goal")
        return idx if idx else list(range(len(self.memory)))

    def _posterior(self, query: torch.Tensor, target: Optional[torch.Tensor], now: float, goal_indices: List[int]):
        if not goal_indices:
            return torch.zeros(0), []
        scores = self.attention.scores(self.memory, query, now)
        logits = scores[goal_indices] / max(self.temperature, 1e-4)
        if self.verifier is not None and target is not None:
            v = []
            for i in goal_indices:
                try:
                    score = float(self.verifier(self.memory.values[i], target))
                except Exception:
                    score = 0.0
                v.append(score)
            logits = logits + self.verifier_weight * torch.tensor(v, dtype=logits.dtype, device=logits.device)
        probs = torch.softmax(logits, dim=0)
        return probs, goal_indices

    def _set_hypotheses(self, probs: torch.Tensor, indices: List[int]) -> None:
        self.hypotheses = {int(i): float(p) for i, p in zip(indices, probs.detach().cpu())}

    # ------------------------------------------------------------------
    def start_instruction(self, query: torch.Tensor, target: Optional[torch.Tensor], event: Optional[Event], now: float) -> None:
        self.query = query.detach().clone()
        self.target = None if target is None else target.detach().clone()
        self.active_event = event
        self.step_count = 0
        self.status = "thinking"
        goal_indices = self._goal_indices()
        probs, indices = self._posterior(self.query, self.target, now, goal_indices)
        self._set_hypotheses(probs, indices)

    def checkpoint(self) -> None:
        if self.status == "thinking" and self.query is not None:
            self.checkpoints.append(
                WorkspaceState(
                    query=self.query.clone(),
                    target=None if self.target is None else self.target.clone(),
                    hypotheses=dict(self.hypotheses),
                    step_count=self.step_count,
                    event=self.active_event,
                )
            )

    def resume(self, now: float) -> bool:
        if not self.checkpoints:
            return False
        state = self.checkpoints.pop()
        self.query = state.query
        self.target = state.target
        self.hypotheses = state.hypotheses
        self.step_count = state.step_count
        self.active_event = state.event
        self.status = "thinking"
        return True

    # ------------------------------------------------------------------
    def handle_event(self, event: Event, now: float) -> Dict[str, Any]:
        """Handle an external event.  High-priority instructions interrupt."""
        self.memory.decay(now)
        if event.key is not None:
            value = None
            if isinstance(event.payload, dict) and torch.is_tensor(event.payload.get("value")):
                value = event.payload["value"]
            self.memory.add(
                event.key,
                value=value,
                payload=event.payload,
                source=event.type,
                priority=event.priority,
                urgency=event.urgency,
                confidence=event.confidence,
                timestamp=now,
            )
        if event.type == "instruction":
            if self.status == "thinking":
                self.checkpoint()
            target = None
            if isinstance(event.payload, dict) and event.payload.get("target") is not None:
                target = torch.as_tensor(event.payload["target"], dtype=torch.float32)
            if event.key is None:
                raise ValueError("instruction event needs a key (query features)")
            self.start_instruction(event.key, target, event, now)
            return {"action": "start_instruction", "checkpointed": bool(self.checkpoints), "status": self.status}
        if event.type in ("danger", "reward", "alarm") and event.priority >= 0.8:
            if self.status == "thinking":
                self.checkpoint()
            self.status = "interrupted"
            return {"action": "interrupt", "status": self.status}
        return {"action": "ingest", "status": self.status}

    # ------------------------------------------------------------------
    def step(self, now: float) -> Optional[Dict[str, Any]]:
        if self.status != "thinking" or self.query is None:
            return None
        self.memory.decay(now)
        goal_indices = self._goal_indices()
        probs, indices = self._posterior(self.query, self.target, now, goal_indices)
        self._set_hypotheses(probs, indices)
        self.step_count += 1
        if probs.numel() == 0:
            return None
        top_pos = int(torch.argmax(probs).item())
        top_idx = indices[top_pos]
        top_prob = float(probs[top_pos].detach().cpu())
        if (top_prob >= self.threshold and self.step_count >= self.min_steps) or self.step_count >= self.max_steps:
            commit = {
                "index": int(top_idx),
                "value": self.memory.values[top_idx].detach().clone(),
                "target": None if self.target is None else self.target.detach().clone(),
                "confidence": top_prob,
                "steps": self.step_count,
                "interrupted_event": self.active_event,
            }
            self.last_commit = commit
            self.history.append(commit)
            self.status = "committed"
            self.active_event = None
            return commit
        return None

    def is_thinking(self) -> bool:
        return self.status == "thinking"
