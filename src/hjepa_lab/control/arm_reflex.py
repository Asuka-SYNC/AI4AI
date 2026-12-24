"""Minimal P1 fast reflex and P2 slow-workspace skeletons.

This is deliberately simple: the fast reflex is a force-limited joint-target
selector; the slow workspace can set/override the nominal target.  It is a
control-loop scaffold, not a learned policy or a JEPA-based planner.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ReflexState:
    target: np.ndarray
    hold: int = 0
    triggered: bool = False


class FastReflex:
    def __init__(
        self,
        home: Optional[np.ndarray] = None,
        approach: Optional[np.ndarray] = None,
        force_threshold: float = 100.0,
        hold_steps: int = 8,
    ) -> None:
        self.home = np.asarray(home if home is not None else [0.0, 0.0], dtype=np.float32)
        self.approach = np.asarray(approach if approach is not None else [0.6, 0.0], dtype=np.float32)
        self.force_threshold = float(force_threshold)
        self.hold_steps = int(hold_steps)
        self.state = ReflexState(target=self.home.copy())

    def reset(self) -> None:
        self.state = ReflexState(target=self.home.copy())

    def act(self, force_norm: float, slow_target: Optional[np.ndarray] = None) -> np.ndarray:
        base = self.approach if slow_target is None else np.asarray(slow_target, dtype=np.float32)
        if self.state.hold > 0:
            self.state.hold -= 1
            self.state.target = self.home.copy()
            self.state.triggered = True
            return self.state.target
        if force_norm > self.force_threshold:
            self.state.hold = max(0, self.hold_steps - 1)
            self.state.target = self.home.copy()
            self.state.triggered = True
        else:
            self.state.target = base.copy()
            self.state.triggered = False
        return self.state.target


class SlowWorkspace:
    """A tiny slow scheduler: selects a nominal target and can override the reflex."""

    def __init__(self, approach: Optional[np.ndarray] = None, home: Optional[np.ndarray] = None) -> None:
        self.approach = np.asarray(approach if approach is not None else [0.6, 0.0], dtype=np.float32)
        self.home = np.asarray(home if home is not None else [0.0, 0.0], dtype=np.float32)
        self.mode = "approach"

    def step(self, step: int, slow_interval: int = 80) -> np.ndarray:
        if (step // max(1, slow_interval)) % 2 == 0:
            self.mode = "approach"
        else:
            self.mode = "home"
        return self.approach if self.mode == "approach" else self.home
