"""A minimal grounded-instruction wrapper around EcoWorld.

The teacher utters two words, e.g. "kill red" or "kill purple".  The wrapper
turns the object word into a one-hot instruction vector and appends it to the
sensor observation.  Fitness rewards killing the instructed predator and
penalizes killing the wrong one.  The word therefore changes behavior only
through the agent's learned policy: language is part of the action/outcome loop.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .eco_world import EcoWorld, EcoWorldConfig


class GroundedInstructionKill:
    """Two stationary predators; teacher says kill red or kill purple."""

    WORDS = ("red", "purple")

    def __init__(
        self,
        max_steps: int = 80,
        image_size: int = 32,
        seed: int = 0,
        use_language: bool = True,
    ) -> None:
        self.use_language = bool(use_language)
        cfg = EcoWorldConfig(
            image_size=image_size,
            max_steps=max_steps,
            n_food=0,
            n_predators=2,
            n_stones=2,
            n_trees=0,
            fixed_kill_layout=False,
            predator_chase=False,
            predator_speed_scale=0.0,
            energy_decay=0.0,
            fitness_kill_weight=0.0,
        )
        self.env = EcoWorld(cfg, seed=seed)
        self.rng = np.random.default_rng(seed + 17)
        self.instruction = 0
        self.max_steps = int(max_steps)

    @property
    def obs_dim(self) -> int:
        return self.env.obs_dim + (2 if self.use_language else 0)

    def reset(self, instruction: Optional[int] = None, seed: Optional[int] = None) -> np.ndarray:
        self.env.reset(seed=seed)
        if instruction is None:
            instruction = int(self.rng.integers(0, 2))
        self.instruction = int(instruction) % 2
        # Deterministic, learnable two-predator layout.
        self.env.agent[:] = np.array([0.25, 0.50], dtype=np.float32)
        self.env.facing[:] = np.array([1.0, 0.0], dtype=np.float32)
        self.env.stones[0] = np.array([0.30, 0.50], dtype=np.float32)
        self.env.stones[1] = np.array([0.25, 0.25], dtype=np.float32)
        self.env.stone_alive[:] = True
        self.env.holding = False
        self.env.held_stone = -1
        self.env.projectiles = []
        self.env.predators[0] = np.array([0.65, 0.50], dtype=np.float32)
        self.env.predators[1] = np.array([0.50, 0.75], dtype=np.float32)
        self.env.predator_alive[:] = True
        self.env.predator_types[:] = np.array([0, 1], dtype=np.int64)
        self.env.predator_speed[:] = 0.0
        self.env.predator_vision[:] = 0.0
        self.env.predator_colors = [self.env.cfg.predator_types[int(t)][0] for t in self.env.predator_types]
        return self.observation()

    def observation(self) -> np.ndarray:
        obs = self.env.observation_vector()
        if self.use_language:
            onehot = np.zeros(2, dtype=np.float32)
            onehot[self.instruction] = 1.0
            obs = np.concatenate([obs, onehot], axis=0)
        return obs.astype(np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        _, reward, done, info = self.env.step(action, render_obs=False)
        target_dead = not bool(self.env.predator_alive[self.instruction])
        other_dead = not bool(self.env.predator_alive[1 - self.instruction])
        # End as soon as the instruction is satisfied.
        done = bool(done or target_dead)
        fitness = 10.0 * float(target_dead) - 3.0 * float(other_dead) + 0.1 * float(self.env.health)
        info = dict(info)
        info.update(
            {
                "instruction": self.instruction,
                "word": self.WORDS[self.instruction],
                "target_dead": bool(target_dead),
                "wrong_dead": bool(other_dead),
                "fitness": float(fitness),
                "done": bool(done),
            }
        )
        return self.observation(), reward, done, info

    def render(self) -> np.ndarray:
        return self.env.render()
