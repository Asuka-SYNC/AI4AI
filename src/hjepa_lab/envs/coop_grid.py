"""A small 3-D height-map world for the cooperative curriculum.

The first task (stage 1A) is single-agent: push a height-1 stone next to a
height-2 platform, climb the stone, climb the platform and eat the food.  The
world already represents height (z) and has hooks for multiple agents/messages
and random movers, but the first training script only uses the single-agent
task.  This is the environment scaffold for the Stage 1/2 experiments in
MANUAL.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CoopGridConfig:
    width: int = 6
    height: int = 6
    max_steps: int = 60
    n_agents: int = 1
    n_messages: int = 12
    stage: str = "stage1a"
    random_start: bool = False


class CoopGridWorld:
    ACTIONS = (
        "north", "east", "south", "west",
        "push_north", "push_east", "push_south", "push_west",
        "wait",
    )
    DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]

    def __init__(self, cfg: Optional[CoopGridConfig] = None, seed: int = 0):
        self.cfg = cfg or CoopGridConfig()
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    @property
    def obs_dim(self) -> int:
        # height map + food map + own position one-hot (3 maps)
        return 3 * self.cfg.width * self.cfg.height

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        c = self.cfg
        self.heights = np.zeros((c.height, c.width), dtype=np.int32)
        self.foods = np.zeros((c.height, c.width), dtype=bool)
        self.stone_moves = 0
        self.max_height = 0
        self.step_count = 0
        self.done = False

        if c.stage == "stage1a":
            # Layout: agent -- move/push a height-1 stone next to a height-2
            # platform, then climb both to reach food.
            self.heights[3, 4] = 2
            self.heights[3, 2] = 1
            self.foods[3, 4] = True
            self.agent = np.array([1, 3], dtype=np.int32)
        else:
            # Generic default: small random low stones and a ground food.
            self.heights[2, 2] = 1
            self.foods[2, 3] = True
            self.agent = np.array([0, 0], dtype=np.int32)

        self.agent_messages = np.zeros((1, c.n_messages), dtype=np.float32)
        return self.observation()

    # ------------------------------------------------------------------
    def _height_at(self, pos: np.ndarray) -> int:
        return int(self.heights[int(pos[1]), int(pos[0])])

    def _inside(self, x: int, y: int) -> bool:
        return 0 <= x < self.cfg.width and 0 <= y < self.cfg.height

    def _occupied(self, x: int, y: int) -> bool:
        return bool(self.agent[0] == x and self.agent[1] == y)

    def observation(self) -> np.ndarray:
        # Use a global top-down view for stage 1A; height encodes z.
        h = self.heights.astype(np.float32).reshape(-1) / 2.0
        f = self.foods.astype(np.float32).reshape(-1)
        own = np.zeros(self.foods.shape, dtype=np.float32)
        own[int(self.agent[1]), int(self.agent[0])] = 1.0
        return np.concatenate([h, f, own.reshape(-1)], axis=0).astype(np.float32)

    def _move(self, direction: int) -> bool:
        dx, dy = self.DIRS[direction]
        nx, ny = int(self.agent[0]) + dx, int(self.agent[1]) + dy
        if not self._inside(nx, ny) or self._occupied(nx, ny):
            return False
        cur_h = self._height_at(self.agent)
        new_h = int(self.heights[ny, nx])
        if abs(new_h - cur_h) > 1:
            return False
        self.agent[:] = [nx, ny]
        self.max_height = max(self.max_height, new_h)
        return True

    def _push(self, direction: int) -> bool:
        dx, dy = self.DIRS[direction]
        sx, sy = int(self.agent[0]) + dx, int(self.agent[1]) + dy
        tx, ty = sx + dx, sy + dy
        if not self._inside(sx, sy) or not self._inside(tx, ty):
            return False
        # Only height-1 stones are pushable in stage 1; height-2 platforms are static.
        if int(self.heights[sy, sx]) != 1:
            return False
        if int(self.heights[ty, tx]) != 0:
            return False
        if self._occupied(tx, ty):
            return False
        self.heights[sy, sx] = 0
        self.heights[ty, tx] = 1
        # Food sitting on the pushed stone moves with it, if any.
        if self.foods[sy, sx]:
            self.foods[sy, sx] = False
            self.foods[ty, tx] = True
        self.stone_moves += 1
        return True

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        if self.done:
            return self.observation(), 0.0, True, self.info()
        action = int(action) % len(self.ACTIONS)
        moved = False
        if action < 4:
            moved = self._move(action)
        elif action < 8:
            moved = self._push(action - 4)
        # if agent stands on the platform and food is there, eat it
        y, x = int(self.agent[1]), int(self.agent[0])
        ate = bool(self.foods[y, x])
        if ate:
            self.foods[y, x] = False
            self.done = True
        self.step_count += 1
        if self.step_count >= self.cfg.max_steps:
            self.done = True
        reward = (10.0 if ate else 0.0) + (0.2 if moved else 0.0) - 0.01
        return self.observation(), float(reward), bool(self.done), self.info()

    def fitness(self) -> float:
        # Dense curriculum fitness: food is dominant, but exploring height and
        # pushing is rewarded so the search is not entirely sparse.
        food = 1.0 if self.done and self.step_count > 0 and self.foods.sum() == 0 else 0.0
        # At stage 1A there is exactly one food; if absent it was eaten.
        return float(food * 10.0 + self.stone_moves * 2.0 + self.max_height * 1.0 - 0.01 * self.step_count)

    def info(self) -> Dict[str, Any]:
        return {
            "step": int(self.step_count),
            "height": int(self._height_at(self.agent)),
            "stone_moves": int(self.stone_moves),
            "max_height": int(self.max_height),
            "food_eaten": int(self.foods.sum() == 0),
            "fitness": float(self.fitness()),
            "done": bool(self.done),
        }

    def render(self) -> np.ndarray:
        # Small top-down height rendering, mostly for debugging.
        s = 48
        img = np.zeros((s, s, 3), dtype=np.uint8)
        h, w = self.cfg.height, self.cfg.width
        cw, ch = s // w, s // h
        for y in range(h):
            for x in range(w):
                z = int(self.heights[y, x])
                color = [(30, 50, 35), (110, 95, 65), (185, 165, 110)][min(z, 2)]
                img[y * ch : (y + 1) * ch, x * cw : (x + 1) * cw] = color
                if self.foods[y, x]:
                    img[y * ch + 10 : (y + 1) * ch - 10, x * cw + 10 : (x + 1) * cw - 10] = (60, 220, 90)
        y, x = int(self.agent[1]), int(self.agent[0])
        img[y * ch + 12 : (y + 1) * ch - 12, x * cw + 12 : (x + 1) * cw - 12] = (70, 200, 255)
        return img
