"""Two-agent cooperative Stage-2 world with 12 communication channels.

Task: one heavy height-1 stone sits between two height-2 platforms.  Only one
platform has food, and only the leader agent knows which side it is on.  The
heavy stone must be pushed one cell toward the correct platform by both agents
simultaneously; then an agent can climb the stone and the platform to eat.  The
follower only knows its role and the received 12-channel message.

This is intentionally a small, inspectable signalling/coordination task.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class CoopMultiConfig:
    width: int = 7
    height: int = 5
    max_steps: int = 80
    n_agents: int = 2
    n_messages: int = 12
    leader_fixed: bool = True


class CoopMultiWorld:
    ACTIONS = (
        "north", "east", "south", "west",
        "push_north", "push_east", "push_south", "push_west",
        "wait",
    )
    DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]

    def __init__(self, cfg: Optional[CoopMultiConfig] = None, seed: int = 0):
        self.cfg = cfg or CoopMultiConfig()
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    @property
    def n_agents(self) -> int:
        return int(self.cfg.n_agents)

    @property
    def obs_dim(self) -> int:
        # height map + own position + other position + role + goal bit + message
        return 3 * self.cfg.width * self.cfg.height + 2 + 2 + self.cfg.n_messages

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        c = self.cfg
        self.heights = np.zeros((c.height, c.width), dtype=np.int32)
        self.foods = np.zeros((c.height, c.width), dtype=bool)
        self.heavy = np.zeros((c.height, c.width), dtype=bool)
        self.heavy_pos = np.array([3, 2], dtype=np.int32)
        self.heights[2, 1] = 2
        self.heights[2, 5] = 2
        self.heights[2, 3] = 1
        self.heavy[2, 3] = True
        self.target_side = int(self.rng.integers(0, 2))  # 0 left, 1 right
        food_x = 1 if self.target_side == 0 else 5
        self.foods[2, food_x] = True
        self.leader = 0
        self.step_count = 0
        self.done = False
        self.success = False
        self.stone_moves = 0
        self.correct_pushes = 0
        self.wrong_pushes = 0
        self.agents = np.array([[3, 1], [3, 3]], dtype=np.int32)[: c.n_agents]
        self.messages = np.zeros((c.n_agents, c.n_messages), dtype=np.float32)
        self.last_actions = np.zeros(c.n_agents, dtype=np.int64)
        self.max_height = 0
        return self.observation()

    def _inside(self, x: int, y: int) -> bool:
        return 0 <= x < self.cfg.width and 0 <= y < self.cfg.height

    def _agent_at(self, x: int, y: int) -> int:
        for i, p in enumerate(self.agents):
            if int(p[0]) == x and int(p[1]) == y:
                return i
        return -1

    def _other(self, i: int) -> int:
        return 1 - i

    def observation(self) -> np.ndarray:
        h = self.heights.astype(np.float32).reshape(-1) / 2.0
        obs_list = []
        for i in range(self.n_agents):
            own = np.zeros((self.cfg.height, self.cfg.width), dtype=np.float32)
            own[int(self.agents[i][1]), int(self.agents[i][0])] = 1.0
            other = np.zeros_like(own)
            j = self._other(i)
            other[int(self.agents[j][1]), int(self.agents[j][0])] = 1.0
            role = np.zeros(2, dtype=np.float32)
            role[0 if i == self.leader else 1] = 1.0
            goal = np.zeros(2, dtype=np.float32)
            if i == self.leader:
                goal[self.target_side] = 1.0
            received = self.messages[j].astype(np.float32)
            obs_list.append(
                np.concatenate([h, own.reshape(-1), other.reshape(-1), role, goal, received], axis=0)
            )
        return np.stack(obs_list, axis=0).astype(np.float32)

    def _push_heavy(self, actions: np.ndarray):
        # Two agents must push the heavy stone in the same direction.
        intents = []
        for i, a in enumerate(actions):
            if 4 <= int(a) <= 7:
                d = int(a) - 4
                dx, dy = self.DIRS[d]
                if abs(int(self.agents[i][0]) - int(self.heavy_pos[0])) + abs(int(self.agents[i][1]) - int(self.heavy_pos[1])) == 1:
                    intents.append((i, d))
        if len(intents) < 2:
            return
        dirs = [d for _, d in intents]
        if len(set(dirs)) != 1:
            return
        d = dirs[0]
        dx, dy = self.DIRS[d]
        sx, sy = int(self.heavy_pos[0]), int(self.heavy_pos[1])
        tx, ty = sx + dx, sy + dy
        if not self._inside(tx, ty) or int(self.heights[ty, tx]) != 0:
            return
        if self._agent_at(tx, ty) >= 0:
            return
        self.heights[sy, sx] = 0
        self.heavy[sy, sx] = False
        self.heights[ty, tx] = 1
        self.heavy[ty, tx] = True
        self.heavy_pos = np.array([tx, ty], dtype=np.int32)
        self.stone_moves += 1
        # correct direction is toward the target platform
        correct = (self.target_side == 0 and d == 3) or (self.target_side == 1 and d == 1)
        if correct:
            self.correct_pushes += 1
        else:
            self.wrong_pushes += 1

    def step(
        self,
        actions: np.ndarray,
        messages: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        if self.done:
            return self.observation(), 0.0, True, self.info()
        actions = np.asarray(actions, dtype=np.int64).reshape(-1)
        if messages is not None:
            self.messages = np.asarray(messages, dtype=np.float32).reshape(self.n_agents, self.cfg.n_messages)
        self.last_actions = actions.copy()
        self._push_heavy(actions)
        # movement (simple sequential collision handling)
        for i, a in enumerate(actions):
            if int(a) < 4:
                dx, dy = self.DIRS[int(a)]
                nx, ny = int(self.agents[i][0]) + dx, int(self.agents[i][1]) + dy
                if not self._inside(nx, ny):
                    continue
                if self._agent_at(nx, ny) >= 0:
                    continue
                cur_h = int(self.heights[int(self.agents[i][1]), int(self.agents[i][0])])
                new_h = int(self.heights[ny, nx])
                if abs(new_h - cur_h) > 1:
                    continue
                self.agents[i] = [nx, ny]
                self.max_height = max(self.max_height, int(self.heights[ny, nx]))
        # team success: an agent reaches the food platform
        for i in range(self.n_agents):
            y, x = int(self.agents[i][1]), int(self.agents[i][0])
            if self.foods[y, x]:
                self.success = True
                self.done = True
                self.foods[y, x] = False
                break
        self.step_count += 1
        if self.step_count >= self.cfg.max_steps:
            self.done = True
        reward = (10.0 if self.success else 0.0) - 0.01
        return self.observation(), float(reward), bool(self.done), self.info()

    def team_fitness(self) -> float:
        return float(
            10.0 * float(self.success)
            + 2.0 * self.correct_pushes
            - 2.0 * self.wrong_pushes
            - 0.01 * self.step_count
            + 0.5 * self.max_height
        )

    def info(self) -> Dict[str, Any]:
        return {
            "step": int(self.step_count),
            "success": bool(self.success),
            "target_side": int(self.target_side),
            "leader": int(self.leader),
            "stone_moves": int(self.stone_moves),
            "correct_pushes": int(self.correct_pushes),
            "wrong_pushes": int(self.wrong_pushes),
            "max_height": int(self.max_height),
            "fitness": float(self.team_fitness()),
            "done": bool(self.done),
        }
