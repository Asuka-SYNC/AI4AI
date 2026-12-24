"""A small 2-D "forest clearing" ecology world.

This is a deliberately simple, inspectable world for testing *online* world-model
learning and evolution.  It has:

  * an agent with energy/health that must find food;
  * predators with visible types (speed / vision) and a small chase/wander AI;
  * stones that can be picked up and thrown to kill a predator;
  * generational selection outside the environment (see scripts/evolve_eco.py).

The world is not a benchmark; it is a sandbox for the fast/slow/learning loop.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class EcoWorldConfig:
    image_size: int = 32
    max_steps: int = 120
    n_food: int = 4
    n_predators: int = 2
    n_stones: int = 2
    n_trees: int = 5
    max_projectiles: int = 4
    fixed_kill_layout: bool = False
    predator_chase: bool = True
    observe_events: bool = True
    predator_speed_scale: float = 1.0
    fitness_food_weight: float = 1.0
    fitness_kill_weight: float = 2.0
    fitness_health_weight: float = 0.5
    fitness_energy_weight: float = 0.2
    fitness_survival_weight: float = 0.5
    agent_radius: float = 0.025
    agent_speed: float = 0.030
    food_radius: float = 0.035
    food_energy: float = 0.35
    energy_decay: float = 0.003
    predator_radius: float = 0.035
    predator_contact_damage: float = 0.04
    predator_types: Tuple[Tuple[Tuple[int, int, int], float, float], ...] = (
        ((220, 60, 50), 0.018, 0.25),   # fast red predator
        ((170, 80, 200), 0.012, 0.18),  # slower purple predator
    )
    stone_radius: float = 0.018
    stone_pickup_radius: float = 0.08
    projectile_speed: float = 0.080
    projectile_ttl: int = 20
    contact_radius: float = 0.055
    death_health: float = 0.0
    death_energy: float = 0.0


class EcoWorld:
    def __init__(self, cfg: Optional[EcoWorldConfig] = None, seed: int = 0):
        self.cfg = cfg or EcoWorldConfig()
        self.rng = np.random.default_rng(seed)
        self.image_size = int(self.cfg.image_size)
        self._setup_trees()
        self.reset(seed=seed)

    # ------------------------------------------------------------------
    def _setup_trees(self) -> None:
        # Decorative forest texture; trees are not colliding in this first version.
        self.trees = self.rng.random((self.cfg.n_trees, 2)).astype(np.float32)

    def _sample_positions(self, n: int, avoid: Optional[list] = None, min_dist: float = 0.16) -> np.ndarray:
        avoid = avoid or []
        out = []
        for _ in range(n):
            for _try in range(1000):
                p = self.rng.random(2).astype(np.float32)
                if 0.06 < p[0] < 0.94 and 0.06 < p[1] < 0.94:
                    if all(float(np.linalg.norm(p - q)) > min_dist for q in avoid):
                        out.append(p)
                        avoid = avoid + [p]
                        break
            else:
                out.append(self.rng.random(2).astype(np.float32))
        return np.stack(out) if out else np.zeros((0, 2), dtype=np.float32)

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        c = self.cfg
        self.step_count = 0
        self.done = False
        self.success = False
        self.agent = np.array([0.5, 0.5], dtype=np.float32) + self.rng.normal(0, 0.04, 2).astype(np.float32)
        self.agent = np.clip(self.agent, 0.08, 0.92)
        self.facing = np.array([1.0, 0.0], dtype=np.float32)
        self.energy = 1.0
        self.health = 1.0
        self.holding = False
        self.held_stone = -1
        self.food_eaten = 0
        self.kills = 0
        self.damage_taken = 0.0

        self.foods = self._sample_positions(c.n_food, avoid=[self.agent], min_dist=0.12)
        self.food_alive = np.ones(c.n_food, dtype=bool)
        self.food_respawn = np.zeros(c.n_food, dtype=np.int64)
        self.stones = self._sample_positions(c.n_stones, avoid=[self.agent], min_dist=0.08)
        self.stone_alive = np.ones(c.n_stones, dtype=bool)
        self.projectiles = []

        starts = self._sample_positions(c.n_predators, avoid=[self.agent], min_dist=0.38)
        self.predators = starts
        self.predator_alive = np.ones(c.n_predators, dtype=bool)
        self.predator_types = np.arange(c.n_predators, dtype=np.int64) % len(c.predator_types)
        self.predator_dirs = self.rng.normal(0, 1, (c.n_predators, 2)).astype(np.float32)
        self.predator_dirs /= np.linalg.norm(self.predator_dirs, axis=1, keepdims=True) + 1e-8
        self.predator_speed = np.array([c.predator_types[int(t)][1] for t in self.predator_types], dtype=np.float32)
        self.predator_vision = np.array([c.predator_types[int(t)][2] for t in self.predator_types], dtype=np.float32)
        self.predator_colors = [c.predator_types[int(t)][0] for t in self.predator_types]
        self.last_action = np.zeros(3, dtype=np.float32)
        self.last_reward = 0.0
        self.last_hit = 0.0
        if c.fixed_kill_layout:
            self.agent = np.array([0.25, 0.5], dtype=np.float32)
            self.facing = np.array([1.0, 0.0], dtype=np.float32)
            if c.n_stones > 0:
                self.stones[0] = np.array([0.30, 0.5], dtype=np.float32)
                self.stone_alive[0] = True
            if c.n_predators > 0:
                self.predators[0] = np.array([0.65, 0.5], dtype=np.float32)
                self.predator_alive[0] = True
                self.predator_dirs[0] = np.array([1.0, 0.0], dtype=np.float32)
        return self.render(), self.info()

    # ------------------------------------------------------------------
    @property
    def obs_dim(self) -> int:
        # agent 5 + food 4 each + predators 8 each + stones 4 each
        # + facing 2 + (kills, last_reward, last_hit) 3 + last_action 3
        # + projectiles (max_projectiles * 4)
        return (
            5
            + 4 * self.cfg.n_food
            + 8 * self.cfg.n_predators
            + 4 * self.cfg.n_stones
            + 2
            + 3
            + 3
            + 4 * self.cfg.max_projectiles
        )

    def _rel(self, p: np.ndarray, alive: bool = True) -> np.ndarray:
        if not alive:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        d = np.asarray(p, dtype=np.float32) - self.agent
        return np.array([d[0], d[1], float(np.linalg.norm(d))], dtype=np.float32)

    def observation_vector(self) -> np.ndarray:
        c = self.cfg
        feats = [self.agent.astype(np.float32), np.array([self.energy, self.health, float(self.holding)], dtype=np.float32)]
        # foods: nearest first, with alive flag
        food_order = np.argsort(np.linalg.norm(self.foods - self.agent, axis=1))
        for idx in food_order:
            feats.append(self._rel(self.foods[idx], bool(self.food_alive[idx])))
            feats.append(np.array([float(self.food_alive[idx])], dtype=np.float32))
        # predators: relative position + type/traits + alive
        for i in range(c.n_predators):
            rel = self._rel(self.predators[i], bool(self.predator_alive[i]))
            onehot = np.zeros(len(c.predator_types), dtype=np.float32)
            onehot[self.predator_types[i]] = 1.0
            feats.append(rel)
            feats.append(np.array([float(self.predator_alive[i]), self.predator_speed[i] / 0.03, self.predator_vision[i] / 0.4], dtype=np.float32))
            feats.append(onehot)
        # stones
        for i in range(c.n_stones):
            feats.append(self._rel(self.stones[i], bool(self.stone_alive[i])))
            feats.append(np.array([float(self.stone_alive[i])], dtype=np.float32))
        # current facing, recent outcome, last action and projectiles in flight.
        # observe_events=False is an ablation: projectiles/hits/rewards are hidden.
        if c.observe_events:
            feats.append(self.facing.astype(np.float32))
            feats.append(np.array([self.kills / 2.0, float(self.last_reward), float(self.last_hit)], dtype=np.float32))
            feats.append(self.last_action.astype(np.float32))
            projectiles = sorted(self.projectiles, key=lambda p: float(np.linalg.norm(p["pos"] - self.agent)))
            for j in range(c.max_projectiles):
                if j < len(projectiles):
                    p = projectiles[j]
                    rel = np.asarray(p["pos"], dtype=np.float32) - self.agent
                    feats.append(np.array([rel[0], rel[1], float(np.linalg.norm(rel)), 1.0], dtype=np.float32))
                else:
                    feats.append(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))
        else:
            feats.append(np.zeros(2, dtype=np.float32))
            feats.append(np.zeros(3, dtype=np.float32))
            feats.append(np.zeros(3, dtype=np.float32))
            for _ in range(c.max_projectiles):
                feats.append(np.zeros(4, dtype=np.float32))
        out = np.concatenate([np.asarray(f, dtype=np.float32).reshape(-1) for f in feats], axis=0)
        return out

    def info(self) -> Dict[str, Any]:
        return {
            "step": int(self.step_count),
            "energy": float(self.energy),
            "health": float(self.health),
            "holding": bool(self.holding),
            "food_eaten": int(self.food_eaten),
            "kills": int(self.kills),
            "predators_alive": int(self.predator_alive.sum()),
            "done": bool(self.done),
            "fitness": float(self.fitness()),
        }

    def fitness(self) -> float:
        c = self.cfg
        return float(
            self.food_eaten * c.fitness_food_weight
            + self.kills * c.fitness_kill_weight
            + self.health * c.fitness_health_weight
            + self.energy * c.fitness_energy_weight
            + (self.step_count / max(1, c.max_steps)) * c.fitness_survival_weight
        )

    # ------------------------------------------------------------------
    def step(self, action: np.ndarray, render_obs: bool = True) -> Tuple[Optional[np.ndarray], float, bool, Dict[str, Any]]:
        if self.done:
            obs = self.render() if render_obs else None
            return obs, 0.0, True, self.info()
        c = self.cfg
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        move = np.clip(a[:2] if a.size >= 2 else np.zeros(2, dtype=np.float32), -1.0, 1.0)
        use = float(a[2]) if a.size > 2 else 0.0

        norm = float(np.linalg.norm(move))
        if norm > 1.0:
            move = move / norm
        if np.linalg.norm(move) > 1e-3:
            self.facing = move / (len(move) and (np.linalg.norm(move) + 1e-8))
        old_energy = self.energy
        old_food = self.food_eaten
        old_kills = self.kills
        old_health = self.health
        self.last_hit = 0.0

        # movement
        self.agent = np.clip(self.agent + move * c.agent_speed, 0.03, 0.97)

        # interact: pick up or throw
        if use > 0.5:
            if not self.holding:
                alive = np.where(self.stone_alive)[0]
                if alive.size:
                    d = np.linalg.norm(self.stones[alive] - self.agent, axis=1)
                    j = int(np.argmin(d))
                    if float(d[j]) <= c.stone_pickup_radius:
                        si = int(alive[j])
                        self.holding = True
                        self.held_stone = si
                        self.stone_alive[si] = False
            else:
                direction = self.facing if np.linalg.norm(move) < 0.05 else move
                direction = direction / (np.linalg.norm(direction) + 1e-8)
                self.projectiles.append(
                    {
                        "pos": (self.agent + direction * (c.agent_radius + c.stone_radius)).astype(np.float32),
                        "vel": (direction * c.projectile_speed).astype(np.float32),
                        "ttl": int(c.projectile_ttl),
                        "slot": int(self.held_stone),
                    }
                )
                self.holding = False
                self.held_stone = -1

        # projectiles
        new_projectiles = []
        for proj in self.projectiles:
            proj["pos"] = (proj["pos"] + proj["vel"]).astype(np.float32)
            proj["ttl"] -= 1
            hit = -1
            for i in range(c.n_predators):
                if self.predator_alive[i] and float(np.linalg.norm(proj["pos"] - self.predators[i])) <= c.stone_radius + c.predator_radius:
                    hit = i
                    break
            if hit >= 0:
                self.predator_alive[hit] = False
                self.kills += 1
                self.last_hit = 1.0
                # The stone is consumed when it kills.
                continue
            if proj["ttl"] <= 0 or np.any(proj["pos"] < 0.0) or np.any(proj["pos"] > 1.0):
                slot = int(proj["slot"])
                if 0 <= slot < c.n_stones:
                    self.stones[slot] = np.clip(proj["pos"], 0.02, 0.98)
                    self.stone_alive[slot] = True
                continue
            new_projectiles.append(proj)
        self.projectiles = new_projectiles

        # predators: chase within vision, otherwise wander
        for i in range(c.n_predators):
            if not self.predator_alive[i]:
                continue
            to_agent = self.agent - self.predators[i]
            dist = float(np.linalg.norm(to_agent))
            if c.predator_chase and dist < float(self.predator_vision[i]) and dist > 1e-6:
                direction = to_agent / dist
            else:
                if self.rng.random() < 0.02:
                    d = self.rng.normal(0, 1, 2)
                    self.predator_dirs[i] = d / (np.linalg.norm(d) + 1e-8)
                direction = self.predator_dirs[i]
            speed = float(self.predator_speed[i]) * float(c.predator_speed_scale)
            self.predators[i] = np.clip(self.predators[i] + direction * speed, 0.02, 0.98)
            if float(np.linalg.norm(self.agent - self.predators[i])) <= c.contact_radius:
                self.health = max(0.0, self.health - c.predator_contact_damage)
                self.damage_taken += c.predator_contact_damage

        # food
        for i in range(c.n_food):
            if self.food_alive[i]:
                if float(np.linalg.norm(self.foods[i] - self.agent)) <= c.food_radius + c.agent_radius:
                    self.food_alive[i] = False
                    self.food_respawn[i] = 25
                    self.energy = min(1.5, self.energy + c.food_energy)
                    self.food_eaten += 1
            else:
                self.food_respawn[i] -= 1
                if self.food_respawn[i] <= 0:
                    self.foods[i] = self._sample_positions(1, avoid=[self.agent], min_dist=0.12)[0]
                    self.food_alive[i] = True

        # metabolism / termination
        self.energy = max(0.0, self.energy - c.energy_decay)
        if self.energy <= c.death_energy or self.health <= c.death_health:
            self.done = True
        self.step_count += 1
        if self.step_count >= c.max_steps:
            self.done = True

        reward = (
            1.0 * (self.food_eaten - old_food)
            + 2.0 * (self.kills - old_kills)
            + 0.5 * (self.energy - old_energy)
            + 0.5 * (self.health - old_health)
        )
        self.last_reward = float(reward)
        self.last_action = np.asarray(a, dtype=np.float32).copy()
        obs = self.render() if render_obs else None
        return obs, float(reward), bool(self.done), self.info()

    # ------------------------------------------------------------------
    def _draw_disc(self, img: np.ndarray, pos: np.ndarray, radius: float, color, alpha: float = 1.0) -> None:
        h, w, _ = img.shape
        cx = float(pos[0]) * (w - 1)
        cy = (1.0 - float(pos[1])) * (h - 1)
        r = max(1.0, float(radius) * (h - 1))
        x0 = max(0, int(np.floor(cx - r)))
        x1 = min(w - 1, int(np.ceil(cx + r)))
        y0 = max(0, int(np.floor(cy - r)))
        y1 = min(h - 1, int(np.ceil(cy + r)))
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        region = img[y0 : y1 + 1, x0 : x1 + 1]
        c = np.asarray(color, dtype=np.float32)
        if alpha >= 1.0:
            region[mask] = c.astype(np.uint8)
        else:
            region[mask] = (region[mask].astype(np.float32) * (1 - alpha) + c * alpha).astype(np.uint8)

    def render(self) -> np.ndarray:
        s = self.image_size
        img = np.empty((s, s, 3), dtype=np.uint8)
        img[:] = (18, 42, 24)
        # decorative trees
        for t in self.trees:
            self._draw_disc(img, t, 0.055, (28, 75, 35), alpha=0.9)
            self._draw_disc(img, t, 0.018, (70, 48, 30), alpha=0.9)
        for i in range(self.cfg.n_food):
            if self.food_alive[i]:
                self._draw_disc(img, self.foods[i], self.cfg.food_radius, (60, 220, 90))
        for i in range(self.cfg.n_stones):
            if self.stone_alive[i]:
                self._draw_disc(img, self.stones[i], self.cfg.stone_radius, (165, 165, 165))
        for proj in self.projectiles:
            self._draw_disc(img, proj["pos"], self.cfg.stone_radius, (220, 220, 220))
        for i in range(self.cfg.n_predators):
            if self.predator_alive[i]:
                self._draw_disc(img, self.predators[i], self.cfg.predator_radius, self.predator_colors[i])
        self._draw_disc(img, self.agent, self.cfg.agent_radius, (70, 200, 255))
        # a small held-stone indicator and direction tick
        if self.holding:
            self._draw_disc(img, self.agent + self.facing * 0.05, self.cfg.stone_radius * 0.8, (210, 210, 210))
        return img
