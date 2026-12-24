"""A tiny 2-D pixel world for hierarchical JEPA experiments.

The task is intentionally simple and fully self-contained: a circular agent moves
in a unit-square arena and pushes a circular block toward a target.  The default
task is ``push``; ``reach`` is a control task where the agent itself must reach
the target.  Observations are 48x48 RGB frames rendered with numpy, so the whole
simulator runs on CPU without MuJoCo/Gym dependencies.

This is a research testbed, not a benchmark.  It is designed so that the same
latent world model can be driven by:
  * an action-free JEPA,
  * an action-conditioned JEPA,
  * a hierarchical JEPA with slow/fast timescales,
  * an inverse-dynamics JEPA trained with sparse action labels,
  * a learned goal-conditioned fast policy,
  * a token-level slow controller and a metacognitive gate.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional, Tuple, Dict, Any
import math
import numpy as np


@dataclass
class PushWorldConfig:
    image_size: int = 48
    max_steps: int = 80
    task: str = "push"  # "push" or "reach"
    action_scale: float = 1.0
    max_agent_speed: float = 0.050
    agent_damping: float = 0.72
    block_damping: float = 0.92
    push_transfer: float = 0.85
    agent_radius: float = 0.038
    block_radius: float = 0.070
    target_radius: float = 0.075
    success_radius: float = 0.070
    block_target_min: float = 0.18
    block_target_max: float = 0.35
    obs_noise: float = 0.0
    background: Tuple[float, float, float] = (0.08, 0.09, 0.11)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PushWorld:
    """Small continuous-control world rendered to RGB pixels.

    State (agent position/velocity, block position/velocity, target) is kept as
    a flat float vector for logging and for analytic goals.  The policy sees
    only pixels; the state is used by the scripted expert and by diagnostics.
    """

    def __init__(self, cfg: Optional[PushWorldConfig] = None, seed: int = 0):
        self.cfg = cfg or PushWorldConfig()
        self._rng = np.random.default_rng(seed)
        self.agent = np.zeros(2, dtype=np.float32)
        self.agent_vel = np.zeros(2, dtype=np.float32)
        self.block = np.zeros(2, dtype=np.float32)
        self.block_vel = np.zeros(2, dtype=np.float32)
        self.target = np.zeros(2, dtype=np.float32)
        self.step_count = 0
        self.success = False
        self.task = self.cfg.task
        self._goal_obs: Optional[np.ndarray] = None
        self._yy, self._xx = np.meshgrid(
            np.linspace(0.0, 1.0, self.cfg.image_size, dtype=np.float32),
            np.linspace(0.0, 1.0, self.cfg.image_size, dtype=np.float32),
            indexing="ij",
        )

    # ------------------------------------------------------------------
    # geometry helpers
    # ------------------------------------------------------------------
    @property
    def image_size(self) -> int:
        return self.cfg.image_size

    def _sample_free_point(self, avoid: Optional[np.ndarray] = None, margin: float = 0.10) -> np.ndarray:
        for _ in range(1000):
            p = self._rng.uniform(margin, 1.0 - margin, size=2).astype(np.float32)
            if avoid is None or np.linalg.norm(p - avoid) > 0.25:
                return p
        return self._rng.uniform(margin, 1.0 - margin, size=2).astype(np.float32)

    def sample_task(self, task: Optional[str] = None) -> Dict[str, np.ndarray]:
        """Sample a start state and a target, with no initial overlap."""
        self.task = task or self.cfg.task
        # Rejection-sample an agent/block pair and a target sufficiently far away.
        for _ in range(2000):
            agent = self._sample_free_point()
            block = self._sample_free_point(avoid=agent)
            target = self._sample_free_point(avoid=block)
            d_block_target = float(np.linalg.norm(block - target))
            # Keep the push task in a learnable range: not trivial, but far
            # enough that the agent must approach the block from behind.
            if self.cfg.block_target_min <= d_block_target <= self.cfg.block_target_max:
                break
        self.agent = agent
        self.block = block
        self.target = target
        self.agent_vel[:] = 0.0
        self.block_vel[:] = 0.0
        return {"agent": agent.copy(), "block": block.copy(), "target": target.copy()}

    # ------------------------------------------------------------------
    # env API
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, task: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.sample_task(task=task)
        self.step_count = 0
        self.success = False
        self._goal_obs = None
        return self.render(), self.info()

    def set_target(self, target: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Move the target marker without resetting the agent/block."""
        self.target = np.asarray(target, dtype=np.float32).reshape(2).copy()
        self.success = False
        return self.render(), self.info()

    def set_state(self, state: np.ndarray, task: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the simulator to a stored state vector (for evaluation/rollouts)."""
        s = np.asarray(state, dtype=np.float32).reshape(-1)
        if s.shape[0] < 6:
            raise ValueError("state must contain at least agent, block, target positions")
        self.agent = s[0:2].copy()
        self.block = s[2:4].copy()
        self.target = s[4:6].copy()
        self.agent_vel = s[6:8].copy() if s.shape[0] >= 8 else np.zeros(2, dtype=np.float32)
        self.block_vel = s[8:10].copy() if s.shape[0] >= 10 else np.zeros(2, dtype=np.float32)
        self.task = task or self.cfg.task
        self.step_count = 0
        self.success = False
        self._goal_obs = None
        return self.render(), self.info()

    def _clip_velocity(self, v: np.ndarray, limit: float) -> np.ndarray:
        n = float(np.linalg.norm(v))
        if n > limit:
            return (v / (n + 1e-8) * limit).astype(np.float32)
        return v.astype(np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).reshape(2)
        action = np.clip(action, -1.0, 1.0) * self.cfg.action_scale
        cfg = self.cfg

        if self.success:
            # Freeze a successful episode so its final frame is a clean goal image.
            self.step_count += 1
            return self.render(), 0.0, True, self.step_count >= cfg.max_steps, self.info()

        # Agent velocity/position.
        self.agent_vel = (
            cfg.agent_damping * self.agent_vel
            + (1.0 - cfg.agent_damping) * action * cfg.max_agent_speed
        )
        self.agent_vel = self._clip_velocity(self.agent_vel, cfg.max_agent_speed)
        self.agent = np.clip(self.agent + self.agent_vel, cfg.agent_radius, 1.0 - cfg.agent_radius)

        # Block friction and integration.
        self.block_vel *= cfg.block_damping
        self.block = self.block + self.block_vel
        self.block = np.clip(self.block, cfg.block_radius, 1.0 - cfg.block_radius)

        # Agent-block collision: resolve overlap and transfer normal velocity.
        delta = self.block - self.agent
        dist = float(np.linalg.norm(delta))
        r_sum = cfg.agent_radius + cfg.block_radius
        if dist < r_sum:
            normal = delta / (dist + 1e-8)
            overlap = r_sum - dist
            self.block = np.clip(self.block + normal * overlap * 0.75, cfg.block_radius, 1.0 - cfg.block_radius)
            self.agent = np.clip(self.agent - normal * overlap * 0.25, cfg.agent_radius, 1.0 - cfg.agent_radius)
            v_agent_n = float(np.dot(self.agent_vel, normal))
            if v_agent_n > 0.0:
                self.block_vel = self.block_vel + normal * (v_agent_n * cfg.push_transfer)
                self.block_vel = self._clip_velocity(self.block_vel, cfg.max_agent_speed * 0.75)

        # Goal check.
        if self.task == "push":
            self.success = bool(np.linalg.norm(self.block - self.target) < cfg.success_radius)
        else:
            self.success = bool(np.linalg.norm(self.agent - self.target) < cfg.success_radius)

        self.step_count += 1
        terminated = bool(self.success)
        truncated = bool(self.step_count >= cfg.max_steps)
        reward = self._reward()
        return self.render(), float(reward), terminated, truncated, self.info()

    def _reward(self) -> float:
        if self.task == "push":
            return -float(np.linalg.norm(self.block - self.target))
        return -float(np.linalg.norm(self.agent - self.target))

    def info(self) -> Dict[str, Any]:
        return {
            "agent": self.agent.copy(),
            "block": self.block.copy(),
            "target": self.target.copy(),
            "success": bool(self.success),
            "step": int(self.step_count),
            "task": self.task,
        }

    def state(self) -> np.ndarray:
        """Flat state vector used for diagnostics and tokenization."""
        return np.concatenate([self.agent, self.block, self.target, self.agent_vel, self.block_vel]).astype(np.float32)

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------
    def _blend(self, img: np.ndarray, mask: np.ndarray, color: Tuple[float, float, float]) -> np.ndarray:
        m = np.clip(mask, 0.0, 1.0)[..., None]
        c = np.asarray(color, dtype=np.float32)[None, None, :]
        return img * (1.0 - m) + c * m

    def render(self) -> np.ndarray:
        """Render the current state as HxWx3 uint8 RGB."""
        H = self.cfg.image_size
        img = np.empty((H, H, 3), dtype=np.float32)
        img[:] = np.asarray(self.cfg.background, dtype=np.float32)
        xx, yy = self._xx, self._yy
        # subtle grid for visual structure
        grid = ((np.abs((xx * 4.0) % 1.0 - 0.5) < 0.018) | (np.abs((yy * 4.0) % 1.0 - 0.5) < 0.018))
        img[grid] = np.array([0.11, 0.12, 0.15], dtype=np.float32)

        # target: green ring
        d_target = np.sqrt((xx - self.target[0]) ** 2 + (yy - self.target[1]) ** 2)
        # A translucent filled disc plus a bright ring makes the goal marker
        # easy for the small pixel encoder to localise.
        disk = np.clip((self.cfg.target_radius * 0.72 - d_target) / 0.012 + 0.5, 0.0, 1.0)
        img = self._blend(img, disk * 0.30, (0.10, 0.85, 0.30))
        ring = 1.0 - np.abs(d_target - self.cfg.target_radius) / 0.014
        img = self._blend(img, np.clip(ring, 0.0, 1.0), (0.16, 0.95, 0.38))

        # block: warm orange disc with a darker rim
        d_block = np.sqrt((xx - self.block[0]) ** 2 + (yy - self.block[1]) ** 2)
        block_mask = np.clip((self.cfg.block_radius - d_block) / 0.008 + 0.5, 0.0, 1.0)
        img = self._blend(img, block_mask, (0.95, 0.48, 0.12))
        rim = np.clip((self.cfg.block_radius * 0.55 - d_block) / 0.015 + 0.5, 0.0, 1.0)
        img = self._blend(img, rim * block_mask, (1.0, 0.72, 0.32))

        # agent: blue disc
        d_agent = np.sqrt((xx - self.agent[0]) ** 2 + (yy - self.agent[1]) ** 2)
        agent_mask = np.clip((self.cfg.agent_radius - d_agent) / 0.008 + 0.5, 0.0, 1.0)
        img = self._blend(img, agent_mask, (0.20, 0.48, 0.98))

        if self.cfg.obs_noise > 0:
            img = img + self._rng.normal(0.0, self.cfg.obs_noise, size=img.shape).astype(np.float32)

        # y increases upward in physics; image row 0 is top.
        img = np.flipud(img)
        return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)

    # ------------------------------------------------------------------
    # scripted expert (for data collection and sanity checks)
    # ------------------------------------------------------------------
    def expert_action(self, noise: float = 0.0, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = rng or self._rng
        if self.task == "reach":
            d = self.target - self.agent
            a = d / (np.linalg.norm(d) + 1e-8)
        else:
            to_target = self.target - self.block
            dnorm = np.linalg.norm(to_target) + 1e-8
            push_dir = to_target / dnorm
            approach = self.block - push_dir * (self.cfg.agent_radius + self.cfg.block_radius + 0.055)
            to_approach = approach - self.agent
            if np.linalg.norm(to_approach) > 0.045:
                # If the direct path to the approach point crosses the block, go around.
                a = to_approach / (np.linalg.norm(to_approach) + 1e-8)
                a_block = self.block - self.agent
                db = np.linalg.norm(a_block)
                if db < self.cfg.agent_radius + self.cfg.block_radius + 0.08:
                    normal = a_block / (db + 1e-8)
                    tangent = np.array([-normal[1], normal[0]])
                    if np.dot(tangent, a) < 0:
                        tangent = -tangent
                    a = 0.35 * a + 0.65 * tangent
                    a = a / (np.linalg.norm(a) + 1e-8)
            else:
                # Push along the block-to-target line, through the block.
                a = (self.block + push_dir * 0.12 - self.agent)
                a = a / (np.linalg.norm(a) + 1e-8)
        a = np.clip(a, -1.0, 1.0).astype(np.float32)
        if noise > 0:
            a = np.clip(a + rng.normal(0.0, noise, size=2).astype(np.float32), -1.0, 1.0)
        return a

    # ------------------------------------------------------------------
    # goal images
    # ------------------------------------------------------------------
    def goal_to_target(self) -> np.ndarray:
        """Render a goal image: block at target, agent at its current position.

        This is used for semantic goal construction.  Trajectory datasets store
        their own final expert frame as a more natural goal image.
        """
        saved = (self.block.copy(), self.agent.copy(), self.target.copy())
        self.block = self.target.copy()
        img = self.render()
        self.block, self.agent, self.target = saved
        return img


def collect_episode(
    env: PushWorld,
    policy: str = "expert",
    seed: Optional[int] = None,
    action_noise: float = 0.05,
    random_ratio: float = 0.0,
) -> Dict[str, Any]:
    """Collect one episode and return numpy arrays.

    Returns pixels [T,H,W,3] uint8, actions [T,2] float32, state [T,S] float32,
    and metadata (success, length, task).  The action at t is applied to frame t
    to yield frame t+1.  For a successful early episode the environment freezes;
    actions after success are zero.
    """
    from hjepa_lab.utils.seed import set_seed  # local import avoids cycle at module import
    if seed is not None:
        set_seed(seed)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed if seed is not None else 0)
    pixels, actions, states = [], [], []
    done = False
    length = 0
    while not done:
        if policy == "expert":
            a = env.expert_action(noise=action_noise, rng=rng)
        elif policy == "random":
            a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        elif policy == "mixed":
            if rng.random() < random_ratio:
                a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            else:
                a = env.expert_action(noise=action_noise, rng=rng)
        else:
            raise ValueError(f"unknown policy {policy}")
        pixels.append(obs.copy())
        states.append(env.state())
        actions.append(a.copy())
        obs, reward, terminated, truncated, info = env.step(a)
        length += 1
        done = terminated or truncated

    # Ensure the final observation (after the last transition) is stored as goal frame.
    final_obs = obs.copy()
    pixels = np.stack(pixels, axis=0)
    actions = np.stack(actions, axis=0)
    states = np.stack(states, axis=0)
    return {
        "pixels": pixels,
        "actions": actions,
        "states": states,
        "goal": final_obs,
        "success": int(env.success),
        "length": int(length),
        "task": env.task,
        "final_state": env.state(),
    }
