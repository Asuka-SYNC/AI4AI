"""Data collection and trajectory dataset for the 2-D pixel world."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np

from hjepa_lab.envs.push_world import PushWorld, PushWorldConfig, collect_episode
from hjepa_lab.utils.seed import set_seed


def _pad_episode(ep: Dict[str, Any], max_steps: int, image_size: int) -> Dict[str, np.ndarray]:
    pixels = ep["pixels"]
    actions = ep["actions"]
    states = ep["states"]
    T = pixels.shape[0]
    if T > max_steps:
        pixels = pixels[:max_steps]
        actions = actions[:max_steps]
        states = states[:max_steps]
        T = max_steps
    pad = max_steps - T
    if pad > 0:
        pixels = np.concatenate([pixels, np.repeat(pixels[-1:], pad, axis=0)], axis=0)
        actions = np.concatenate([actions, np.zeros((pad, actions.shape[-1]), dtype=actions.dtype)], axis=0)
        states = np.concatenate([states, np.repeat(states[-1:], pad, axis=0)], axis=0)
    return {
        "pixels": pixels.astype(np.uint8),
        "actions": actions.astype(np.float32),
        "states": states.astype(np.float32),
        "goal": ep["goal"].astype(np.uint8),
        "success": np.asarray(ep["success"], dtype=np.int8),
        "length": np.asarray(T, dtype=np.int16),
    }


def collect_dataset(
    num_expert: int,
    num_random: int,
    out_path: str | Path,
    seed: int = 0,
    action_noise: float = 0.03,
    image_size: int = 48,
    max_steps: int = 80,
    task: str = "push",
    block_target_min: float = 0.18,
    block_target_max: float = 0.35,
) -> Dict[str, Any]:
    """Collect expert and random episodes and save a compressed .npz file."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = PushWorldConfig(
        image_size=image_size,
        max_steps=max_steps,
        task=task,
        block_target_min=block_target_min,
        block_target_max=block_target_max,
    )
    env = PushWorld(cfg, seed=seed)
    records = []
    # Expert episodes first; filter for successful ones when needed downstream.
    for i in range(num_expert):
        ep = collect_episode(env, policy="expert", seed=seed * 100000 + i, action_noise=action_noise)
        records.append(("expert", _pad_episode(ep, max_steps, image_size)))
    for i in range(num_random):
        ep = collect_episode(env, policy="random", seed=seed * 100000 + 50000 + i, action_noise=0.0)
        records.append(("random", _pad_episode(ep, max_steps, image_size)))

    # Shuffle episode order deterministically.
    order = rng.permutation(len(records))
    records = [records[i] for i in order]

    pixels = np.stack([r[1]["pixels"] for r in records], axis=0)
    actions = np.stack([r[1]["actions"] for r in records], axis=0)
    states = np.stack([r[1]["states"] for r in records], axis=0)
    goals = np.stack([r[1]["goal"] for r in records], axis=0)
    success = np.stack([r[1]["success"] for r in records], axis=0)
    lengths = np.stack([r[1]["length"] for r in records], axis=0)
    sources = np.asarray([r[0] for r in records])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        pixels=pixels,
        actions=actions,
        states=states,
        goals=goals,
        success=success,
        length=lengths,
        sources=sources,
    )
    meta = {
        "path": str(out_path),
        "num_episodes": int(len(records)),
        "num_expert": int(num_expert),
        "num_random": int(num_random),
        "image_size": int(image_size),
        "max_steps": int(max_steps),
        "action_noise": float(action_noise),
        "task": task,
        "block_target_min": float(block_target_min),
        "block_target_max": float(block_target_max),
        "success_rate": float(success.mean()),
        "expert_success_rate": float(success[sources == "expert"].mean()) if np.any(sources == "expert") else 0.0,
        "mean_length": float(lengths.mean()),
        "shapes": {
            "pixels": list(pixels.shape),
            "actions": list(actions.shape),
            "states": list(states.shape),
            "goals": list(goals.shape),
        },
    }
    meta_path = out_path.with_suffix(".meta.json")
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


class TrajectoryDataset:
    """In-memory trajectory store with random clip samplers.

    All arrays are small enough for the prototype (a few hundred episodes) to
    live in RAM.  For larger datasets, replace the sampling methods with a
    memory-mapped dataset or a streaming loader.
    """

    def __init__(self, path: str | Path, max_episodes: Optional[int] = None, success_only: bool = False):
        self.path = Path(path)
        data = np.load(self.path, allow_pickle=False)
        self.pixels = data["pixels"].astype(np.uint8)
        self.actions = data["actions"].astype(np.float32)
        self.states = data["states"].astype(np.float32)
        self.goals = data["goals"].astype(np.uint8)
        self.success = data["success"].astype(bool)
        self.length = data["length"].astype(np.int64)
        self.sources = data["sources"] if "sources" in data else np.full(len(self.length), "expert")
        if success_only:
            idx = np.where(self.success)[0]
            self.pixels = self.pixels[idx]
            self.actions = self.actions[idx]
            self.states = self.states[idx]
            self.goals = self.goals[idx]
            self.success = self.success[idx]
            self.length = self.length[idx]
            self.sources = self.sources[idx]
        if max_episodes is not None:
            n = min(int(max_episodes), len(self.length))
            self.pixels = self.pixels[:n]
            self.actions = self.actions[:n]
            self.states = self.states[:n]
            self.goals = self.goals[:n]
            self.success = self.success[:n]
            self.length = self.length[:n]
            self.sources = self.sources[:n]
        self.num_episodes = len(self.length)
        self.max_steps = self.pixels.shape[1]
        self.image_size = self.pixels.shape[2]
        self.action_dim = self.actions.shape[-1]

    def __len__(self) -> int:
        return self.num_episodes

    def sample_clip(
        self,
        batch_size: int,
        frames: int,
        rng: np.random.Generator,
        success_only: bool = False,
        max_start: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """Return clips of ``frames`` consecutive frames and frames-1 actions.

        ``frames >= 2``.  Each clip starts at a valid transition inside an
        episode; the final stored frame is used as the goal image.
        """
        if frames < 2:
            raise ValueError("frames must be >= 2")
        eligible = np.where(self.success)[0] if success_only else np.arange(self.num_episodes)
        # Need at least `frames` frames.  A successful episode of length L has
        # valid frames 0..L-1.
        starts = []
        eps = []
        for _ in range(batch_size):
            for _try in range(1000):
                e = int(eligible[rng.integers(0, len(eligible))])
                L = int(self.length[e])
                hi = L - frames
                if hi >= 0:
                    t = int(rng.integers(0, hi + 1))
                    if max_start is not None:
                        t = min(t, max_start)
                    eps.append(e)
                    starts.append(t)
                    break
            else:
                raise RuntimeError("No episode long enough for requested clip")
        e = np.asarray(eps)
        t = np.asarray(starts)
        idx = t[:, None] + np.arange(frames)[None, :]
        pixels = self.pixels[e[:, None], idx]  # [B, T, H, W, 3]
        # actions: transition at time t uses actions[t]; there are frames-1.
        a_idx = t[:, None] + np.arange(frames - 1)[None, :]
        actions = self.actions[e[:, None], a_idx]
        states = self.states[e[:, None], idx]
        goals = self.goals[e]
        return {
            "pixels": pixels,
            "actions": actions,
            "states": states,
            "goals": goals,
            "episode": e,
            "start": t,
            "success": self.success[e],
            "length": self.length[e],
        }

    def sample_policy_batch(
        self,
        batch_size: int,
        horizon: int,
        rng: np.random.Generator,
        success_only: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Sample current frame, goal frame, and a horizon action chunk."""
        eligible = np.where(self.success)[0] if success_only else np.arange(self.num_episodes)
        eps, starts = [], []
        for _ in range(batch_size):
            for _try in range(1000):
                e = int(eligible[rng.integers(0, len(eligible))])
                L = int(self.length[e])
                # Leave one frame for the final observation; allow chunks up to L-1.
                if L - 1 >= horizon:
                    t = int(rng.integers(0, L - horizon))
                    eps.append(e)
                    starts.append(t)
                    break
            else:
                raise RuntimeError("No episode long enough for policy chunk")
        e = np.asarray(eps)
        t = np.asarray(starts)
        idx = t[:, None] + np.arange(horizon)[None, :]
        current = self.pixels[e, t]
        goal = self.goals[e]
        actions = self.actions[e[:, None], idx]
        states = self.states[e, t]
        return {
            "current": current,
            "goal": goal,
            "actions": actions,
            "states": states,
            "episode": e,
            "start": t,
            "success": self.success[e],
        }

    def get_episode(self, episode: int) -> Dict[str, np.ndarray]:
        return {
            "pixels": self.pixels[episode],
            "actions": self.actions[episode],
            "states": self.states[episode],
            "goal": self.goals[episode],
            "success": bool(self.success[episode]),
            "length": int(self.length[episode]),
        }
