"""Roll out the fast policy and compute metacognitive-gate features."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from hjepa_lab.envs.push_world import PushWorld
from hjepa_lab.models.hierarchy import HierarchicalJEPA
from hjepa_lab.models.policy import PolicyEnsemble
from hjepa_lab.utils.tensor import image_batch_to_nchw

GATE_FEATURE_NAMES = [
    "goal_dist_z1",
    "goal_dist_z2",
    "policy_std",
    "policy_action_norm",
    "agent_block_dist",
    "block_target_dist",
    "agent_target_dist",
    "latent_cur_norm",
    "latent_goal_norm",
]


@torch.no_grad()
def encode_goal(
    world: HierarchicalJEPA,
    goal_obs: np.ndarray,
    device: torch.device,
    proprio: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if goal_obs.ndim == 3:
        goal_obs = goal_obs[None]
    x = image_batch_to_nchw(goal_obs, device=device)
    z1 = world.level1.encode(x.unsqueeze(1), proprio)[:, 0]
    z2 = world.level2.encode(z1)
    return z1, z2


@torch.no_grad()
def encode_current(
    world: HierarchicalJEPA,
    obs: np.ndarray,
    device: torch.device,
    proprio: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if obs.ndim == 3:
        obs = obs[None]
    x = image_batch_to_nchw(obs, device=device)
    z1 = world.level1.encode(x.unsqueeze(1), proprio)[:, 0]
    z2 = world.level2.encode(z1)
    return z1, z2


@torch.no_grad()
def encode_z1(
    world: HierarchicalJEPA,
    obs: np.ndarray,
    device: torch.device,
    proprio: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if obs.ndim == 3:
        obs = obs[None]
    x = image_batch_to_nchw(obs, device=device)
    return world.level1.encode(x.unsqueeze(1), proprio)[:, 0]


@torch.no_grad()
def policy_forward(
    policy: torch.nn.Module,
    world: HierarchicalJEPA,
    current_obs: np.ndarray,
    goal_obs: np.ndarray,
    device: torch.device,
    current_level: int = 1,
    goal_level: int = 2,
    current_proprio: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Return mean action chunk, ensemble std (or None), z_cur, z_goal."""
    z1_cur, z2_cur = encode_current(world, current_obs, device, current_proprio)
    z1_goal, z2_goal = encode_goal(world, goal_obs, device)
    z_cur = z1_cur if current_level == 1 else z2_cur
    z_goal = z1_goal if goal_level == 1 else z2_goal
    if isinstance(policy, PolicyEnsemble):
        mean, std = policy(z_cur, z_goal)
    else:
        mean = policy(z_cur, z_goal)
        std = None
    return mean, std, z_cur, z_goal


@torch.no_grad()
def compute_gate_features(
    world: HierarchicalJEPA,
    policy: torch.nn.Module,
    obs: np.ndarray,
    goal_obs: np.ndarray,
    state: np.ndarray,
    device: torch.device,
    current_level: int = 1,
    goal_level: int = 2,
) -> np.ndarray:
    proprio = torch.from_numpy(np.asarray(state[6:10], dtype=np.float32)).unsqueeze(0).to(device)
    z1_cur, z2_cur = encode_current(world, obs, device, proprio)
    z1_goal, z2_goal = encode_goal(world, goal_obs, device)
    z_cur = z1_cur if current_level == 1 else z2_cur
    z_goal = z1_goal if goal_level == 1 else z2_goal
    if isinstance(policy, PolicyEnsemble):
        mean, std = policy(z_cur, z_goal)
    else:
        mean = policy(z_cur, z_goal)
        std = None
    goal_dist_z1 = float(torch.linalg.norm(z1_cur - z1_goal, dim=-1).mean().cpu())
    goal_dist_z2 = float(torch.linalg.norm(z2_cur - z2_goal, dim=-1).mean().cpu())
    policy_std = float(std.mean().cpu()) if std is not None else 0.0
    policy_action_norm = float(mean.norm(dim=-1).mean().cpu())
    agent = np.asarray(state[0:2], dtype=np.float32)
    block = np.asarray(state[2:4], dtype=np.float32)
    target = np.asarray(state[4:6], dtype=np.float32)
    agent_block_dist = float(np.linalg.norm(agent - block))
    block_target_dist = float(np.linalg.norm(block - target))
    agent_target_dist = float(np.linalg.norm(agent - target))
    latent_cur_norm = float(z_cur.norm(dim=-1).mean().cpu())
    latent_goal_norm = float(z_goal.norm(dim=-1).mean().cpu())
    return np.asarray(
        [
            goal_dist_z1,
            goal_dist_z2,
            policy_std,
            policy_action_norm,
            agent_block_dist,
            block_target_dist,
            agent_target_dist,
            latent_cur_norm,
            latent_goal_norm,
        ],
        dtype=np.float32,
    )


@torch.no_grad()
def run_policy_episode(
    env: PushWorld,
    state: np.ndarray,
    goal_obs: np.ndarray,
    world: HierarchicalJEPA,
    policy: torch.nn.Module,
    device: torch.device,
    current_level: int = 1,
    goal_level: int = 2,
    max_steps: Optional[int] = None,
    replan_every: int = 1,
    deterministic: bool = True,
) -> Dict[str, Any]:
    """Run the fast policy in the simulator from a stored state.

    The goal latent is encoded once; the current latent is encoded at each
    replanning step.  With ``replan_every=1`` this is a closed-loop controller;
    larger values execute an action chunk open-loop.
    """
    obs, info = env.set_state(state)
    z1_goal, z2_goal = encode_goal(world, goal_obs, device)
    z_goal = z1_goal if goal_level == 1 else z2_goal
    steps = 0
    chunk = None
    chunk_idx = 0
    max_steps = int(max_steps or env.cfg.max_steps)
    while steps < max_steps:
        if chunk is None or chunk_idx >= chunk.shape[0] or steps % max(1, replan_every) == 0:
            proprio = torch.from_numpy(
                np.concatenate([env.agent_vel, env.block_vel]).astype(np.float32)
            ).unsqueeze(0).to(device)
            z1_cur, z2_cur = encode_current(world, obs, device, proprio)
            z_cur = z1_cur if current_level == 1 else z2_cur
            if isinstance(policy, PolicyEnsemble):
                mean, _ = policy(z_cur, z_goal)
            else:
                mean = policy(z_cur, z_goal)
            chunk = mean[0].detach().cpu().numpy()
            chunk_idx = 0
        action = np.clip(chunk[chunk_idx], -1.0, 1.0).astype(np.float32)
        chunk_idx += 1
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        if terminated or truncated:
            break
    return {
        "success": int(bool(info.get("success", False))),
        "steps": int(steps),
        "length": int(env.step_count),
    }
