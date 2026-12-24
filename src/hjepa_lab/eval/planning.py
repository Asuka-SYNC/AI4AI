"""CEM planning in a hierarchical JEPA latent world model.

Planning is intentionally small and self-contained.  It is used for evaluation
and for generating planner labels for amortized policies; the fast policy is
what should dominate at deployment time.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from hjepa_lab.models.hierarchy import HierarchicalJEPA


def _cem(
    evaluate_fn,
    sample_shape: Tuple[int, ...],
    samples: int,
    iters: int,
    topk: int,
    init_std: float = 0.9,
    min_std: float = 0.05,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> Tuple[torch.Tensor, float]:
    """Generic cross-entropy method over actions in [-1, 1]."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    mean = torch.zeros(sample_shape, device=device)
    std = torch.full(sample_shape, init_std, device=device)
    best = None
    best_cost = float("inf")
    for it in range(max(1, iters)):
        noise = torch.randn((samples, *sample_shape), generator=gen, device=device)
        candidates = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(-1.0, 1.0)
        costs = evaluate_fn(candidates)  # [samples]
        costs = torch.as_tensor(costs, device=device).reshape(-1)
        idx = costs.argsort()[: max(1, min(topk, samples))]
        elites = candidates[idx]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0).clamp_min(min_std)
        c = float(costs[idx[0]].detach().cpu())
        if c < best_cost:
            best_cost = c
            best = candidates[idx[0]].detach()
    assert best is not None
    return best, best_cost


@torch.no_grad()
def plan_level2(
    model: HierarchicalJEPA,
    z2_hist: torch.Tensor,
    goal_z2: torch.Tensor,
    horizon: int = 2,
    samples: int = 24,
    iters: int = 1,
    topk: int = 6,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Plan macro-action chunks at the abstract level.

    z2_hist: [1, H2, D2] (current coarse context; repeated if needed)
    goal_z2: [1, D2]
    Returns macro actions [H, stride, A] and predicted z2 sequence [H, D2].
    """
    if goal_z2.ndim == 1:
        goal_z2 = goal_z2.unsqueeze(0)
    if goal_z2.ndim == 3:
        goal_z2 = goal_z2[:, 0, :]
    device = z2_hist.device
    stride = model.stride
    action_dim = model.level1.action_dim
    H = int(horizon)
    z_hist = z2_hist

    def evaluate(candidates: torch.Tensor) -> torch.Tensor:
        # candidates: [S, H, stride, A]
        s = candidates.shape[0]
        macro = candidates.reshape(s, H, stride * action_dim)
        a_emb = model.level2.embed_actions(macro)  # [S, H, Ae2]
        z_rep = z_hist.expand(s, -1, -1)
        pred = model.level2.predictor.rollout(z_rep, a_emb)  # [S, H, D2]
        # Final distance to the goal; a small intermediate shaping term helps
        # when the horizon is longer than one macro step.
        final = pred[:, -1, :]
        goal = goal_z2.expand(s, -1)
        cost = (final - goal).pow(2).mean(dim=-1)
        if H > 1:
            # Encourage monotone progress toward the goal at intermediate steps.
            dists = (pred - goal.unsqueeze(1)).pow(2).mean(dim=-1)
            cost = cost + 0.15 * dists.mean(dim=1)
        return cost

    best, _ = _cem(
        evaluate,
        sample_shape=(H, stride, action_dim),
        samples=samples,
        iters=iters,
        topk=topk,
        device=device,
        seed=seed,
    )
    # Re-evaluate the best sequence to obtain its predicted latent subgoals.
    macro = best.reshape(1, H, stride * action_dim)
    a_emb = model.level2.embed_actions(macro)
    pred = model.level2.predictor.rollout(z_hist, a_emb)[0]  # [H, D2]
    return {"actions": best, "predicted_z2": pred}


@torch.no_grad()
def plan_level1(
    model: HierarchicalJEPA,
    z1_hist: torch.Tensor,
    subgoal_z2: torch.Tensor,
    horizon: int,
    samples: int = 24,
    iters: int = 1,
    topk: int = 6,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Plan primitive actions at the fast level to reach an abstract subgoal.

    The cost is computed in the *upper* level's latent space, matching the
    H-JEPA idea that lower-level predictions are evaluated through the upper
    encoder.
    """
    if subgoal_z2.ndim == 1:
        subgoal_z2 = subgoal_z2.unsqueeze(0)
    if subgoal_z2.ndim == 3:
        subgoal_z2 = subgoal_z2[:, 0, :]
    device = z1_hist.device
    H = int(horizon)
    action_dim = model.level1.action_dim
    z_hist = z1_hist

    def evaluate(candidates: torch.Tensor) -> torch.Tensor:
        s = candidates.shape[0]
        a_emb = model.level1.embed_actions(candidates)  # [S, H, Ae1]
        z_rep = z_hist.expand(s, -1, -1)
        pred = model.level1.predictor.rollout(z_rep, a_emb)  # [S, H, D1]
        z_final = pred[:, -1, :]
        z2_final = model.level2.encode(z_final)  # [S, D2]
        goal = subgoal_z2.expand(s, -1)
        return (z2_final - goal).pow(2).mean(dim=-1)

    best, _ = _cem(
        evaluate,
        sample_shape=(H, action_dim),
        samples=samples,
        iters=iters,
        topk=topk,
        device=device,
        seed=seed,
    )
    a_emb = model.level1.embed_actions(best.unsqueeze(0))
    pred = model.level1.predictor.rollout(z1_hist, a_emb)[0]
    return {"actions": best, "predicted_z1": pred}


def stack_history(z_hist: Optional[torch.Tensor], z_current: torch.Tensor, history: int) -> torch.Tensor:
    """Ensure a context tensor has ``history`` entries (repeat current if short)."""
    if z_hist is None:
        z_hist = z_current.unsqueeze(1).expand(-1, history, -1)
    else:
        if z_hist.shape[1] < history:
            pad = z_hist[:, :1].expand(-1, history - z_hist.shape[1], -1)
            z_hist = torch.cat([pad, z_hist], dim=1)
        z_hist = z_hist[:, -history:]
    return z_hist


@torch.no_grad()
def run_planner_episode(
    env,
    state: np.ndarray,
    goal_obs: np.ndarray,
    world: HierarchicalJEPA,
    device: torch.device,
    top_horizon: int = 1,
    low_horizon: int = 4,
    samples: int = 24,
    iters: int = 1,
    topk: int = 6,
    seed: int = 0,
    history1: int = 3,
    history2: int = 2,
    max_steps: Optional[int] = None,
):
    """Run closed-loop hierarchical CEM planning in the simulator."""
    from collections import deque
    from hjepa_lab.eval.rollout import encode_current, encode_goal, encode_z1

    obs, info = env.set_state(state)
    z1_goal, z2_goal = encode_goal(world, goal_obs, device)
    proprio = torch.from_numpy(np.concatenate([env.agent_vel, env.block_vel]).astype(np.float32)).unsqueeze(0).to(device)
    z1_cur, z2_cur = encode_current(world, obs, device, proprio)
    z1_hist = deque([z1_cur] * history1, maxlen=history1)
    z2_hist = deque([z2_cur] * history2, maxlen=history2)
    steps = 0
    plans = 0
    max_steps = int(max_steps or env.cfg.max_steps)
    stride = int(world.stride)
    done = False
    while steps < max_steps and not done:
        z2_ctx = torch.stack(list(z2_hist), dim=1)  # [1, H2, D2]
        top = plan_level2(
            world,
            z2_hist=z2_ctx,
            goal_z2=z2_goal,
            horizon=top_horizon,
            samples=samples,
            iters=iters,
            topk=topk,
            seed=seed + plans * 17,
        )
        subgoal = top["predicted_z2"][0:1]  # [1, D2]
        z1_ctx = torch.stack(list(z1_hist), dim=1)  # [1, H1, D1]
        low = plan_level1(
            world,
            z1_hist=z1_ctx,
            subgoal_z2=subgoal,
            horizon=low_horizon,
            samples=samples,
            iters=iters,
            topk=topk,
            seed=seed + plans * 17 + 1,
        )
        actions = low["actions"].detach().cpu().numpy()
        plans += 1
        z1_new = None
        for a in actions[: max(1, low_horizon)]:
            obs, reward, terminated, truncated, info = env.step(a.astype(np.float32))
            steps += 1
            proprio = torch.from_numpy(np.concatenate([env.agent_vel, env.block_vel]).astype(np.float32)).unsqueeze(0).to(device)
            z1_new = encode_z1(world, obs, device, proprio)
            z1_hist.append(z1_new)
            if terminated or truncated:
                done = True
                break
        if not done:
            # One new coarse latent per block, regardless of low-level horizon.
            z2_new = world.level2.encode(z1_new)
            z2_hist.append(z2_new)
    return {"success": int(bool(info.get("success", False))), "steps": int(steps), "plans": int(plans)}
