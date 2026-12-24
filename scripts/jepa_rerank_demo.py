#!/usr/bin/env python
"""Causal utility test: does JEPA prediction improve action selection?

We compare the fast policy against a JEPA reranker:
  * the policy proposes an action chunk;
  * a set of perturbed chunks is scored by a JEPA level-1 rollout,
    comparing predicted level-2 latents with the goal latent;
  * the lowest-cost chunk's first action is executed.

Success is measured on the same reach validation episodes.  A negative/no-gain
result is useful: it means the current JEPA is not yet useful for control.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from hjepa_lab.config import parse_args, resolve_config, pick_device
from hjepa_lab.data.collect import TrajectoryDataset
from hjepa_lab.envs.push_world import PushWorld, PushWorldConfig
from hjepa_lab.eval.rollout import encode_current, encode_goal
from hjepa_lab.models.factory import build_hierarchy, build_policy
from hjepa_lab.models.policy import PolicyEnsemble
from hjepa_lab.reasoning import JEPAQuery
from hjepa_lab.utils.logging import save_json
from hjepa_lab.utils.seed import set_seed


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    device = pick_device(cfg)
    set_seed(int(cfg.get("seed", 0)))
    threads = int(cfg.get("num_threads", 0) or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/reach"))
    world_path = Path(cfg.policy.world_model)
    policy_path = Path(cfg.gate.policy)
    world = build_hierarchy(cfg, action_dim=2, image_size=48)
    ck = torch.load(world_path, map_location="cpu", weights_only=False)
    world.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=False)
    world.to(device).eval()
    for p in world.parameters():
        p.requires_grad_(False)
    pc = cfg.get("policy", {})
    horizon = int(pc.get("horizon", 4))
    n_members = int(pc.get("n_members", 3))
    embed_dim = int(cfg.get("model", {}).get("embed_dim", 128))
    level2_dim = int(cfg.get("hierarchy", {}).get("level2_embed_dim", embed_dim))
    policies = torch.nn.ModuleList(
        [build_policy(cfg, current_dim=embed_dim, goal_dim=level2_dim, action_dim=2, horizon=horizon) for _ in range(n_members)]
    )
    policy = PolicyEnsemble(list(policies)).to(device).eval()
    pck = torch.load(policy_path, map_location="cpu", weights_only=False)
    policy.load_state_dict(pck["model"] if isinstance(pck, dict) and "model" in pck else pck, strict=True)
    for p in policy.parameters():
        p.requires_grad_(False)
    query = JEPAQuery(world, device)
    val_ds = TrajectoryDataset(cfg.data.val_path, max_episodes=cfg.data.get("max_val_episodes"), success_only=True)
    env = PushWorld(PushWorldConfig(image_size=val_ds.image_size, max_steps=val_ds.max_steps, task=str(cfg.data.get("task", "reach"))), seed=0)
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 33)
    n_eval = min(int(cfg.get("reasoning", {}).get("rerank_eval_episodes", 20)), len(val_ds))
    n_candidates = int(cfg.get("reasoning", {}).get("rerank_candidates", 8))

    @torch.no_grad()
    def run(ep, rerank: bool):
        obs, info = env.set_state(ep["states"][0])
        z1_goal, z2_goal = encode_goal(world, ep["goal"], device)
        goal = z2_goal
        steps = 0
        max_steps = int(env.cfg.max_steps)
        while steps < max_steps:
            proprio = torch.from_numpy(np.concatenate([env.agent_vel, env.block_vel]).astype(np.float32)).unsqueeze(0).to(device)
            z1_cur, _ = encode_current(world, obs, device, proprio)
            mean, std = policy(z1_cur, goal)
            if rerank:
                base = mean[0]  # [H, A]
                cands = [base]
                for k in range(n_candidates - 1):
                    scale = 0.25 * (k + 1)
                    noise = torch.randn_like(base) * std[0] * scale
                    cands.append((base + noise).clamp(-1, 1))
                cand_tensor = torch.stack(cands, dim=0)  # [M, H, A]
                costs = query.score_action_candidates(z1_cur.unsqueeze(1), goal, cand_tensor)
                action = cand_tensor[int(costs.argmin().item()), 0].detach().cpu().numpy()
            else:
                action = mean[0, 0].detach().cpu().numpy()
            obs, reward, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
            steps += 1
            if terminated or truncated:
                break
        return bool(env.success), steps

    base_ok = 0
    rerank_ok = 0
    base_steps, rerank_steps = [], []
    for i in range(n_eval):
        ep = val_ds.get_episode(i)
        ok, steps = run(ep, False)
        base_ok += int(ok)
        base_steps.append(steps)
        ok2, steps2 = run(ep, True)
        rerank_ok += int(ok2)
        rerank_steps.append(steps2)
    metrics = {
        "episodes": n_eval,
        "base_success": base_ok / max(1, n_eval),
        "jepa_rerank_success": rerank_ok / max(1, n_eval),
        "base_mean_steps": float(np.mean(base_steps)),
        "jepa_rerank_mean_steps": float(np.mean(rerank_steps)),
        "candidates": n_candidates,
        "world_model": str(world_path),
        "policy": str(policy_path),
    }
    out_dir = run_dir / "reasoning_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "jepa_rerank_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
