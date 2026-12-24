#!/usr/bin/env python
"""Distill the latent CEM planner into a fast goal-conditioned policy.

This is a compact, single-level version of the H-JEPA amortization idea: sample
states/goals from the data, run the latent planner to obtain action chunks, and
train a goal-conditioned MLP to reproduce them.  A full two-level amortization
(macro-action proposals + low-level action decoder) is a direct extension of
this script.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hjepa_lab.config import parse_args, resolve_config, pick_device, to_plain
from hjepa_lab.data.collect import TrajectoryDataset
from hjepa_lab.eval.planning import plan_level1
from hjepa_lab.models.factory import build_hierarchy, build_policy
from hjepa_lab.models.policy import PolicyEnsemble
from hjepa_lab.utils.logging import MetricLogger, count_parameters, save_json
from hjepa_lab.utils.seed import set_seed
from hjepa_lab.utils.tensor import image_batch_to_nchw


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    device = pick_device(cfg)
    set_seed(int(cfg.get("seed", 0)))
    threads = int(cfg.get("num_threads", 0) or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/smoke")) / "distill"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    logger = MetricLogger(run_dir / "logs", use_tensorboard=bool(cfg.get("tensorboard", False)))
    print(f"[distill] device={device}")

    ds = TrajectoryDataset(cfg.data.val_path, max_episodes=cfg.data.get("max_val_episodes"), success_only=True)
    dc = cfg.get("distill", {})
    world_path = Path(dc.get("world_model", Path(cfg.get("run_dir", "artifacts/runs/smoke")) / "hjepa/checkpoints/best.pt"))
    world = build_hierarchy(cfg, action_dim=ds.action_dim, image_size=ds.image_size)
    ck = torch.load(world_path, map_location="cpu", weights_only=False)
    world.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=False)
    world.to(device).eval()
    for p in world.parameters():
        p.requires_grad_(False)

    pc = cfg.get("policy", {})
    horizon = int(pc.get("horizon", 4))
    current_level = int(pc.get("current_level", 1))
    goal_level = int(pc.get("goal_level", 2))
    n_members = int(dc.get("n_members", pc.get("n_members", 1)))
    embed_dim = int(cfg.get("model", {}).get("embed_dim", 128))
    level2_dim = int(cfg.get("hierarchy", {}).get("level2_embed_dim", embed_dim))
    current_dim = embed_dim if current_level == 1 else level2_dim
    goal_dim = embed_dim if goal_level == 1 else level2_dim
    policies = nn.ModuleList(
        [build_policy(cfg, current_dim=current_dim, goal_dim=goal_dim, action_dim=ds.action_dim, horizon=horizon) for _ in range(n_members)]
    )
    model = PolicyEnsemble(list(policies)).to(device)
    print(f"[distill] policy parameters={count_parameters(model):,}")

    n_samples = int(dc.get("num_samples", 64))
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 123)
    batch = ds.sample_policy_batch(n_samples, 1, rng, success_only=True)
    cur = image_batch_to_nchw(batch["current"], device=device).unsqueeze(1)
    goal = image_batch_to_nchw(batch["goal"], device=device).unsqueeze(1)
    states = torch.from_numpy(np.asarray(batch["states"])).float().to(device)
    proprio_cur = states[:, 6:10].unsqueeze(1)
    proprio_goal = torch.zeros_like(proprio_cur)
    with torch.no_grad():
        z1_cur = world.level1.encode(cur, proprio_cur)[:, 0]
        z1_goal = world.level1.encode(goal, proprio_goal)[:, 0]
        z2_goal = world.level2.encode(z1_goal)
        z_cur = z1_cur if current_level == 1 else world.level2.encode(z1_cur)
        z_goal = z1_goal if goal_level == 1 else z2_goal
    labels = []
    samples = int(dc.get("planner_samples", 16))
    iters = int(dc.get("planner_iters", 1))
    topk = int(dc.get("planner_topk", 4))
    for i in range(n_samples):
        z1_hist = z1_cur[i : i + 1].unsqueeze(1)
        out = plan_level1(
            world,
            z1_hist=z1_hist,
            subgoal_z2=z2_goal[i : i + 1],
            horizon=horizon,
            samples=samples,
            iters=iters,
            topk=topk,
            seed=i,
        )
        labels.append(out["actions"].detach().cpu().numpy())
    labels = torch.from_numpy(np.stack(labels)).float().to(device)  # [N, H, A]
    print(f"[distill] collected {labels.shape[0]} planner labels")

    opt = torch.optim.AdamW(model.parameters(), lr=float(dc.get("lr", 5e-4)), weight_decay=0.01)
    steps = int(dc.get("max_steps", 300))
    batch_size = int(dc.get("batch_size", 32))
    best = float("inf")
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, len(labels), (min(batch_size, len(labels)),), device=device)
        losses = []
        for pol in model.policies:
            pred = pol(z_cur[idx], z_goal[idx])
            losses.append(F.mse_loss(pred, labels[idx]))
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == 1:
            logger.log({"distill/loss": float(loss.detach().cpu())}, step)
            print(f"[distill] step {step}/{steps} loss={float(loss.detach().cpu()):.4f}")
        best = min(best, float(loss.detach().cpu()))
    torch.save(
        {"model": model.state_dict(), "step": steps, "loss": best, "config": to_plain(cfg)},
        run_dir / "checkpoints" / "best.pt",
    )
    save_json(run_dir / "metrics.json", {"num_samples": n_samples, "final_loss": float(loss.detach().cpu()), "best_loss": best})
    logger.log({"event": "done", "best_loss": best, "steps": steps}, step=steps)
    logger.close()
    print(f"done: {run_dir / 'checkpoints/best.pt'}")


if __name__ == "__main__":
    main()
