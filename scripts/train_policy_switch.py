#!/usr/bin/env python
"""Fine-tune the goal-conditioned fast policy on cross-episode goal switches.

The original policy only saw each episode's own final frame as its goal.  The
closed-loop demo showed that it generalizes poorly when a new instruction
changes the goal mid-task.  This script augments training with arbitrary
(current state, other episode's goal) pairs, with expert action chunks as
labels, and mixes them with the original data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hjepa_lab.config import parse_args, resolve_config, pick_device
from hjepa_lab.data.collect import TrajectoryDataset
from hjepa_lab.envs.push_world import PushWorld, PushWorldConfig
from hjepa_lab.models.factory import build_hierarchy, build_policy
from hjepa_lab.models.policy import PolicyEnsemble
from hjepa_lab.training.common import make_scheduler
from hjepa_lab.utils.logging import save_json, count_parameters
from hjepa_lab.utils.seed import set_seed


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    device = pick_device(cfg)
    set_seed(int(cfg.get("seed", 0)))
    threads = int(cfg.get("num_threads", 0) or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/reach")) / "policy_switch"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    print(f"[policy_switch] device={device}")

    world_path = Path(cfg.policy.world_model)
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
    policies = nn.ModuleList(
        [build_policy(cfg, current_dim=embed_dim, goal_dim=level2_dim, action_dim=2, horizon=horizon) for _ in range(n_members)]
    )
    model = PolicyEnsemble(list(policies)).to(device)
    base_path = Path(cfg.gate.policy)
    if not base_path.exists():
        base_path = run_dir.parent / "policy/checkpoints/best.pt"
    if base_path.exists():
        ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=True)
        print(f"[policy_switch] initialized from {base_path}")
    print(f"[policy_switch] parameters={count_parameters(model):,}")

    train_ds = TrajectoryDataset(cfg.data.train_path, max_episodes=cfg.data.get("max_train_episodes"), success_only=True)
    val_ds = TrajectoryDataset(cfg.data.val_path, max_episodes=cfg.data.get("max_val_episodes"), success_only=True)
    tc = cfg.get("policy_train", {})
    max_steps = int(tc.get("max_steps", 300))
    batch_size = int(tc.get("batch_size", 32))
    lr = float(tc.get("lr", 3e-4))
    wd = float(tc.get("weight_decay", 0.01))
    grad_clip = float(tc.get("grad_clip", 1.0))
    warmup = int(tc.get("warmup_steps", 0))
    min_lr_ratio = float(tc.get("min_lr_ratio", 0.05))
    switch_fraction = float(cfg.get("policy_switch", {}).get("switch_fraction", 0.7))
    env = PushWorld(PushWorldConfig(image_size=train_ds.image_size, max_steps=train_ds.max_steps, task=str(cfg.data.get("task", "reach"))), seed=123)
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 99)

    @torch.no_grad()
    def encode_batch(current_pixels, goal_pixels, current_states):
        cur = torch.from_numpy(current_pixels).float().div_(255.0).permute(0, 3, 1, 2).to(device)
        goal = torch.from_numpy(goal_pixels).float().div_(255.0).permute(0, 3, 1, 2).to(device)
        proprio_cur = torch.from_numpy(np.asarray(current_states)[:, 6:10]).float().to(device).unsqueeze(1)
        proprio_goal = torch.zeros_like(proprio_cur)
        z1_cur = world.level1.encode(cur.unsqueeze(1), proprio_cur)[:, 0]
        z1_goal = world.level1.encode(goal.unsqueeze(1), proprio_goal)[:, 0]
        z2_cur = world.level2.encode(z1_cur)
        z2_goal = world.level2.encode(z1_goal)
        return z1_cur, z2_goal

    def switch_batch(n: int):
        """Current states from random episodes, goals from other episodes."""
        cur_imgs, goals, actions, states = [], [], [], []
        for _ in range(n):
            e_cur = int(rng.integers(0, len(train_ds)))
            e_goal = int(rng.integers(0, len(train_ds)))
            L = int(train_ds.length[e_cur])
            t = int(rng.integers(0, max(1, L - horizon)))
            target = train_ds.states[e_goal, 0, 4:6]  # target marker (constant in an episode)
            env.set_state(train_ds.states[e_cur, t])
            env.set_target(target)
            cur_imgs.append(env.render())
            states.append(env.state())
            goals.append(train_ds.goals[e_goal])
            aa = []
            for _h in range(horizon):
                a = env.expert_action(noise=0.02, rng=np.random.default_rng(int(rng.integers(0, 2**31 - 1))))
                aa.append(a)
                env.step(a)
            actions.append(np.stack(aa))
        return (
            np.stack(cur_imgs),
            np.stack(goals),
            np.stack(actions).astype(np.float32),
            np.stack(states).astype(np.float32),
        )

    def original_batch(n: int):
        b = train_ds.sample_policy_batch(n, horizon, rng, success_only=True)
        return b["current"], b["goal"], b["actions"], b["states"]

    def loss_on(images, goals, actions, states):
        z_cur, z_goal = encode_batch(images, goals, states)
        target = torch.from_numpy(actions).float().to(device)
        losses = [F.mse_loss(pol(z_cur, z_goal), target) for pol in model.policies]
        return torch.stack(losses).mean()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = make_scheduler(opt, max_steps=max_steps, warmup_steps=warmup, min_lr_ratio=min_lr_ratio)
    best = float("inf")
    for step in range(1, max_steps + 1):
        model.train()
        n_switch = max(1, int(batch_size * switch_fraction))
        n_orig = max(1, batch_size - n_switch)
        c1, g1, a1, s1 = switch_batch(n_switch)
        c2, g2, a2, s2 = original_batch(n_orig)
        images = np.concatenate([c1, c2], axis=0)
        goals = np.concatenate([g1, g2], axis=0)
        actions = np.concatenate([a1, a2], axis=0)
        states = np.concatenate([s1, s2], axis=0)
        loss = loss_on(images, goals, actions, states)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        scheduler.step()
        if step % 20 == 0 or step == 1:
            print(f"[policy_switch] step {step}/{max_steps} loss={float(loss.detach().cpu()):.4f}")
        if step % 100 == 0 or step == max_steps:
            # validate on original val and on a small switch set
            model.eval()
            with torch.no_grad():
                vb = val_ds.sample_policy_batch(64, horizon, np.random.default_rng(4242), success_only=True)
                vloss = loss_on(vb["current"], vb["goal"], vb["actions"], vb["states"])
                sc, sg, sa, ss = switch_batch(64)
                sloss = loss_on(sc, sg, sa, ss)
            print(f"[policy_switch] val step {step}: orig={float(vloss):.4f} switch={float(sloss):.4f}")
            if float(vloss) < best:
                best = float(vloss)
                torch.save({"model": model.state_dict(), "step": step, "val_loss": float(vloss)}, run_dir / "checkpoints/best.pt")
    torch.save({"model": model.state_dict(), "step": max_steps, "val_loss": best}, run_dir / "checkpoints/last.pt")
    save_json(run_dir / "metrics.json", {"best_val_loss": best, "steps": max_steps, "switch_fraction": switch_fraction})
    print(f"done: {run_dir / 'checkpoints/best.pt'}")


if __name__ == "__main__":
    main()
