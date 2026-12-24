#!/usr/bin/env python
"""Closed-loop instruction following with the activation/workspace layer.

Flow:
  instruction A -> workspace retrieval/verification -> commits A
  instruction B arrives mid-thinking -> interrupt/checkpoint
  workspace commits B -> fast policy moves to B
  workspace resumes A -> fast policy moves to A

The fast policy is the existing reach policy; this script tests the handoff
"reasoning layer selects/commits a goal -> fast system executes" rather than
replacing the policy with the still-weak planner.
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
from hjepa_lab.reasoning import (
    ActivationMemory,
    AttentionController,
    Event,
    JEPAQuery,
    ReasoningWorkspace,
)
from hjepa_lab.reasoning.activation import fourier_features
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

    run_dir = Path(cfg.get("run_dir", "artifacts/runs/reach")).resolve()
    world_path = Path(cfg.policy.world_model if hasattr(cfg, "policy") else "")
    if not world_path.exists():
        world_path = run_dir / "hjepa/checkpoints/best.pt"
    policy_path = Path(getattr(cfg.gate, "policy", "")) if hasattr(cfg, "gate") else Path("")
    if not policy_path or not policy_path.exists():
        policy_path = run_dir / "policy/checkpoints/best.pt"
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

    train_ds = TrajectoryDataset(cfg.data.train_path, max_episodes=cfg.data.get("max_train_episodes"), success_only=True)
    val_ds = TrajectoryDataset(cfg.data.val_path, max_episodes=cfg.data.get("max_val_episodes"), success_only=True)
    query = JEPAQuery(world, device)
    dc = cfg.get("reasoning", {})
    n_memory = int(dc.get("num_memory", min(128, len(train_ds))))
    memory = ActivationMemory(key_dim=32, decay_rate=0.1)
    for e in range(n_memory):
        ep = train_ds.get_episode(e)
        if not ep["success"]:
            continue
        target = torch.tensor(ep["states"][ep["length"] - 1][4:6], dtype=torch.float32)
        _, z2 = query.encode_goal(ep["goal"])
        memory.add(
            fourier_features(target),
            value=z2[0].cpu(),
            payload={"target": target, "goal": ep["goal"], "episode": e},
            source="goal",
            priority=0.2,
            timestamp=0.0,
        )
    attn = AttentionController()
    attn_path = run_dir / "reasoning_demo/attention.pt"
    if bool(dc.get("load_trained_attention", False)) and attn_path.exists():
        state = torch.load(attn_path, map_location="cpu", weights_only=False)
        attn.load_state_dict(state["model"] if "model" in state else state)
    ws = ReasoningWorkspace(
        memory=memory,
        attention=attn,
        verifier=query.verify_goal,
        threshold=float(dc.get("threshold", 0.9)),
        max_steps=int(dc.get("max_steps", 4)),
        min_steps=int(dc.get("min_steps", 2)),
        verifier_weight=float(dc.get("verifier_weight", 0.6)),
        temperature=float(dc.get("attention_temperature", 0.08)),
    )
    env = PushWorld(PushWorldConfig(image_size=train_ds.image_size, max_steps=train_ds.max_steps, task="reach"), seed=7)

    @torch.no_grad()
    def run_to_goal(goal_image: np.ndarray, max_steps: int = 80):
        steps = 0
        while steps < max_steps:
            obs = env.render()
            proprio = torch.from_numpy(np.concatenate([env.agent_vel, env.block_vel]).astype(np.float32)).unsqueeze(0).to(device)
            z1_cur, z2_cur = encode_current(world, obs, device, proprio)
            _, z2_goal = encode_goal(world, goal_image, device)
            mean, _ = policy(z1_cur, z2_goal)
            action = mean[0, 0].detach().cpu().numpy()
            _, _, terminated, truncated, _ = env.step(np.clip(action, -1.0, 1.0))
            steps += 1
            if terminated or truncated:
                break
        return bool(env.success), steps

    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 21)
    goal_indices = memory.indices_by_source("goal")
    trials = int(dc.get("closed_loop_trials", 8))
    switch_success = policy_b_success = resume_success = policy_a_success = 0
    records = []
    for t in range(trials):
        a = int(goal_indices[rng.integers(0, len(goal_indices))])
        b = int(goal_indices[rng.integers(0, len(goal_indices))])
        ta = memory.payloads[a]["target"]
        tb = memory.payloads[b]["target"]
        if float(torch.linalg.norm(ta - tb)) < 0.25:
            continue
        # Start from the episode that produced goal A, so A is in-distribution
        # for the learned fast policy; B is an out-of-goal switch test.
        start_ep = train_ds.get_episode(int(memory.payloads[a]["episode"]))
        env.set_state(start_ep["states"][0])
        env.set_target(ta)
        now = 200.0 + t * 5.0
        ws.handle_event(Event(type="instruction", key=fourier_features(ta), payload={"target": ta}, priority=1.0, timestamp=now), now=now)
        ws.step(now=now + 0.1)  # still thinking (min_steps=2)
        # interrupt with B
        ws.handle_event(Event(type="instruction", key=fourier_features(tb), payload={"target": tb}, priority=1.2, timestamp=now + 0.2), now=now + 0.2)
        commit_b = None
        for s in range(ws.max_steps):
            commit_b = ws.step(now=now + 0.3 + 0.1 * s)
            if commit_b is not None:
                break
        b_ok = commit_b is not None and float(torch.linalg.norm(memory.payloads[commit_b["index"]]["target"] - tb)) < 0.08
        switch_success += int(b_ok)
        b_policy_ok = False
        if commit_b is not None:
            env.set_target(memory.payloads[commit_b["index"]]["target"])
            b_policy_ok, b_steps = run_to_goal(memory.payloads[commit_b["index"]]["goal"])
            policy_b_success += int(b_policy_ok)
        # resume A
        a_ok = a_policy_ok = False
        if b_ok and ws.resume(now=now + 1.0):
            commit_a = None
            for s in range(ws.max_steps):
                commit_a = ws.step(now=now + 1.1 + 0.1 * s)
                if commit_a is not None:
                    break
            if commit_a is not None:
                a_ok = float(torch.linalg.norm(memory.payloads[commit_a["index"]]["target"] - ta)) < 0.08
                resume_success += int(a_ok)
                if a_ok:
                    env.set_target(memory.payloads[commit_a["index"]]["target"])
                    a_policy_ok, a_steps = run_to_goal(memory.payloads[commit_a["index"]]["goal"])
                    policy_a_success += int(a_policy_ok)
        records.append({"trial": t, "b_goal_ok": b_ok, "b_policy_ok": b_policy_ok, "a_goal_ok": a_ok, "a_policy_ok": a_policy_ok})
    n = len(records)
    metrics = {
        "trials": n,
        "switch_goal_accuracy": switch_success / max(1, n),
        "policy_success_after_switch": policy_b_success / max(1, n),
        "resume_goal_accuracy": resume_success / max(1, n),
        "policy_success_after_resume": policy_a_success / max(1, n),
        "records": records,
        "world_model": str(world_path),
        "policy": str(policy_path),
    }
    out_dir = run_dir / "reasoning_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "closed_loop_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))
    print(f"done: {out_dir / 'closed_loop_metrics.json'}")


if __name__ == "__main__":
    main()
