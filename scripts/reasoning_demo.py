#!/usr/bin/env python
"""Prototype: dynamic activation memory + fast attention + interruptible workspace.

This demo uses a trained H-JEPA model as the world model and a cache of goal
latents.  Instructions are small "what/where" signals (here: target coordinate
features).  The workspace selectively reads the cache, queries JEPA to verify
candidate goal latents, and can be interrupted, checkpointed and resumed.

It is an interface prototype, not a full reasoning benchmark: the point is to
put the activation/attention/event/interrupt control path under test.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from hjepa_lab.config import parse_args, resolve_config, pick_device
from hjepa_lab.data.collect import TrajectoryDataset
from hjepa_lab.models.factory import build_hierarchy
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
    out_dir = Path(cfg.get("run_dir", "artifacts/runs/reach")) / "reasoning_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    world_path = Path(cfg.get("policy", {}).get("world_model", "artifacts/runs/reach/hjepa/checkpoints/best.pt"))
    world = build_hierarchy(cfg, action_dim=2, image_size=48)
    ck = torch.load(world_path, map_location="cpu", weights_only=False)
    world.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=False)
    world.to(device).eval()
    query = JEPAQuery(world, device)

    train_ds = TrajectoryDataset(cfg.data.train_path, max_episodes=cfg.data.get("max_train_episodes"), success_only=True)
    val_ds = TrajectoryDataset(cfg.data.val_path, max_episodes=cfg.data.get("max_val_episodes"), success_only=True)
    dc = cfg.get("reasoning", {})
    n_memory = int(dc.get("num_memory", min(128, len(train_ds))))
    n_queries = int(dc.get("num_queries", 100))
    noise = float(dc.get("query_noise", 0.01))
    memory = ActivationMemory(key_dim=32, decay_rate=float(dc.get("decay_rate", 0.1)))
    attn = AttentionController()
    attn_path = out_dir / "attention.pt"
    if bool(dc.get("load_trained_attention", False)) and attn_path.exists():
        state = torch.load(attn_path, map_location="cpu", weights_only=False)
        attn.load_state_dict(state["model"] if "model" in state else state)
    ws = ReasoningWorkspace(
        memory=memory,
        attention=attn,
        verifier=query.verify_goal,
        top_k=int(dc.get("top_k", 4)),
        threshold=float(dc.get("threshold", 0.9)),
        max_steps=int(dc.get("max_steps", 4)),
        min_steps=int(dc.get("min_steps", 2)),
        verifier_weight=float(dc.get("verifier_weight", 0.6)),
        temperature=float(dc.get("attention_temperature", 0.08)),
    )

    # Build the goal cache: key = target-position features; value = JEPA goal latent.
    for e in range(n_memory):
        ep = train_ds.get_episode(e)
        if not ep["success"]:
            continue
        goal_state = ep["states"][ep["length"] - 1]
        target = torch.tensor(goal_state[4:6], dtype=torch.float32)
        _, z2 = query.encode_goal(ep["goal"])
        memory.add(
            fourier_features(target),
            value=z2[0].cpu(),
            payload={"target": target, "episode": e, "goal": ep["goal"]},
            source="goal",
            priority=0.2,
            confidence=1.0,
            timestamp=0.0,
        )

    def instruction_event(target: torch.Tensor, noisy: bool, timestamp: float) -> Event:
        t = target + (torch.randn(2) * noise if noisy else torch.zeros(2))
        return Event(
            type="instruction",
            key=fourier_features(t),
            payload={"target": target},
            priority=1.0,
            urgency=0.5,
            timestamp=timestamp,
            confidence=1.0,
        )

    goal_slots = len(memory)

    # 1) retrieval accuracy with a noisy instruction signal
    correct = 0
    steps = []
    confidences = []
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 11)
    goal_indices = memory.indices_by_source("goal")
    for qi in range(n_queries):
        mi = int(goal_indices[rng.integers(0, len(goal_indices))])
        target = memory.payloads[mi]["target"]
        ev = instruction_event(target, noisy=True, timestamp=float(qi) * 2.0)
        ws.handle_event(ev, now=float(qi) * 2.0)
        commit = None
        for s in range(max(0, ws.max_steps)):
            commit = ws.step(now=float(qi) * 2.0 + 0.1 * (s + 1))
            if commit is not None:
                break
        if commit is None:
            continue
        got = memory.payloads[commit["index"]]["target"]
        err = float(torch.linalg.norm(got - target))
        correct += int(err < 0.08)
        steps.append(commit["steps"])
        confidences.append(commit["confidence"])

    # 2) interruption / checkpoint / resume
    interrupt_ok = 0
    resume_ok = 0
    interrupt_trials = 0
    n_interrupt = min(20, len(memory) // 2)
    for k in range(n_interrupt):
        a = int(goal_indices[rng.integers(0, len(goal_indices))])
        b = int(goal_indices[rng.integers(0, len(goal_indices))])
        if torch.linalg.norm(memory.payloads[a]["target"] - memory.payloads[b]["target"]) < 0.2:
            continue
        interrupt_trials += 1
        ta, tb = memory.payloads[a]["target"], memory.payloads[b]["target"]
        ws.handle_event(instruction_event(ta, noisy=False, timestamp=100.0 + k * 3), now=100.0 + k * 3)
        ws.step(now=100.0 + k * 3 + 0.1)  # not enough steps to commit
        ws.handle_event(instruction_event(tb, noisy=False, timestamp=100.0 + k * 3 + 0.2), now=100.0 + k * 3 + 0.2)
        commit_b = None
        for s in range(ws.max_steps):
            commit_b = ws.step(now=100.0 + k * 3 + 0.3 + 0.1 * s)
            if commit_b is not None:
                break
        if commit_b is not None:
            got_b = memory.payloads[commit_b["index"]]["target"]
            interrupt_ok += int(float(torch.linalg.norm(got_b - tb)) < 0.08)
        if ws.resume(now=100.0 + k * 3 + 1.0):
            commit_a = None
            for s in range(ws.max_steps):
                commit_a = ws.step(now=100.0 + k * 3 + 1.1 + 0.1 * s)
                if commit_a is not None:
                    break
            if commit_a is not None:
                got_a = memory.payloads[commit_a["index"]]["target"]
                resume_ok += int(float(torch.linalg.norm(got_a - ta)) < 0.08)

    metrics = {
        "device": str(device),
        "goal_slots": goal_slots,
        "total_memory_slots": len(memory),
        "queries": n_queries,
        "top1_accuracy": float(correct / max(1, n_queries)),
        "mean_steps": float(np.mean(steps)) if steps else None,
        "mean_confidence": float(np.mean(confidences)) if confidences else None,
        "interrupt_switches": interrupt_trials,
        "interrupt_success_rate": float(interrupt_ok / max(1, interrupt_trials)),
        "resume_success_rate": float(resume_ok / max(1, interrupt_trials)),
        "query_noise": noise,
        "world_model": str(world_path),
    }
    save_json(out_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))
    print(f"done: {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
