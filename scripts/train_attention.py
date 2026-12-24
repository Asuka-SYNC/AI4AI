#!/usr/bin/env python
"""Train the fast attention controller on noisy goal-retrieval queries.

This is the first learning signal for the activation layer: the workspace's
attention weights are optimized so that a noisy instruction reads the correct
pre-cached JEPA goal latent.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hjepa_lab.config import parse_args, resolve_config, pick_device
from hjepa_lab.data.collect import TrajectoryDataset
from hjepa_lab.models.factory import build_hierarchy
from hjepa_lab.reasoning import ActivationMemory, AttentionController, JEPAQuery
from hjepa_lab.reasoning.activation import fourier_features
from hjepa_lab.utils.logging import save_json
from hjepa_lab.utils.seed import set_seed


def eval_retrieval(attn, memory, queries, labels, now=0.0):
    goal_idx = memory.indices_by_source("goal")
    correct = 0
    for q, label in zip(queries, labels):
        sc = attn.scores(memory, q, now)[goal_idx]
        pred = goal_idx[int(sc.argmax().item())]
        correct += int(pred == label)
    return correct / max(1, len(queries))


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    device = pick_device(cfg)
    set_seed(int(cfg.get("seed", 0)))
    out_dir = Path(cfg.get("run_dir", "artifacts/runs/reach")) / "reasoning_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    world_path = Path(cfg.get("policy", {}).get("world_model", "artifacts/runs/reach/hjepa/checkpoints/best.pt"))
    world = build_hierarchy(cfg, action_dim=2, image_size=48)
    ck = torch.load(world_path, map_location="cpu", weights_only=False)
    world.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=False)
    world.to(device).eval()
    query = JEPAQuery(world, device)
    train_ds = TrajectoryDataset(cfg.data.train_path, max_episodes=cfg.data.get("max_train_episodes"), success_only=True)
    dc = cfg.get("reasoning", {})
    n_memory = int(dc.get("num_memory", min(128, len(train_ds))))
    memory = ActivationMemory(key_dim=32)
    for e in range(n_memory):
        ep = train_ds.get_episode(e)
        if not ep["success"]:
            continue
        target = torch.tensor(ep["states"][ep["length"] - 1][4:6], dtype=torch.float32)
        _, z2 = query.encode_goal(ep["goal"])
        memory.add(
            fourier_features(target),
            value=z2[0].cpu(),
            payload={"target": target, "episode": e},
            source="goal",
            priority=0.2,
            timestamp=0.0,
        )
    goal_idx = memory.indices_by_source("goal")
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 7)
    n_train = int(dc.get("attention_train_samples", 4000))
    n_val = int(dc.get("attention_val_queries", 300))
    noise_train = float(dc.get("attention_train_noise", 0.02))
    noises_eval = [0.01, 0.03, 0.05]

    def sample(n, noise):
        qs, labels = [], []
        for _ in range(n):
            i = int(rng.integers(0, len(goal_idx)))
            idx = goal_idx[i]
            target = memory.payloads[idx]["target"]
            noisy = target + torch.randn(2) * noise
            qs.append(fourier_features(noisy))
            labels.append(idx)
        return torch.stack(qs), torch.tensor(labels, dtype=torch.long)

    train_q, train_y = sample(n_train, noise_train)
    val_sets = {noise: sample(n_val, noise) for noise in noises_eval}
    attn = AttentionController()
    before = {noise: eval_retrieval(attn, memory, q, y) for noise, (q, y) in val_sets.items()}
    opt = torch.optim.Adam(attn.parameters(), lr=float(dc.get("attention_lr", 0.02)))
    steps = int(dc.get("attention_steps", 400))
    batch = int(dc.get("attention_batch", 64))
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(train_q), (batch,))
        q = train_q[idx]
        y = train_y[idx]
        # scores for each query over all goal slots
        logits = []
        for row in q:
            sc = attn.scores(memory, row, now=0.0)[goal_idx]
            logits.append(sc)
        logits = torch.stack(logits, dim=0) / max(attn.temperature, 1e-4)
        losses = []
        for k in range(len(y)):
            pos = (goal_idx.index(int(y[k].item())))
            losses.append(F.cross_entropy(logits[k : k + 1], torch.tensor([pos])))
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 1:
            print(f"[attention] step {step}/{steps} loss={float(loss.detach().cpu()):.4f}")
    after = {noise: eval_retrieval(attn, memory, q, y) for noise, (q, y) in val_sets.items()}
    torch.save({"model": attn.state_dict(), "step": steps}, out_dir / "attention.pt")
    metrics = {
        "goal_slots": len(goal_idx),
        "train_samples": n_train,
        "train_noise": noise_train,
        "before": {str(k): v for k, v in before.items()},
        "after": {str(k): v for k, v in after.items()},
        "steps": steps,
    }
    save_json(out_dir / "attention_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))
    print(f"done: {out_dir / 'attention.pt'}")


if __name__ == "__main__":
    main()
