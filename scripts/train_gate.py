#!/usr/bin/env python
"""Collect fast-policy rollouts and train a metacognitive gate.

The gate predicts whether the fast policy is likely to fail from a small set
of latent/uncertainty features.  Label 1 = fast policy failed (slow help may be
useful), label 0 = fast policy succeeded.  This is a first-pass risk monitor;
the full counterfactual question ("would slow planning have helped?") is
evaluated separately in ``evaluate.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from hjepa_lab.config import parse_args, resolve_config, pick_device, to_plain
from hjepa_lab.data.collect import TrajectoryDataset
from hjepa_lab.envs.push_world import PushWorld, PushWorldConfig
from hjepa_lab.eval.rollout import (
    GATE_FEATURE_NAMES,
    compute_gate_features,
    run_policy_episode,
)
from hjepa_lab.models.factory import build_gate, build_hierarchy, build_policy
from hjepa_lab.models.policy import PolicyEnsemble
from hjepa_lab.utils.logging import MetricLogger, count_parameters
from hjepa_lab.utils.seed import set_seed


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    n_pos = (y_true == 1).sum()
    n_neg = (y_true == 0).sum()
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    device = pick_device(cfg)
    set_seed(int(cfg.get("seed", 0)))
    threads = int(cfg.get("num_threads", 0) or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/smoke")) / "gate"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(to_plain(cfg), f, sort_keys=False)
    logger = MetricLogger(run_dir / "logs", use_tensorboard=bool(cfg.get("tensorboard", False)))
    print(f"[train_gate] device={device}")

    ds_cfg = cfg.data
    train_ds = TrajectoryDataset(ds_cfg.train_path, max_episodes=ds_cfg.get("max_train_episodes"), success_only=True)
    val_ds = TrajectoryDataset(ds_cfg.val_path, max_episodes=ds_cfg.get("max_val_episodes"), success_only=True)
    world_path = Path(cfg.get("gate", {}).get("world_model", Path(cfg.get("run_dir", "artifacts/runs/smoke")) / "hjepa/checkpoints/best.pt"))
    policy_path = Path(cfg.get("gate", {}).get("policy", Path(cfg.get("run_dir", "artifacts/runs/smoke")) / "policy/checkpoints/best.pt"))
    if not world_path.exists():
        raise FileNotFoundError(f"world model not found: {world_path}")
    if not policy_path.exists():
        raise FileNotFoundError(f"policy not found: {policy_path}")
    world = build_hierarchy(cfg, action_dim=train_ds.action_dim, image_size=train_ds.image_size)
    ckpt = torch.load(world_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    world.load_state_dict(state, strict=False)
    world.to(device).eval()
    for p in world.parameters():
        p.requires_grad_(False)

    pc = cfg.get("policy", {})
    horizon = int(pc.get("horizon", 4))
    current_level = int(pc.get("current_level", 1))
    goal_level = int(pc.get("goal_level", 2))
    n_members = int(pc.get("n_members", 3))
    embed_dim = int(cfg.get("model", {}).get("embed_dim", 128))
    level2_dim = int(cfg.get("hierarchy", {}).get("level2_embed_dim", embed_dim))
    current_dim = embed_dim if current_level == 1 else level2_dim
    goal_dim = embed_dim if goal_level == 1 else level2_dim
    policies = nn.ModuleList(
        [build_policy(cfg, current_dim=current_dim, goal_dim=goal_dim, action_dim=train_ds.action_dim, horizon=horizon) for _ in range(n_members)]
    )
    policy = PolicyEnsemble(list(policies))
    pol_ckpt = torch.load(policy_path, map_location="cpu", weights_only=False)
    pol_state = pol_ckpt["model"] if isinstance(pol_ckpt, dict) and "model" in pol_ckpt else pol_ckpt
    policy.load_state_dict(pol_state, strict=True)
    policy.to(device).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    print(f"[train_gate] loaded world={world_path}, policy={policy_path}")

    env_cfg = PushWorldConfig(image_size=train_ds.image_size, max_steps=train_ds.max_steps, task=str(cfg.data.get("task", "push")))
    env = PushWorld(env_cfg, seed=999)
    tt = cfg.get("gate_train", {})
    num_episodes = int(tt.get("num_collect_episodes", 80))
    gcfg = cfg.get("gate", {})
    threshold = float(gcfg.get("threshold", 0.5))

    def collect(ds: TrajectoryDataset, n: int, seed: int):
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(ds))[: min(n, len(ds))]
        feats, labels, successes, steps_list = [], [], [], []
        for k, e in enumerate(idx):
            ep = ds.get_episode(int(e))
            if not ep["success"]:
                continue
            state0 = ep["states"][0]
            goal = ep["goal"]
            obs, _ = env.set_state(state0)
            f = compute_gate_features(world, policy, obs, goal, state0, device, current_level=current_level, goal_level=goal_level)
            r = run_policy_episode(env, state0, goal, world, policy, device, current_level=current_level, goal_level=goal_level, replan_every=1)
            feats.append(f)
            labels.append(0 if r["success"] else 1)
            successes.append(r["success"])
            steps_list.append(r["steps"])
            if (k + 1) % 20 == 0:
                print(f"[train_gate] {k+1}/{len(idx)} episodes: fast success={np.mean(successes):.2f}")
        return np.stack(feats).astype(np.float32), np.asarray(labels, dtype=np.float32), np.asarray(successes), idx

    train_x, train_y, train_succ, _ = collect(train_ds, num_episodes, 2024)
    val_x, val_y, val_succ, _ = collect(val_ds, max(8, num_episodes // 2), 2025)
    print(f"[train_gate] train episodes={len(train_y)} fast_success={train_succ.mean():.3f} positives={int(train_y.sum())}")
    print(f"[train_gate] val episodes={len(val_y)} fast_success={val_succ.mean():.3f} positives={int(val_y.sum())}")
    if train_y.sum() == 0:
        print("[warn] no fast-policy failures in the training rollouts; gate will learn a constant. "
              "Use more/harder episodes or a weaker fast policy.")

    feature_mean = train_x.mean(axis=0)
    feature_std = train_x.std(axis=0) + 1e-6
    def scale(x):
        return torch.from_numpy((x - feature_mean) / feature_std).float().to(device)

    gate = build_gate(cfg, feature_dim=train_x.shape[1]).to(device)
    print(f"[train_gate] gate parameters={count_parameters(gate):,}, feature_dim={train_x.shape[1]}")
    opt = torch.optim.AdamW(gate.parameters(), lr=float(tt.get("lr", 1e-3)), weight_decay=float(tt.get("weight_decay", 0.01)))
    steps = int(tt.get("max_steps", 150))
    batch_size = int(tt.get("batch_size", 64))
    pos_weight = None
    if train_y.sum() > 0 and train_y.sum() < len(train_y):
        pos_weight = torch.tensor([(len(train_y) - train_y.sum()) / max(1.0, train_y.sum())], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_auc = -1.0
    rng = np.random.default_rng(77)
    for step in range(1, steps + 1):
        gate.train()
        idx = rng.integers(0, len(train_y), size=min(batch_size, len(train_y)))
        xb = scale(train_x[idx])
        yb = torch.from_numpy(train_y[idx]).float().to(device)
        logits = gate(xb)
        loss = criterion(logits, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        opt.step()
        if step % 20 == 0 or step == 1:
            logger.log({"gate/loss": float(loss.detach().cpu())}, step)
            print(f"[gate] step {step}/{steps} loss={float(loss.detach().cpu()):.4f}")
        if step % 50 == 0 or step == steps:
            gate.eval()
            with torch.no_grad():
                train_prob = torch.sigmoid(gate(scale(train_x))).cpu().numpy()
                val_prob = torch.sigmoid(gate(scale(val_x))).cpu().numpy()
            train_acc = float(((train_prob > threshold) == (train_y > 0.5)).mean())
            val_acc = float(((val_prob > threshold) == (val_y > 0.5)).mean())
            train_auc = roc_auc(train_y, train_prob)
            val_auc = roc_auc(val_y, val_prob)
            logger.log({"gate/train_acc": train_acc, "gate/val_acc": val_acc, "gate/train_auc": train_auc, "gate/val_auc": val_auc}, step)
            print(f"[gate] step {step}: train_acc={train_acc:.3f} val_acc={val_acc:.3f} train_auc={train_auc:.3f} val_auc={val_auc:.3f}")
            if not np.isnan(val_auc) and val_auc > best_auc:
                best_auc = val_auc
                torch.save(
                    {
                        "model": gate.state_dict(),
                        "feature_mean": feature_mean.tolist(),
                        "feature_std": feature_std.tolist(),
                        "feature_names": GATE_FEATURE_NAMES,
                        "threshold": threshold,
                        "val_auc": float(val_auc),
                        "step": step,
                        "config": to_plain(cfg),
                    },
                    run_dir / "checkpoints" / "best.pt",
                )
    # Save final regardless.
    torch.save(
        {
            "model": gate.state_dict(),
            "feature_mean": feature_mean.tolist(),
            "feature_std": feature_std.tolist(),
            "feature_names": GATE_FEATURE_NAMES,
            "threshold": threshold,
            "val_auc": float(best_auc),
            "step": steps,
            "config": to_plain(cfg),
        },
        run_dir / "checkpoints" / "last.pt",
    )
    logger.log({"event": "done", "best_val_auc": best_auc, "steps": steps}, step=steps)
    logger.close()
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
