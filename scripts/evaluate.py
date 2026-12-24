#!/usr/bin/env python
"""Evaluate fast policy, hierarchical planner, gate, and token controller."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from hjepa_lab.config import parse_args, resolve_config, pick_device, to_plain
from hjepa_lab.data.collect import TrajectoryDataset
from hjepa_lab.envs.push_world import PushWorld, PushWorldConfig
from hjepa_lab.eval.planning import run_planner_episode
from hjepa_lab.eval.rollout import GATE_FEATURE_NAMES, compute_gate_features, run_policy_episode
from hjepa_lab.models.factory import build_gate, build_hierarchy, build_policy, build_token_controller
from hjepa_lab.models.policy import PolicyEnsemble
from hjepa_lab.models.token_controller import LatentVQ, actions_to_macro_classes
from hjepa_lab.utils.logging import save_json
from hjepa_lab.utils.seed import set_seed
from hjepa_lab.utils.tensor import image_batch_to_nchw, pixels_to_tensor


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
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/smoke"))
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    with (eval_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(to_plain(cfg), f, sort_keys=False)
    ec = cfg.get("eval", {})
    num_tasks = int(ec.get("num_tasks", 6))
    threshold = float(ec.get("gate_threshold", cfg.get("gate", {}).get("threshold", 0.5)))
    ds_cfg = cfg.data
    ds = TrajectoryDataset(ds_cfg.val_path, max_episodes=ds_cfg.get("max_val_episodes"), success_only=True)
    indices = list(range(min(num_tasks, len(ds))))
    print(f"[evaluate] device={device}, tasks={len(indices)}, dataset={ds_cfg.val_path}")

    world_path = Path(cfg.get("gate", {}).get("world_model", run_dir / "hjepa/checkpoints/best.pt"))
    world = build_hierarchy(cfg, action_dim=ds.action_dim, image_size=ds.image_size)
    wckpt = torch.load(world_path, map_location="cpu", weights_only=False)
    world.load_state_dict(wckpt["model"] if isinstance(wckpt, dict) and "model" in wckpt else wckpt, strict=False)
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
    policy_path = Path(cfg.get("gate", {}).get("policy", run_dir / "policy/checkpoints/best.pt"))
    policies = nn.ModuleList(
        [build_policy(cfg, current_dim=current_dim, goal_dim=goal_dim, action_dim=ds.action_dim, horizon=horizon) for _ in range(n_members)]
    )
    policy = PolicyEnsemble(list(policies))
    pckpt = torch.load(policy_path, map_location="cpu", weights_only=False)
    policy.load_state_dict(pckpt["model"] if isinstance(pckpt, dict) and "model" in pckpt else pckpt, strict=True)
    policy.to(device).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    print(f"[evaluate] loaded world={world_path}, policy={policy_path}")

    gate = None
    gate_mean = gate_std = None
    gate_path = run_dir / "gate/checkpoints/best.pt"
    if gate_path.exists():
        gckpt = torch.load(gate_path, map_location="cpu", weights_only=False)
        gate = build_gate(cfg, feature_dim=len(GATE_FEATURE_NAMES)).to(device)
        gate.load_state_dict(gckpt["model"])
        gate.eval()
        gate_mean = np.asarray(gckpt["feature_mean"], dtype=np.float32)
        gate_std = np.asarray(gckpt["feature_std"], dtype=np.float32)
        print(f"[evaluate] loaded gate={gate_path} (val_auc={gckpt.get('val_auc')})")
    else:
        print(f"[evaluate] gate checkpoint not found: {gate_path}")

    token_acc = float("nan")
    token_path = run_dir / "tokens/checkpoints/token_controller_best.pt"
    if token_path.exists():
        tckpt = torch.load(token_path, map_location="cpu", weights_only=False)
        tc = cfg.get("token_controller", {})
        n_tokens = int(tc.get("n_tokens", 4))
        codebook_size = int(tc.get("codebook_size", 64))
        plan_len = int(tc.get("plan_len", 4))
        vq = LatentVQ(latent_dim=embed_dim, n_tokens=n_tokens, num_codes=codebook_size).to(device)
        vq.load_state_dict(tckpt["vq"])
        vq.eval()
        controller = build_token_controller(cfg, codebook_size=codebook_size, n_tokens=n_tokens).to(device)
        controller.load_state_dict(tckpt["model"])
        controller.eval()
        stride = int(cfg.get("hierarchy", {}).get("stride", 4))
        frames = plan_len * stride + 1
        b = ds.sample_clip(min(32, len(ds)), frames, np.random.default_rng(31415), success_only=True)
        actions = torch.from_numpy(b["actions"]).float().to(device)
        chunks = actions.reshape(actions.shape[0], plan_len, stride, actions.shape[-1])
        macro = actions_to_macro_classes(chunks)
        with torch.no_grad():
            proprio_state = torch.from_numpy(np.asarray(b["states"])[:, 0, 6:10]).float().to(device).unsqueeze(1)
            proprio_goal = torch.zeros_like(proprio_state)
            z1_state = world.level1.encode(pixels_to_tensor(b["pixels"][:, :1]).to(device), proprio_state)[:, 0]
            z1_goal = world.level1.encode(image_batch_to_nchw(b["goals"], device=device).unsqueeze(1), proprio_goal)[:, 0]
            prompt = controller.make_prompt(vq.tokenize(z1_state), vq.tokenize(z1_goal))
            logits = controller(prompt, macro)
        token_acc = float((logits.argmax(dim=-1) == macro).float().mean().cpu())
        print(f"[evaluate] token controller macro-action accuracy={token_acc:.3f}")
    else:
        print(f"[evaluate] token controller checkpoint not found: {token_path}")

    env = PushWorld(PushWorldConfig(image_size=ds.image_size, max_steps=ds.max_steps, task=str(ds_cfg.get("task", "push"))), seed=123)
    results = []
    fast_success, slow_success, gate_success, triggers = [], [], [], []
    gate_probs, labels = [], []
    for k, e in enumerate(indices):
        ep = ds.get_episode(e)
        state0 = ep["states"][0]
        goal = ep["goal"]
        obs, _ = env.set_state(state0)
        fast = run_policy_episode(
            env, state0, goal, world, policy, device, current_level=current_level, goal_level=goal_level, replan_every=int(ec.get("policy_replan_every", 1))
        )
        slow = run_planner_episode(
            env,
            state0,
            goal,
            world,
            device,
            top_horizon=int(ec.get("planner_horizon", 1)),
            low_horizon=int(ec.get("planner_level1_horizon", 4)),
            samples=int(ec.get("planner_samples", 24)),
            iters=int(ec.get("planner_iters", 1)),
            topk=int(ec.get("planner_topk", 6)),
            seed=int(ec.get("planner_seed", 0)) + k,
        )
        f = compute_gate_features(world, policy, obs, goal, state0, device, current_level=current_level, goal_level=goal_level)
        prob = 0.0
        if gate is not None:
            with torch.no_grad():
                x = torch.from_numpy((f - gate_mean) / gate_std).float().unsqueeze(0).to(device)
                prob = float(torch.sigmoid(gate(x)).item())
        trigger = gate is not None and prob > threshold
        selected = slow if trigger else fast
        fast_success.append(fast["success"])
        slow_success.append(slow["success"])
        gate_success.append(selected["success"])
        triggers.append(int(trigger))
        gate_probs.append(prob)
        labels.append(0 if fast["success"] else 1)
        rec = {
            "episode": int(e),
            "fast": fast,
            "slow": slow,
            "gate_prob": prob,
            "gate_trigger": bool(trigger),
            "selected": "slow" if trigger else "fast",
            "selected_success": int(selected["success"]),
        }
        results.append(rec)
        print(
            f"[evaluate] task {k+1}/{len(indices)} ep={e}: fast={fast['success']} slow={slow['success']} "
            f"gate_p={prob:.3f} selected={rec['selected']}"
        )

    metrics: Dict[str, Any] = {
        "num_tasks": len(indices),
        "fast_success_rate": float(np.mean(fast_success)),
        "slow_success_rate": float(np.mean(slow_success)),
        "gate_selected_success_rate": float(np.mean(gate_success)),
        "gate_trigger_rate": float(np.mean(triggers)),
        "fast_avg_steps": float(np.mean([r["fast"]["steps"] for r in results])),
        "slow_avg_steps": float(np.mean([r["slow"]["steps"] for r in results])),
        "slow_avg_plans": float(np.mean([r["slow"]["plans"] for r in results])),
        "token_macro_accuracy": token_acc,
        "gate_auc_fast_failure": roc_auc(np.asarray(labels), np.asarray(gate_probs)) if gate is not None else float("nan"),
        "tasks": results,
    }
    save_json(eval_dir / "metrics.json", metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "tasks"}, indent=2, default=str))
    print(f"done: {eval_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
