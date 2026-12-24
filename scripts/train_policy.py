#!/usr/bin/env python
"""Train a goal-conditioned fast policy on frozen hierarchical JEPA latents.

The policy is an ensemble of MLPs; it maps (current latent, goal latent) to an
action chunk.  In the full architecture this is the amortized "fast mapping"
that lets high-level goals become actions without a slow token-level or CEM
loop.  The default target is the level-2 abstract goal, so the policy learns to
translate an abstract goal latent into level-1 actions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from hjepa_lab.config import parse_args, resolve_config, pick_device, to_plain
from hjepa_lab.data.collect import TrajectoryDataset
from hjepa_lab.models.factory import build_hierarchy, build_policy
from hjepa_lab.models.policy import PolicyEnsemble
from hjepa_lab.training.common import make_scheduler
from hjepa_lab.utils.logging import MetricLogger, count_parameters
from hjepa_lab.utils.seed import set_seed


def pixels_to_tensor(p: np.ndarray) -> torch.Tensor:
    # [B, H, W, 3] -> [B, 3, H, W]
    return torch.from_numpy(p).float().div_(255.0).permute(0, 3, 1, 2).contiguous()


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    device = pick_device(cfg)
    set_seed(int(cfg.get("seed", 0)))
    threads = int(cfg.get("num_threads", 0) or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/smoke")) / "policy"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(to_plain(cfg), f, sort_keys=False)
    logger = MetricLogger(run_dir / "logs", use_tensorboard=bool(cfg.get("tensorboard", False)))
    print(f"[train_policy] device={device}")

    ds_cfg = cfg.data
    train_ds = TrajectoryDataset(ds_cfg.train_path, max_episodes=ds_cfg.get("max_train_episodes"), success_only=True)
    val_ds = TrajectoryDataset(ds_cfg.val_path, max_episodes=ds_cfg.get("max_val_episodes"), success_only=True)
    pc = cfg.get("policy", {})
    horizon = int(pc.get("horizon", 4))
    current_level = int(pc.get("current_level", 1))
    goal_level = int(pc.get("goal_level", 2))
    n_members = int(pc.get("n_members", 3))
    tc = cfg.get("policy_train", {})
    batch_size = int(tc.get("batch_size", 32))
    max_steps = int(tc.get("max_steps", 300))
    log_every = int(tc.get("log_every", 20))
    eval_every = int(tc.get("eval_every", 100))
    save_every = int(tc.get("save_every", 100))
    lr = float(tc.get("lr", 1e-3))
    wd = float(tc.get("weight_decay", 0.01))
    grad_clip = float(tc.get("grad_clip", 1.0))
    warmup = int(tc.get("warmup_steps", 0))
    min_lr_ratio = float(tc.get("min_lr_ratio", 0.05))

    world_model_path = Path(pc.get("world_model", Path(cfg.get("run_dir", "artifacts/runs/smoke")) / "hjepa/checkpoints/best.pt"))
    if not world_model_path.exists():
        raise FileNotFoundError(f"world model checkpoint not found: {world_model_path}")
    world = build_hierarchy(cfg, action_dim=train_ds.action_dim, image_size=train_ds.image_size)
    ckpt = torch.load(world_model_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    res = world.load_state_dict(state, strict=False)
    print(f"[train_policy] loaded world model {world_model_path}: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
    world.to(device).eval()
    for p in world.parameters():
        p.requires_grad_(False)

    embed_dim = int(cfg.get("model", {}).get("embed_dim", 128))
    level2_dim = int(cfg.get("hierarchy", {}).get("level2_embed_dim", embed_dim))
    current_dim = embed_dim if current_level == 1 else level2_dim
    goal_dim = embed_dim if goal_level == 1 else level2_dim
    policies = nn.ModuleList(
        [
            build_policy(cfg, current_dim=current_dim, goal_dim=goal_dim, action_dim=train_ds.action_dim, horizon=horizon)
            for _ in range(n_members)
        ]
    )
    model = PolicyEnsemble(list(policies))
    model.to(device)
    print(f"[train_policy] policy parameters={count_parameters(model):,}, horizon={horizon}, current_level={current_level}, goal_level={goal_level}")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    scheduler = make_scheduler(optimizer, max_steps=max_steps, warmup_steps=warmup, min_lr_ratio=min_lr_ratio)
    rng = np.random.default_rng(int(cfg.get("seed", 0)))

    @torch.no_grad()
    def encode_batch(current_pixels, goal_pixels, current_states):
        cur = pixels_to_tensor(current_pixels).to(device)
        goal = pixels_to_tensor(goal_pixels).to(device)
        proprio_cur = torch.from_numpy(np.asarray(current_states)[:, 6:10]).float().to(device).unsqueeze(1)
        proprio_goal = torch.zeros_like(proprio_cur)
        z1_cur = world.level1.encode(cur.unsqueeze(1), proprio_cur)[:, 0]
        z1_goal = world.level1.encode(goal.unsqueeze(1), proprio_goal)[:, 0]
        z2_cur = world.level2.encode(z1_cur)
        z2_goal = world.level2.encode(z1_goal)
        z_cur = z1_cur if current_level == 1 else z2_cur
        z_goal = z1_goal if goal_level == 1 else z2_goal
        return z_cur, z_goal

    def forward_loss(batch):
        z_cur, z_goal = encode_batch(batch["current"], batch["goal"], batch["states"])
        actions = torch.from_numpy(batch["actions"]).float().to(device)
        losses = []
        for pol in model.policies:
            pred = pol(z_cur, z_goal)
            losses.append(torch.nn.functional.mse_loss(pred, actions))
        loss = torch.stack(losses).mean()
        return loss, torch.stack(losses).detach()

    def eval_batch(ds, rng_, batches=2):
        model.eval()
        losses = []
        with torch.no_grad():
            for _ in range(batches):
                batch = ds.sample_policy_batch(batch_size, horizon, rng_, success_only=True)
                loss, _ = forward_loss(batch)
                losses.append(float(loss.detach().cpu()))
        model.train()
        return float(np.mean(losses))

    logger.log({"event": "start", "parameters": count_parameters(model), "horizon": horizon}, step=0)
    best_val = float("inf")
    for step in range(1, max_steps + 1):
        model.train()
        batch = train_ds.sample_policy_batch(batch_size, horizon, rng, success_only=True)
        optimizer.zero_grad(set_to_none=True)
        loss, member_losses = forward_loss(batch)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        if step % log_every == 0 or step == 1:
            metrics = {
                "train/loss": float(loss.detach().cpu()),
                "train/member_loss_max": float(member_losses.max().detach().cpu()),
                "train/grad_norm": float(grad_norm),
                "train/lr": optimizer.param_groups[0]["lr"],
            }
            logger.log(metrics, step)
            if step == 1 or step % (log_every * 5) == 0:
                print(f"[policy] step {step}/{max_steps} loss={metrics['train/loss']:.4f}")
        if step % eval_every == 0 or step == max_steps:
            val_loss = eval_batch(val_ds, np.random.default_rng(424242))
            logger.log({"val/loss": val_loss}, step)
            print(f"[policy] val step {step}: loss={val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                torch.save({"model": model.state_dict(), "step": step, "val_loss": val_loss, "config": to_plain(cfg)}, run_dir / "checkpoints" / "best.pt")
        if step % save_every == 0:
            torch.save({"model": model.state_dict(), "step": step}, run_dir / "checkpoints" / "last.pt")
    torch.save({"model": model.state_dict(), "step": max_steps, "val_loss": best_val}, run_dir / "checkpoints" / "last.pt")
    logger.log({"event": "done", "best_val": best_val, "steps": max_steps}, step=max_steps)
    logger.close()
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
