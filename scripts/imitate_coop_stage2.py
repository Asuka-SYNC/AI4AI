#!/usr/bin/env python
"""Teacher-student imitation for the Stage-2 cooperative signalling task.

A scripted demonstrator teaches a shared actor:
  step 0: leader sends the target side on channel 0; both wait
  step 1: both push the heavy stone in the signalled direction
  step 2+: leader climbs the stone and the target platform; follower waits

The student sees role/self-other observations and the received 12-channel
message.  This is a first social-learning / imitation experiment; the
demonstrator is a scaffold and can later be replaced by a peer policy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hjepa_lab.config import parse_args, resolve_config, pick_device
from hjepa_lab.envs.coop_multi import CoopMultiConfig, CoopMultiWorld
from hjepa_lab.models.coop_comm_actor import CoopCommActor
from hjepa_lab.utils.logging import save_json
from hjepa_lab.utils.seed import set_seed


def teacher_action(world: CoopMultiWorld, step: int, leader: int, target: int):
    messages = np.zeros((2, world.cfg.n_messages), dtype=np.float32)
    actions = np.array([8, 8], dtype=np.int64)  # wait
    # leader signals the target side on channel 0
    messages[leader, 0] = -1.0 if target == 0 else 1.0
    if step == 0:
        return actions, messages
    if step == 1:
        push = 7 if target == 0 else 5  # push west (left) or east (right)
        return np.array([push, push], dtype=np.int64), messages
    # Climb: leader's shortest fixed path to stone -> target platform.
    if target == 0:  # left platform at (1, 2)
        path = [3, 2, 3] if leader == 0 else [3, 0, 3]
    else:            # right platform at (5, 2)
        path = [1, 2, 1] if leader == 0 else [1, 0, 1]
    idx = step - 2
    if idx < len(path):
        actions[leader] = path[idx]
    return actions, messages


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    device = pick_device(cfg)
    set_seed(int(cfg.get("seed", 0)))
    ic = cfg.get("imitation", {})
    wc = cfg.get("world", {})
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/coop_stage2_imitation"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    world_cfg = CoopMultiConfig(
        width=int(wc.get("width", 7)),
        height=int(wc.get("height", 5)),
        max_steps=int(wc.get("max_steps", 80)),
        n_agents=int(wc.get("n_agents", 2)),
        n_messages=int(wc.get("n_messages", 12)),
        leader_fixed=bool(wc.get("leader_fixed", False)),
    )
    probe = CoopMultiWorld(world_cfg, seed=0)
    obs_dim = probe.obs_dim
    hidden = int(ic.get("hidden_dim", 256))
    n_layers = int(ic.get("n_layers", 2))
    demos = int(ic.get("demos_per_condition", 80))
    max_steps = int(ic.get("max_steps", 80))
    print(f"[imitation] obs_dim={obs_dim} hidden={hidden} demos/condition={demos}")

    observations, action_labels, message_labels = [], [], []
    for target in (0, 1):
        for leader in (0, 1):
            for seed in range(demos):
                env = CoopMultiWorld(world_cfg, seed=seed)
                env.reset(seed=seed)
                env.target_side = target
                env.foods[:] = False
                env.foods[2, 1 if target == 0 else 5] = True
                env.leader = leader
                for step in range(max_steps):
                    if env.done:
                        break
                    obs = env.observation()
                    actions, messages = teacher_action(env, step, leader, target)
                    observations.append(obs.copy())
                    action_labels.append(actions.copy())
                    message_labels.append(messages.copy())
                    env.step(actions, messages)
    obs_t = torch.from_numpy(np.stack(observations).reshape(-1, obs_dim)).float().to(device)
    act_t = torch.from_numpy(np.stack(action_labels).reshape(-1)).long().to(device)
    msg_t = torch.from_numpy(np.stack(message_labels).reshape(-1, world_cfg.n_messages)).float().to(device)
    print(f"[imitation] samples={obs_t.shape[0]}")

    actor = CoopCommActor(
        obs_dim, n_actions=9, n_messages=world_cfg.n_messages,
        hidden_dim=hidden, n_layers=n_layers,
    ).to(device)
    opt = torch.optim.Adam(actor.parameters(), lr=float(ic.get("lr", 1e-3)))
    batch = int(ic.get("batch_size", 128))
    epochs = int(ic.get("epochs", 400))
    msg_weight = float(ic.get("message_loss_weight", 1.0))
    for epoch in range(1, epochs + 1):
        idx = torch.randperm(obs_t.shape[0], device=device)[:batch]
        logits, msg_pred = actor(obs_t[idx])
        action_loss = F.cross_entropy(logits, act_t[idx])
        message_loss = F.mse_loss(msg_pred, msg_t[idx])
        loss = action_loss + msg_weight * message_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if epoch % 50 == 0 or epoch == 1:
            print(f"[imitation] epoch {epoch} action_loss={float(action_loss):.4f} msg_loss={float(message_loss):.4f}")

    @torch.no_grad()
    def run(target: int, leader: int, mask_messages: bool = False):
        env = CoopMultiWorld(world_cfg, seed=0)
        env.reset(seed=0)
        env.target_side = target
        env.foods[:] = False
        env.foods[2, 1 if target == 0 else 5] = True
        env.leader = leader
        actor.eval()
        while not env.done:
            obs = env.observation()
            if mask_messages:
                obs = obs.copy()
                obs[:, -world_cfg.n_messages :] = 0.0
            logits, msgs = actor(torch.from_numpy(obs).float().to(device))
            actions = logits.argmax(dim=-1).cpu().numpy()
            env.step(actions, msgs.cpu().numpy())
        return env.info()

    results = {}
    for target in (0, 1):
        for leader in (0, 1):
            results[f"target_{target}_leader_{leader}"] = run(target, leader)
            results[f"target_{target}_leader_{leader}_no_msg"] = run(target, leader, mask_messages=True)
    torch.save({"model": actor.state_dict()}, run_dir / "checkpoints/actor.pt")
    save_json(run_dir / "metrics.json", results)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("success", "correct_pushes", "wrong_pushes", "stone_moves", "max_height", "fitness")} for k, v in results.items()}, indent=2))
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
