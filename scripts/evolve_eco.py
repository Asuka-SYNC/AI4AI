#!/usr/bin/env python
"""Generational evolution in the EcoWorld with an online JEPA world model.

Two learning loops share one stream of experience:

  1. Evolution: a population of small policies is evaluated on the ecology,
     selected by fitness, and mutated over generations.
  2. Online JEPA: trajectories of the current elites are added to a replay
     buffer and a small pixel JEPA is trained after every generation.

The policy sees compact relative sensor features (food, predators, stones);
the JEPA sees the rendered pixels.  This first prototype deliberately separates
"survival policy evolution" from "visual world-model learning" so both loops can
be inspected independently.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from hjepa_lab.config import parse_args, resolve_config, pick_device
from hjepa_lab.envs.eco_world import EcoWorld, EcoWorldConfig
from hjepa_lab.models.eco_policy import EcoPolicy
from hjepa_lab.models.factory import build_jepa
from hjepa_lab.utils.logging import save_json
from hjepa_lab.utils.seed import set_seed


def make_env_cfg(cfg) -> EcoWorldConfig:
    ec = cfg.get("eco", {})
    keys = [
        "n_food", "n_predators", "n_stones", "n_trees", "max_steps",
        "fixed_kill_layout", "predator_chase", "predator_speed_scale",
        "fitness_food_weight", "fitness_kill_weight", "fitness_health_weight",
        "fitness_energy_weight", "fitness_survival_weight", "max_projectiles",
        "observe_events",
    ]
    kwargs = {k: ec[k] for k in keys if k in ec}
    kwargs.setdefault("image_size", 32)
    kwargs.setdefault("max_steps", 100)
    return EcoWorldConfig(**kwargs)


def run_episode(env: EcoWorld, policy: EcoPolicy, render: bool = False) -> Dict:
    env.reset()
    pixels = [env.render()] if render else None
    actions = []
    while not env.done:
        a = policy.forward(env.observation_vector())
        obs, reward, done, info = env.step(a, render_obs=render)
        actions.append(a)
        if render:
            pixels.append(obs)
    info = dict(info)
    info["actions"] = np.stack(actions) if actions else np.zeros((0, 3), dtype=np.float32)
    if render:
        info["pixels"] = np.stack(pixels) if pixels else np.zeros((0, 32, 32, 3), dtype=np.uint8)
    return info


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    device = pick_device(cfg)
    set_seed(int(cfg.get("seed", 0)))
    threads = int(cfg.get("num_threads", 0) or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    ec = cfg.get("eco", {})
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/eco"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    generations = int(ec.get("generations", 12))
    population = int(ec.get("population", 24))
    eval_seeds = [int(s) for s in ec.get("eval_seeds", [0, 1])]
    test_seeds = [int(s) for s in ec.get("test_seeds", [100, 101, 102])]
    elite_frac = float(ec.get("elite_frac", 0.25))
    mutation_sigma = float(ec.get("mutation_sigma", 0.1))
    record_elites = int(ec.get("record_elites", 4))
    wm_steps = int(ec.get("world_model_steps", 20))
    wm_batch = int(ec.get("world_model_batch", 8))
    wm_seq = int(ec.get("world_model_seq", 5))
    wm_lr = float(ec.get("world_model_lr", 5e-4))
    env_cfg = make_env_cfg(cfg)
    envs = [EcoWorld(env_cfg, seed=s) for s in eval_seeds]
    obs_dim = envs[0].obs_dim
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 2025)

    # JEPA world model and optimizer
    world = build_jepa(cfg, action_dim=3, image_size=env_cfg.image_size, proprio_dim=0).to(device)
    opt = torch.optim.AdamW(world.parameters(), lr=wm_lr, weight_decay=0.01)
    print(f"[eco] device={device} obs_dim={obs_dim} world_params={sum(p.numel() for p in world.parameters()):,}")

    # initial random population
    genomes = [EcoPolicy(obs_dim, rng=rng).flat() for _ in range(population)]
    train_buffer: List[Dict] = []
    val_buffer: List[Dict] = []
    metrics = []
    best_fitness = -1e9
    best_genome = None

    def evaluate(genome: np.ndarray, env_list, seeds, render=False):
        policy = EcoPolicy(obs_dim)
        policy.set_flat(genome)
        fits, foods, kills, survivals = [], [], [], []
        recorded = []
        for env, seed in zip(env_list, seeds):
            info = run_episode(env, policy, render=render)
            fits.append(info["fitness"])
            foods.append(info["food_eaten"])
            kills.append(info["kills"])
            survivals.append(info["step"] / env_cfg.max_steps)
            if render:
                recorded.append({"pixels": info["pixels"], "actions": info["actions"], "fitness": info["fitness"]})
        return {
            "fitness": float(np.mean(fits)),
            "food": float(np.mean(foods)),
            "kills": float(np.mean(kills)),
            "survival": float(np.mean(survivals)),
            "recorded": recorded,
        }

    def train_world() -> Dict[str, float]:
        if not train_buffer:
            return {"train_loss": 0.0, "val_loss": 0.0}
        world.train()
        losses = []
        for _ in range(wm_steps):
            batch_obs, batch_actions = sample_jepa_batch(train_buffer, wm_batch, wm_seq, rng)
            loss = world.loss(batch_obs.to(device), actions=batch_actions.to(device))["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(world.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        world.eval()
        vals = []
        with torch.no_grad():
            for _ in range(4):
                batch_obs, batch_actions = sample_jepa_batch(val_buffer, wm_batch, wm_seq, rng)
                loss = world.loss(batch_obs.to(device), actions=batch_actions.to(device))["loss"]
                vals.append(float(loss.detach().cpu()))
        return {"train_loss": float(np.mean(losses)), "val_loss": float(np.mean(vals))}

    last_evaluated_genomes = genomes
    for gen in range(generations):
        results = [evaluate(g, envs, eval_seeds, render=False) for g in genomes]
        last_evaluated_genomes = [g.copy() for g in genomes]
        order = sorted(range(population), key=lambda i: results[i]["fitness"], reverse=True)
        best_fitness = max(best_fitness, results[order[0]]["fitness"])
        best_genome = genomes[order[0]].copy()
        print(
            f"[evo] gen {gen:02d} best={results[order[0]]['fitness']:.3f} "
            f"mean={np.mean([r['fitness'] for r in results]):.3f}"
        )

        # record top policies for the online world model
        recorded = []
        for i in order[:record_elites]:
            rec = evaluate(genomes[i], envs[:1], eval_seeds[:1], render=True)["recorded"][0]
            recorded.append(rec)
        if gen == 0:
            val_buffer.extend(recorded[:2])
            train_buffer.extend(recorded[2:])
        else:
            train_buffer.extend(recorded)
        wm_metrics = train_world()

        metrics.append(
            {
                "generation": gen,
                "best_fitness": results[order[0]]["fitness"],
                "mean_fitness": float(np.mean([r["fitness"] for r in results])),
                "best_food": results[order[0]]["food"],
                "best_kills": results[order[0]]["kills"],
                "best_survival": results[order[0]]["survival"],
                "mean_food": float(np.mean([r["food"] for r in results])),
                "mean_kills": float(np.mean([r["kills"] for r in results])),
                "mean_survival": float(np.mean([r["survival"] for r in results])),
                **wm_metrics,
            }
        )

        # selection + mutation
        n_elite = max(1, int(population * elite_frac))
        elites = [genomes[i].copy() for i in order[:n_elite]]
        next_gen = [g.copy() for g in elites]
        while len(next_gen) < population:
            parent = elites[int(rng.integers(0, len(elites)))]
            child = parent + rng.normal(0, mutation_sigma, parent.shape).astype(np.float32)
            next_gen.append(child)
        genomes = next_gen

    # final evaluation on held-out layouts
    final_results = [evaluate(g, [EcoWorld(env_cfg, seed=s) for s in test_seeds], test_seeds) for g in last_evaluated_genomes]
    order = sorted(range(population), key=lambda i: final_results[i]["fitness"], reverse=True)
    final_best = final_results[order[0]]
    best_policy = EcoPolicy(obs_dim)
    best_policy.set_flat(last_evaluated_genomes[order[0]])
    np.savez(
        run_dir / "checkpoints/best_policy.npz",
        genome=last_evaluated_genomes[order[0]],
        obs_dim=obs_dim,
        fitness=final_best["fitness"],
    )
    torch.save({"model": world.state_dict()}, run_dir / "checkpoints/world_model.pt")
    save_json(run_dir / "metrics.json", {"generations": metrics, "final_test": final_best, "best_fitness": best_fitness})
    print(json.dumps({"final_test": final_best, "best_fitness": best_fitness}, indent=2))
    print(f"done: {run_dir}")


def sample_jepa_batch(buffer: List[Dict], batch: int, seq: int, rng: np.random.Generator):
    obs_list, act_list = [], []
    usable = [t for t in buffer if t["pixels"].shape[0] >= seq + 1]
    for _ in range(batch):
        t = usable[int(rng.integers(0, len(usable)))]
        hi = int(t["pixels"].shape[0]) - (seq + 1)
        start = int(rng.integers(0, hi + 1)) if hi > 0 else 0
        obs_list.append(t["pixels"][start : start + seq + 1])
        act_list.append(t["actions"][start : start + seq])
    obs = torch.from_numpy(np.stack(obs_list)).float().div_(255.0).permute(0, 1, 4, 2, 3).contiguous()
    actions = torch.from_numpy(np.stack(act_list)).float()
    return obs, actions


if __name__ == "__main__":
    main()
