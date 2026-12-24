#!/usr/bin/env python
"""Evolutionary Stage 2: cooperative heavy-stone signalling task."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hjepa_lab.config import parse_args, resolve_config
from hjepa_lab.envs.coop_multi import CoopMultiConfig, CoopMultiWorld
from hjepa_lab.models.coop_comm_policy import CoopCommPolicy
from hjepa_lab.utils.logging import save_json
from hjepa_lab.utils.seed import set_seed


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    set_seed(int(cfg.get("seed", 0)))
    ec = cfg.get("coop", {})
    wc = cfg.get("world", {})
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/coop_stage2"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    world_cfg = CoopMultiConfig(
        width=int(wc.get("width", 7)),
        height=int(wc.get("height", 5)),
        max_steps=int(wc.get("max_steps", 80)),
        n_agents=int(wc.get("n_agents", 2)),
        n_messages=int(wc.get("n_messages", 12)),
        leader_fixed=bool(wc.get("leader_fixed", True)),
    )
    probe = CoopMultiWorld(world_cfg, seed=int(cfg.get("seed", 0)))
    obs_dim = probe.obs_dim
    generations = int(ec.get("generations", 40))
    population = int(ec.get("population", 48))
    hidden = int(ec.get("hidden_dim", 128))
    n_layers = int(ec.get("n_layers", 2))
    elite_frac = float(ec.get("elite_frac", 0.25))
    sigma = float(ec.get("mutation_sigma", 0.08))
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 505)
    genomes = [
        CoopCommPolicy(obs_dim, hidden_dim=hidden, n_layers=n_layers, rng=rng).flat()
        for _ in range(population)
    ]
    print(f"[stage2] obs_dim={obs_dim} hidden={hidden} pop={population} gens={generations}")

    def run(genome: np.ndarray, target_side: int, leader: int = 0, mask_messages: bool = False, max_steps: int = 80):
        policy = CoopCommPolicy(obs_dim, hidden_dim=hidden, n_layers=n_layers)
        policy.set_flat(genome)
        env = CoopMultiWorld(world_cfg, seed=0)
        env.reset(seed=0)
        env.target_side = int(target_side)
        env.foods[:] = False
        env.foods[2, 1 if target_side == 0 else 5] = True
        env.leader = int(leader)
        while not env.done and env.step_count < max_steps:
            obs = env.observation()
            if mask_messages:
                obs = obs.copy()
                obs[:, -env.cfg.n_messages :] = 0.0
            actions, messages = policy.act_batch(obs)
            env.step(actions, messages)
        return env.info()

    def evaluate(genome: np.ndarray):
        infos = [run(genome, s) for s in (0, 1)]
        return {
            "fitness": float(np.mean([i["fitness"] for i in infos])),
            "success": float(np.mean([i["success"] for i in infos])),
            "correct_pushes": float(np.mean([i["correct_pushes"] for i in infos])),
            "wrong_pushes": float(np.mean([i["wrong_pushes"] for i in infos])),
        }

    metrics = []
    best_genome = genomes[0]
    for gen in range(generations):
        results = [evaluate(g) for g in genomes]
        order = sorted(range(population), key=lambda i: results[i]["fitness"], reverse=True)
        best_genome = genomes[order[0]].copy()
        metrics.append(
            {
                "generation": gen,
                "best_fitness": results[order[0]]["fitness"],
                "mean_fitness": float(np.mean([r["fitness"] for r in results])),
                "best_success": results[order[0]]["success"],
                "best_correct": results[order[0]]["correct_pushes"],
                "best_wrong": results[order[0]]["wrong_pushes"],
            }
        )
        print(
            f"[stage2] gen {gen:02d} best={results[order[0]]['fitness']:.2f} "
            f"success={results[order[0]]['success']:.2f} correct={results[order[0]]['correct_pushes']:.2f} wrong={results[order[0]]['wrong_pushes']:.2f}"
        )
        n_elite = max(1, int(population * elite_frac))
        next_gen = [genomes[i].copy() for i in order[:n_elite]]
        while len(next_gen) < population:
            parent = next_gen[int(rng.integers(0, n_elite))]
            next_gen.append(parent + rng.normal(0, sigma, parent.shape).astype(np.float32))
        genomes = next_gen

    # diagnostics
    final = {
        "target_left": run(best_genome, 0),
        "target_right": run(best_genome, 1),
        "message_ablation_left": run(best_genome, 0, mask_messages=True),
        "message_ablation_right": run(best_genome, 1, mask_messages=True),
        "role_swapped_left": run(best_genome, 0, leader=1),
    }
    np.savez(run_dir / "checkpoints/best_policy.npz", genome=best_genome, obs_dim=obs_dim, hidden=hidden)
    save_json(run_dir / "metrics.json", {"generations": metrics, "diagnostics": final})
    print(json.dumps(final, indent=2))
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
