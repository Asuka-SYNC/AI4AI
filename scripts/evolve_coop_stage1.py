#!/usr/bin/env python
"""Evolutionary Stage 1A: push a low stone, climb, reach food on a platform."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hjepa_lab.config import parse_args, resolve_config
from hjepa_lab.envs.coop_grid import CoopGridConfig, CoopGridWorld
from hjepa_lab.models.coop_policy import CoopPolicy
from hjepa_lab.utils.logging import save_json
from hjepa_lab.utils.seed import set_seed


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    set_seed(int(cfg.get("seed", 0)))
    ec = cfg.get("coop", {})
    wc = cfg.get("world", {})
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/coop_stage1"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    world_cfg = CoopGridConfig(
        width=int(wc.get("width", 6)),
        height=int(wc.get("height", 6)),
        max_steps=int(wc.get("max_steps", 60)),
        stage=str(wc.get("stage", "stage1a")),
    )
    probe = CoopGridWorld(world_cfg, seed=int(cfg.get("seed", 0)))
    obs_dim = probe.obs_dim
    generations = int(ec.get("generations", 60))
    population = int(ec.get("population", 64))
    hidden = int(ec.get("hidden_dim", 256))
    n_layers = int(ec.get("n_layers", 2))
    elite_frac = float(ec.get("elite_frac", 0.25))
    sigma = float(ec.get("mutation_sigma", 0.08))
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 303)
    genomes = [CoopPolicy(obs_dim, hidden_dim=hidden, n_layers=n_layers, rng=rng).flat() for _ in range(population)]
    print(f"[coop] obs_dim={obs_dim} hidden={hidden} layers={n_layers} pop={population} gens={generations}")

    def evaluate(genome: np.ndarray):
        policy = CoopPolicy(obs_dim, hidden_dim=hidden, n_layers=n_layers)
        policy.set_flat(genome)
        env = CoopGridWorld(world_cfg, seed=int(cfg.get("seed", 0)))
        env.reset()
        while not env.done:
            action = policy.act(env.observation())
            env.step(action)
        info = env.info()
        return info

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
                "best_food": results[order[0]]["food_eaten"],
                "best_stone_moves": results[order[0]]["stone_moves"],
                "best_max_height": results[order[0]]["max_height"],
            }
        )
        print(
            f"[coop] gen {gen:02d} best={results[order[0]]['fitness']:.2f} "
            f"food={results[order[0]]['food_eaten']} stone={results[order[0]]['stone_moves']} h={results[order[0]]['max_height']}"
        )
        n_elite = max(1, int(population * elite_frac))
        next_gen = [genomes[i].copy() for i in order[:n_elite]]
        while len(next_gen) < population:
            parent = next_gen[int(rng.integers(0, n_elite))]
            next_gen.append(parent + rng.normal(0, sigma, parent.shape).astype(np.float32))
        genomes = next_gen
    np.savez(run_dir / "checkpoints/best_policy.npz", genome=best_genome, obs_dim=obs_dim, hidden=hidden, n_layers=n_layers)
    save_json(run_dir / "metrics.json", {"generations": metrics})
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
