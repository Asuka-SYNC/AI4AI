#!/usr/bin/env python
"""Progressive capacity expansion of the Stage-2 evolutionary policy.

A small shared actor is evolved first, then its hidden width is expanded with a
function-preserving growth operator (old units copied; new units zero-initialised)
and evolution continues.  We record behaviour before/after each expansion and
compare final performance with the phase schedule.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hjepa_lab.config import parse_args, resolve_config
from hjepa_lab.envs.coop_multi import CoopMultiConfig, CoopMultiWorld
from hjepa_lab.models.coop_comm_policy import CoopCommPolicy
from hjepa_lab.models.growth import expand_policy_genome
from hjepa_lab.utils.logging import save_json
from hjepa_lab.utils.seed import set_seed


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    set_seed(int(cfg.get("seed", 0)))
    wc = cfg.get("world", {})
    pc = cfg.get("progressive", {})
    coop = cfg.get("coop", {})
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/coop_stage2_progressive"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    world_cfg = CoopMultiConfig(
        width=int(wc.get("width", 7)), height=int(wc.get("height", 5)),
        max_steps=int(wc.get("max_steps", 80)), n_agents=int(wc.get("n_agents", 2)),
        n_messages=int(wc.get("n_messages", 12)), leader_fixed=bool(wc.get("leader_fixed", True)),
    )
    probe = CoopMultiWorld(world_cfg, seed=0)
    obs_dim = probe.obs_dim
    population = int(coop.get("population", 48))
    elite_frac = float(coop.get("elite_frac", 0.25))
    sigma = float(coop.get("mutation_sigma", 0.08))
    max_steps = int(coop.get("max_steps", 80))
    phases = pc.get("phases", [
        {"hidden": 32, "generations": 20},
        {"hidden": 128, "generations": 20},
        {"hidden": 256, "generations": 20},
    ])
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 707)
    first_hidden = int(phases[0]["hidden"])
    genomes = [
        CoopCommPolicy(obs_dim, hidden_dim=first_hidden, n_layers=2, rng=rng).flat()
        for _ in range(population)
    ]
    hidden = first_hidden
    all_metrics = []
    print(f"[progressive] obs={obs_dim} pop={population} phases={phases}")

    def run(genome: np.ndarray, target: int):
        policy = CoopCommPolicy(obs_dim, hidden_dim=hidden, n_layers=2)
        policy.set_flat(genome)
        env = CoopMultiWorld(world_cfg, seed=0)
        env.reset(seed=0)
        env.target_side = target
        env.foods[:] = False
        env.foods[2, 1 if target == 0 else 5] = True
        env.leader = 0
        while not env.done and env.step_count < max_steps:
            actions, messages = policy.act_batch(env.observation())
            env.step(actions, messages)
        return env.info()

    def evaluate(genome):
        infos = [run(genome, t) for t in (0, 1)]
        return {
            "fitness": float(np.mean([i["fitness"] for i in infos])),
            "success": float(np.mean([i["success"] for i in infos])),
            "correct": float(np.mean([i["correct_pushes"] for i in infos])),
            "wrong": float(np.mean([i["wrong_pushes"] for i in infos])),
        }

    for phase_idx, phase in enumerate(phases):
        new_hidden = int(phase["hidden"])
        gens = int(phase["generations"])
        if phase_idx > 0:
            # Expand all genomes, preserving the function exactly.
            before = evaluate(genomes[0])
            genomes = [
                expand_policy_genome(g, obs_dim, 9, 12, 2, hidden, new_hidden)
                for g in genomes
            ]
            hidden = new_hidden
            after = evaluate(genomes[0])
            print(f"[grow] {phase_idx}: hidden expanded; retention before={before['fitness']:.2f} after={after['fitness']:.2f}")
        phase_metrics = []
        for gen in range(gens):
            results = [evaluate(g) for g in genomes]
            order = sorted(range(population), key=lambda i: results[i]["fitness"], reverse=True)
            phase_metrics.append({
                "global_generation": len(all_metrics),
                "phase": phase_idx,
                "hidden": hidden,
                "generation": gen,
                "best_fitness": results[order[0]]["fitness"],
                "mean_fitness": float(np.mean([r["fitness"] for r in results])),
                "best_success": results[order[0]]["success"],
                "best_correct": results[order[0]]["correct"],
                "best_wrong": results[order[0]]["wrong"],
            })
            print(f"[progressive] phase {phase_idx} h={hidden} gen {gen:02d} best={results[order[0]]['fitness']:.2f} success={results[order[0]]['success']:.2f}")
            n_elite = max(1, int(population * elite_frac))
            next_gen = [genomes[i].copy() for i in order[:n_elite]]
            while len(next_gen) < population:
                parent = next_gen[int(rng.integers(0, n_elite))]
                next_gen.append(parent + rng.normal(0, sigma, parent.shape).astype(np.float32))
            genomes = next_gen
            all_metrics.append(phase_metrics[-1])
        torch_save = {"hidden": hidden, "genome": genomes[0].copy() if genomes else None}
        np.savez(run_dir / f"checkpoints/phase{phase_idx}_h{hidden}.npz", **torch_save)
    save_json(run_dir / "metrics.json", {"metrics": all_metrics, "phases": phases})
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
