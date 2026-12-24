#!/usr/bin/env python
"""Evolution of a language-conditioned policy in the kill-instruction task.

The teacher's object word (red/purple) is part of the observation and the
fitness definition.  This is a first causal language experiment: words are not
an external LLM; they are grounded in which predator must die.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hjepa_lab.config import parse_args, resolve_config
from hjepa_lab.envs.eco_language import GroundedInstructionKill
from hjepa_lab.models.eco_policy import EcoPolicy
from hjepa_lab.utils.logging import save_json
from hjepa_lab.utils.seed import set_seed


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    set_seed(int(cfg.get("seed", 0)))
    ec = cfg.get("eco", {})
    language = bool(ec.get("use_language", True))
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/eco_language"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    generations = int(ec.get("generations", 30))
    population = int(ec.get("population", 48))
    eval_seeds = [int(s) for s in ec.get("eval_seeds", [0, 1])]
    test_seeds = [int(s) for s in ec.get("test_seeds", [100, 101])]
    max_steps = int(ec.get("max_steps", 80))
    elite_frac = float(ec.get("elite_frac", 0.25))
    mutation_sigma = float(ec.get("mutation_sigma", 0.1))
    env_probe = GroundedInstructionKill(max_steps=max_steps, use_language=language, seed=0)
    obs_dim = env_probe.obs_dim
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 404)
    genomes = [EcoPolicy(obs_dim, rng=rng).flat() for _ in range(population)]
    print(f"[lang] language={language} obs_dim={obs_dim} population={population} generations={generations}")

    def evaluate(genome: np.ndarray, seeds):
        policy = EcoPolicy(obs_dim)
        policy.set_flat(genome)
        fits, targets, wrongs = [], [], []
        by_instruction = {0: [], 1: []}
        for seed in seeds:
            for instruction in (0, 1):
                task = GroundedInstructionKill(max_steps=max_steps, use_language=language, seed=seed)
                task.reset(instruction=instruction, seed=seed)
                while not task.env.done:
                    obs, reward, done, info = task.step(policy.forward(task.observation()))
                    if done:
                        break
                # If target is still alive at max_steps, target_dead is False.
                target_dead = not bool(task.env.predator_alive[instruction])
                wrong_dead = not bool(task.env.predator_alive[1 - instruction])
                fits.append(10.0 * float(target_dead) - 3.0 * float(wrong_dead))
                targets.append(float(target_dead))
                wrongs.append(float(wrong_dead))
                by_instruction[instruction].append(float(target_dead))
        return {
            "fitness": float(np.mean(fits)),
            "target_rate": float(np.mean(targets)),
            "wrong_rate": float(np.mean(wrongs)),
            "by_instruction": {str(k): float(np.mean(v)) for k, v in by_instruction.items()},
        }

    metrics = []
    best_genome = genomes[0]
    for gen in range(generations):
        results = [evaluate(g, eval_seeds) for g in genomes]
        order = sorted(range(population), key=lambda i: results[i]["fitness"], reverse=True)
        best_genome = genomes[order[0]].copy()
        metrics.append(
            {
                "generation": gen,
                "best_fitness": results[order[0]]["fitness"],
                "mean_fitness": float(np.mean([r["fitness"] for r in results])),
                "best_target_rate": results[order[0]]["target_rate"],
                "best_wrong_rate": results[order[0]]["wrong_rate"],
                "best_by_instruction": results[order[0]]["by_instruction"],
            }
        )
        print(
            f"[lang] gen {gen:02d} best_fitness={results[order[0]]['fitness']:.2f} "
            f"target={results[order[0]]['target_rate']:.2f} wrong={results[order[0]]['wrong_rate']:.2f}"
        )
        n_elite = max(1, int(population * elite_frac))
        next_gen = [genomes[i].copy() for i in order[:n_elite]]
        while len(next_gen) < population:
            parent = next_gen[int(rng.integers(0, n_elite))]
            next_gen.append(parent + rng.normal(0, mutation_sigma, parent.shape).astype(np.float32))
        genomes = next_gen

    final = evaluate(best_genome, test_seeds)
    np.savez(run_dir / "checkpoints/best_policy.npz", genome=best_genome, obs_dim=obs_dim, language=language)
    save_json(run_dir / "metrics.json", {"generations": metrics, "final_test": final, "language": language})
    print(json.dumps({"final_test": final, "language": language}, indent=2))
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
