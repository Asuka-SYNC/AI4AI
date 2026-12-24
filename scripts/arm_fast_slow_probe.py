#!/usr/bin/env python
"""P1 fast reflex vs slow-workspace override on the MuJoCo arm.

The slow workspace alternates between "approach" and "home" goals.  The fast
reflex follows that goal unless the hand force exceeds a threshold, in which
case it retracts immediately and holds for a few steps.  This is a hand-coded
control scaffold, not a learned controller.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hjepa_lab.control import FastReflex, SlowWorkspace
from hjepa_lab.envs.mujoco_arm import MujocoArmWorld
from hjepa_lab.utils.logging import save_json


def run(reflex: bool, steps: int = 180):
    env = MujocoArmWorld(seed=0)
    env.reset()
    slow = SlowWorkspace()
    fast = FastReflex(force_threshold=50.0, hold_steps=8)
    forces, audios, contacts, targets = [], [], [], []
    for step in range(steps):
        goal = slow.step(step, slow_interval=80)
        if reflex:
            # use the force measured at the previous step
            force = float(env._sensor("hand_force") @ env._sensor("hand_force")) ** 0.5
            target = fast.act(force, slow_target=goal)
        else:
            target = goal
        obs, info = env.step(target)
        forces.append(info["force_norm"])
        audios.append(info["audio_energy"])
        contacts.append(info["ncon"])
        targets.append(target.tolist())
    return {
        "max_force_norm": max(forces),
        "max_audio_energy": max(audios),
        "max_contact_count": max(contacts),
        "final_hand_pos": env.info()["hand_pos"],
        "final_object_pos": env.info()["object_pos"],
        "forces": forces,
        "audios": audios,
        "targets": targets,
    }


def main() -> None:
    out = Path("artifacts/runs/arm_fast_slow")
    out.mkdir(parents=True, exist_ok=True)
    results = {"no_reflex": run(False), "fast_reflex": run(True)}
    for k, v in results.items():
        v.pop("targets", None)
    save_json(out / "metrics.json", {k: {kk: vv for kk, vv in v.items() if kk not in ("forces", "audios")} for k, v in results.items()})
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for name in results:
        ax[0].plot(results[name]["forces"], label=name)
        ax[1].plot(results[name]["audios"], label=name)
    ax[0].set_ylabel("force norm"); ax[1].set_ylabel("audio energy"); ax[1].set_xlabel("step")
    for a in ax:
        a.legend(frameon=False)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "force_audio.png", dpi=150)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("forces", "audios")} for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
