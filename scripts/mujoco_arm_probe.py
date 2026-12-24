#!/usr/bin/env python
"""Probe the multimodal MuJoCo arm testbed.

Runs a short joint-target sequence, records force/touch/audio/gravity and stereo
frames, and writes a metrics JSON plus a figure.  This is a sensor/actuator
feasibility probe, not a trained cognitive policy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hjepa_lab.envs.mujoco_arm import MujocoArmWorld
from hjepa_lab.utils.logging import save_json


def main() -> None:
    out = Path("artifacts/runs/arm_probe")
    out.mkdir(parents=True, exist_ok=True)
    env = MujocoArmWorld(seed=0)
    obs = env.reset()
    max_touch = 0.0
    max_force = 0.0
    max_audio = 0.0
    max_con = 0
    frame = None
    # home briefly, then lower the hand toward the object/table
    for step in range(180):
        target = np.array([0.0, 0.0]) if step < 20 else np.array([0.6, 0.0])
        obs, info = env.step(target)
        max_touch = max(max_touch, info["touch"])
        max_force = max(max_force, info["force_norm"])
        max_audio = max(max_audio, info["audio_energy"])
        max_con = max(max_con, info["ncon"])
        if step == 70:
            frame = obs["vision"].copy()
            info_frame = dict(info)
    if frame is None:
        frame = obs["vision"].copy()
    metrics = {
        "max_touch": max_touch,
        "max_force_norm": max_force,
        "max_audio_energy": max_audio,
        "max_contact_count": max_con,
        "gravity_sensor": obs["gravity"].tolist(),
        "audio_bands_active": np.flatnonzero(obs["audio"] > 0.01).tolist(),
        "obs_dim": int(env.obs_dim),
        "vision_shape": list(obs["vision"].shape),
        "frame_info": info_frame,
    }
    save_json(out / "metrics.json", metrics)
    fig, ax = plt.subplots(1, 2, figsize=(6, 3))
    for i, name in enumerate(("left", "right")):
        ax[i].imshow(frame[i])
        ax[i].axis("off")
        ax[i].set_title(f"{name} camera")
    fig.tight_layout()
    fig.savefig(out / "stereo_frame.png", dpi=150)
    print(json.dumps(metrics, indent=2))
    print(f"done: {out}")


if __name__ == "__main__":
    main()
