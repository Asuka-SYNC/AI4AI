#!/usr/bin/env python
"""Smoke-check RoboSuite; run this with .venv-robosuite (Python 3.12 + MuJoCo 3.3)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import robosuite as suite
import mujoco


def main() -> None:
    out = Path("artifacts/runs/rl_stack")
    out.mkdir(parents=True, exist_ok=True)
    env = suite.make(
        "Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=True,
        use_camera_obs=True, use_object_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=64, camera_widths=64, control_freq=20, horizon=50, ignore_done=True,
    )
    obs = env.reset()
    obs2, reward, done, info = env.step(np.zeros(env.action_dim))
    result = {
        "robosuite": suite.__version__,
        "mujoco": mujoco.__version__,
        "obs_keys": sorted(obs2.keys())[:20],
        "agentview_shape": list(obs2["agentview_image"].shape),
        "action_dim": int(env.action_dim),
        "reward": float(reward),
    }
    env.close()
    (out / "robosuite_smoke.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
