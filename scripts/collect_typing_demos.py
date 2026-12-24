#!/usr/bin/env python
"""Collect single-key demonstrations from a fingertip IK expert."""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from hjepa_lab.envs.allegro_typing import AllegroTypingWorld, LETTERS

L1, L2 = 0.28, 0.24


def expert_action(env: AllegroTypingWorld, letter: str) -> np.ndarray:
    gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{letter}")
    key = env.model.geom_pos[gid][:2]
    side = "left" if key[1] < 0 else "right"
    q_idx = [0, 1] if side == "left" else [18, 19]
    act_idx = [0, 1] if side == "left" else [2, 3]
    tip_name = f"{side}_hand_ff_tip"

    def tip(q):
        d = mujoco.MjData(env.model)
        d.qpos[:] = env.data.qpos
        d.qpos[q_idx] = q
        mujoco.mj_forward(env.model, d)
        bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, tip_name)
        return d.xpos[bid][:2]

    res = least_squares(lambda q: tip(q) - key, env.data.qpos[q_idx],
                        bounds=([-1.8, -1.8], [1.8, 1.8]))
    action = np.zeros(env.action_dim, dtype=np.float32)
    action[act_idx[0]] = res.x[0]
    action[act_idx[1]] = res.x[1]
    return action


def main() -> None:
    env = AllegroTypingWorld(image_size=64, target="A")
    images, actions, goals = [], [], []
    successes = {}
    for letter in LETTERS:
        env.reset(target=letter)
        action = expert_action(env, letter)
        success = False
        for step in range(80):
            obs, reward, done, info = env.step(action)
            if step % 8 == 0:
                images.append(obs["vision"])
                actions.append(action)
                goals.append(obs["next_target"])
            success = success or done
        successes[letter] = success
    out = Path("artifacts/data")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "typing_single_key_demos.npz",
        images=np.asarray(images, dtype=np.uint8),
        actions=np.asarray(actions, dtype=np.float32),
        goals=np.asarray(goals, dtype=np.float32),
    )
    meta = {
        "keys": list(LETTERS),
        "expert_success": successes,
        "n_frames": len(images),
        "image_shape": list(images[0].shape),
        "action_dim": int(env.action_dim),
    }
    (out / "typing_single_key_demos.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({"success": sum(successes.values()), "total": len(successes),
                      "n_frames": len(images)}, indent=2))


if __name__ == "__main__":
    main()
