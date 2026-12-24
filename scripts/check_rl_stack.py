#!/usr/bin/env python
"""Smoke-check the main RL stack: Gymnasium, TorchRL and MetaWorld."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym
import torchrl
import tensordict
import metaworld
from torchrl.envs import GymEnv, GymWrapper

from hjepa_lab.utils.logging import save_json


def main() -> None:
    out = Path("artifacts/runs/rl_stack")
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gymnasium": gym.__version__,
        "torchrl": torchrl.__version__,
        "tensordict": tensordict.__version__,
        "metaworld_env": "reach-v3",
    }
    # Gymnasium + MuJoCo
    g = gym.make("Reacher-v5")
    obs, info = g.reset(seed=0)
    result["gym_reacher_obs_shape"] = list(np.asarray(obs).shape)
    g.close()
    # TorchRL wrapper
    tg = GymEnv("Reacher-v5")
    td = tg.reset()
    td2 = tg.step(td.set("action", tg.action_spec.rand()))
    result["torchrl_reacher_reward"] = float(td2.get(("next", "reward")))
    tg.close()
    # MetaWorld via TorchRL
    mt = metaworld.MT1("reach-v3", seed=0)
    env = mt.train_classes["reach-v3"]()
    env.set_task(mt.train_tasks[0])
    me = GymWrapper(env)
    mtd = me.reset()
    mtd2 = me.step(mtd.set("action", me.action_spec.rand()))
    result["torchrl_metaworld_reward"] = float(mtd2.get(("next", "reward")))
    me.close()
    save_json(out / "main_smoke.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
