# RL / simulation stack

This repo now has two Python environments because the ecosystem splits on
MuJoCo / Python versions.

## Main env: `.venv` (Python 3.13.18)

Used for the project, JEPA, TorchRL training and MetaWorld.

| Package | Version |
|---|---|
| torch | 2.15.0+cu134 |
| mujoco | 4.2.0 |
| gymnasium | 1.4.0 |
| torchrl | 0.15.0 |
| tensordict | 0.15.7 |
| metaworld | 3.1.2 |
| imageio | 2.39.0 |

Installed with:

```bash
.venv/bin/python -m pip install gymnasium==1.4.0 torchrl==0.15.0
.venv/bin/python -m pip install --no-deps metaworld-3.1.2-py3-none-any.whl
.venv/bin/python -m pip install imageio
```

MetaWorld's metadata pins `mujoco==3.3.0` for Python < 3.14, but the current
3.1.2 wheel works with MuJoCo 4.2.0 in the smoke test.  The install is done with
`--no-deps` to avoid downgrading the project environment.

Smoke test:

```bash
PYTHONPATH=src MUJOCO_GL=egl .venv/bin/python scripts/check_rl_stack.py
```

It checks Gymnasium `Reacher-v5`, TorchRL's `GymEnv`, and MetaWorld `reach-v3`
through TorchRL's `GymWrapper`.

## RoboSuite env: `.venv-robosuite` (Python 3.12.2)

RoboSuite 1.5.2 currently fails inside `get_joint_qpos_addr` with MuJoCo 4.2,
and its pinned `mink==0.0.5` requires `numpy<2`.  The Python 3.13 main env does
not have a `numpy<2` wheel for that combination, so RoboSuite is isolated:

| Package | Version |
|---|---|
| robosuite | 1.5.2 |
| mujoco | 3.3.0 |
| numpy | 1.26.4 |
| mink | 0.0.5 |
| qpsolvers | 4.14.0 |
| numba | 0.68.1 |
| opencv-python | 4.11.0.86 |

Smoke test (no torch needed for simulation):

```bash
MUJOCO_GL=egl PYTHONPATH=src .venv-robosuite/bin/python scripts/check_robosuite.py
```

This creates a Panda `Lift` environment with `agentview` and eye-in-hand
cameras and runs a zero-action step.

## What to use

- **Training / JEPA / TorchRL / MetaWorld:** `.venv`
- **RoboSuite simulation:** `.venv-robosuite`
- If a training loop is needed on top of RoboSuite, the next step is to add
  PyTorch + TorchRL to `.venv-robosuite`; currently that env is intentionally
  isolated and simulation-only.
