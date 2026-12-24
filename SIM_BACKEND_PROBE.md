# MuJoCo / PyBullet probe

Both engines were installed into `.venv` and run headlessly on the current host
(Python 3.13, 2× A6000 available; this probe is CPU physics + offscreen render).

## Installed

- `mujoco 4.2.0`
- `pybullet 3.2.7`

## Minimal scene

A 3-D plane, a movable 0.2 m box, and a free 0.16 m sphere with an initial push.
Each backend ran 1000 physics steps, queried contacts, and rendered one 160×160
camera frame.  The probe is a microbenchmark, not a general performance claim.

| Backend | Physics steps/s | Peak RSS | Contacts | Render |
|---|---:|---:|---:|---|
| MuJoCo | ~226k | ~172 MB | 5 | EGL offscreen |
| PyBullet | ~109k | ~68 MB | 1 | TinyRenderer |

MuJoCo was faster on this tiny free-body scene; PyBullet used less memory in
this run.  Both are far lighter than a Unity/Isaac/Habitat stack.

## Files

- `scripts/sim_backend_probe.py`
- `artifacts/runs/sim_probe/metrics.json`
- `artifacts/runs/sim_probe/mujoco_frame.png`
- `artifacts/runs/sim_probe/pybullet_frame.png`

## Recommendation

Use **MuJoCo** for the first rich-contact vertical slice (proprioception,
contact/force, camera/depth, body dynamics).  Keep **PyBullet** as a lightweight
fallback for quick multi-body/multi-agent prototypes.  Do not introduce a game
engine or Isaac-scale stack yet.
