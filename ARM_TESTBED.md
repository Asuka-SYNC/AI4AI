# MuJoCo arm sensorimotor testbed (P0/P1 scaffold)

This is the first physical testbed for the multimodal fast/slow architecture.
It is **not** the full cognitive system yet.

## What exists

- 2-link arm with joint-target position servos (MuJoCo);
- gravity, accelerometer and gyro sensors at the hand;
- wrist `touch` and 3-D `force` sensors;
- two synchronized 64×64 cameras;
- synthetic 16-band contact-audio signal (energy bands from contact forces);
- a free object on a table; no food, no reward;
- `MujocoArmWorld.step(target)` accepts two joint target angles;
- `observation()` returns vision + proprio + touch/force + gravity + audio;
- `observation_vector()` is 38-D for a compact policy input.

## Sensor suite

| Sensor | Shape | Notes |
|---|---|---|
| stereo vision | 2×64×64×3 | left/right cameras |
| qpos/qvel | 2+2 | joint state |
| actuator force | 2 | servo/effort readout |
| hand touch | 1 | contact touch sensor |
| hand force | 3 | 3-D wrist force |
| accelerometer | 3 | includes gravity + acceleration |
| gyro | 3 | angular velocity |
| gravity | 3 | explicit world gravity |
| audio | 16 | contact-event spectral bands |
| hand position | 3 | end-effector |

## What is not implemented yet

- learned fast reflex controller / short-horizon predictor;
- slow workspace and override/inhibit arbitration;
- JEPA prediction service connected to the arm;
- inverse dynamics / object property inference;
- real learned control of the arm under gravity and contact;
- audio source separation/semantics (the audio is currently a synthetic
  contact-force driven band signal).

The current position servo is the low-level P0 feedback; the learned fast P1
controller and the slow P2 workspace are the next steps.

## Current probe

`scripts/mujoco_arm_probe.py` runs a short motion, records max touch/force/
audio/contact metrics and stereo frames.  The high contact-force values in the
probe reflect the stiff position servos; the control/gain model still needs
tuning before this is a physically realistic robot.

Files:

- `src/hjepa_lab/envs/mujoco_arm.py`
- `scripts/mujoco_arm_probe.py`
- `artifacts/runs/arm_probe/metrics.json`
- `artifacts/runs/arm_probe/stereo_frame.png`

## P1/P2 control skeleton (initial attempt)

`src/hjepa_lab/control/arm_reflex.py` now contains:

- `FastReflex`: a force-limited joint-target selector (P1 skeleton);
- `SlowWorkspace`: a slow target/override scheduler (P2 skeleton).

`scripts/arm_fast_slow_probe.py` runs the arm with a slow approach/home schedule,
with and without the fast force reflex.  In the current high-stiffness position
servos, the reflex **does not yet reduce peak force** (it can even increase it
because retraction causes another collision).  This is a controller/gain and
contact-dynamics problem, not evidence for the architecture.  The next step is
to move the low-level controller to torque/PD + gravity compensation and tune
the reflex threshold with a realistic contact model.
