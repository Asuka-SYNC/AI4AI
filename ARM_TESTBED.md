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

## Parameter-tuning attempt (round 29)

Changes tried:

- fixed base/link self-collision in the XML (base geom shortened, link1
  attached higher);
- joint position servo gains reduced from `kp=10000, kv=100` to
  `kp=1000, kv=20`;
- still using `dt=0.002`, `frame_skip=4`;
- fast reflex threshold 50, hold 8 steps, bang-bang retract to home.

Gain sweep at target q1=0.6 (max hand force norm):

| kp | hand z | max force |
|---:|---:|---:|
| 200 | 0.399 | 64.8 |
| 500 | 0.376 | 151.0 |
| 1000 | 0.345 | 271.2 |
| 2000 | 0.306 | 481.7 |
| 5000 | 0.251 | 1103.4 |
| 10000 | 0.227 | 1849.8 |

After the base/link collision fix and `kp=1000`:

- no reflex: max force ~185, max audio ~25.7;
- force reflex: max force ~194, max audio ~11.0, object remained near its
  initial position.

So **lowering gains reduces the force scale, but the current position servo and
bang-bang force reflex still do not give a clean force-limiting result**.

Recommended next parameter changes:

- move to **torque motors + PD + gravity compensation** instead of a stiff
  position servo;
- start with joint effort gains around 50–150 Nm/rad and damping 5–15 Nm·s/rad,
  torque limits 20–40 Nm (tune by experiment);
- use a **proportional / impedance reflex** with a low-pass force signal,
  threshold ~10–30 N, hold time 5–10 control steps;
- control frequency 250–500 Hz (small dt, frame_skip 1–2) for contact tasks;
- tune contact softness (`solref`/`solimp`), object density/friction and sensor
  site placement;
- keep force/touch sensor noise and saturation in the loop.

The current arm testbed is useful for sensor/loop prototyping, but its contact
dynamics are not yet suitable for claiming physically meaningful force control.
