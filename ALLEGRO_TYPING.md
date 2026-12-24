# Allegro typing testbed

This is the first trainable typing environment for the two-hand camera task.

## Scene

- two simple 2-link SCARA arms, each carrying an Allegro Hand V3 (16 DOF each);
- 26 key labels arranged as a keyboard;
- a dynamic screen showing `TARGET` and `TYPED`;
- two cameras (`left`, `right`) looking at the hands, keyboard and screen;
- optional target string (`A`, `HELLO`, etc.).

The Allegro assets are vendored under `assets/wonik_allegro/` (BSD-2-Clause;
see its LICENSE).  The environment uses MuJoCo 4.2 with the Menagerie hand
assets.

## Interface

```python
from hjepa_lab.envs.allegro_typing import AllegroTypingWorld
env = AllegroTypingWorld(target="A")
obs = env.reset()
obs, reward, done, info = env.step(action)
```

- action dim: **36**
  - 4 arm joint targets;
  - 32 finger joint targets (2 × Allegro Hand);
- observation:
  - `vision`: 2 × H × W × 3;
  - `qpos` / `qvel`: 36 each;
  - `next_target`: 26-dim one-hot for the next required letter;
  - `target` / `typed`: text strings.
- `step` returns reward `len(typed)` when the typed prefix is correct;
- the screen texture is updated when the typed prefix changes;
- key presses are detected by fingertip–key contact forces.

## Current scope

This commit is the **testbed**, not a trained policy.  The next training step is
a single-key baseline with a 20–50M vision-motor policy, then a parameter ladder
and growing-expert comparison.  The keyboard key labels are present as textures;
at 64×64 the letters may be hard to read, so training should use at least
128×128 or a closer camera.
