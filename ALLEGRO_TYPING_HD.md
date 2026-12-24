# HD typing testbed: ALOHA arms + Allegro hands

`src/hjepa_lab/envs/allegro_typing_hd.py` is the higher-fidelity successor to the
SCARA typing testbed.

## Scene

- two **ALOHA / ViperX** 6-DOF arms from MuJoCo Menagerie (the stock grippers
  are removed);
- two **Allegro Hand V3** hands mounted at the wrist sites (16 DOF each);
- a 27-key labelled keyboard (A–Z + DEL) with beveled keycaps; DEL removes the last correct prefix character;
- a dynamic target/typed screen;
- five camera views:
  - `front`
  - `top`
  - `left`
  - `right`
  - `keyboard` (close-up)
- HD rendering: 1024x1024 offscreen buffer, default observation 256x256,
  configurable up to 512x512 (see `image_size`).

The ALOHA assets are vendored in `assets/aloha/`; Allegro assets are in
`assets/wonik_allegro/`.  Both retain their upstream licenses.

## Interface

```python
from hjepa_lab.envs.allegro_typing_hd import AllegroTypingHDWorld
env = AllegroTypingHDWorld(image_size=256, target="A")
obs = env.reset()
obs, reward, done, info = env.step(action)
```

- action: 44 joint-position targets = 12 arm joints + 32 finger joints;
- obs: 5-view RGB, 44-D qpos, 44-D qvel, 26-D next-character one-hot;
- `typed` string and `target` string are also returned;
- key presses are detected from fingertip-key contacts;
- the screen texture updates dynamically.

## Relation to the previous baseline

The previous single-key BC baseline (`scripts/train_typing_bc.py`, 9/26 keys)
was trained on the old SCARA testbed, not on this ALOHA variant.  It should be
re-run after the new environment is wired into the training pipeline.

## Next steps

1. retrain the single-key baseline on the ALOHA arms;
2. add a scripted arm/finger expert and a closed-loop fast policy;
3. compare 5M/20M/50M parameter ladders;
4. then add sequential typing and capacity-growth experiments.
