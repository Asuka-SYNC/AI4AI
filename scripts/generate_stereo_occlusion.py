#!/usr/bin/env python
"""Generate a small stereo occlusion dataset in MuJoCo.

A red sphere moves through a 3-D scene and passes behind a vertical occluder.
Two cameras with a fixed baseline render the scene.  Labels are the object's
3-D position and a visibility flag derived from rendered red pixels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import os
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402


XML = """
<mujoco model="stereo_occlusion">
 <compiler angle="degree"/>
 <option timestep="0.002" gravity="0 0 -9.81"/>
 <worldbody>
  <light pos="0 0 3" dir="0 0 -1"/>
  <geom name="floor" type="plane" size="3 3 .1" rgba=".22 .30 .24 1"/>
  <body name="lookat" pos="0 0 .35">
    <geom type="sphere" size=".001" rgba="0 0 0 0" contype="0" conaffinity="0"/>
  </body>
  <camera name="left" pos="-.08 -2.2 1.35" mode="targetbody" target="lookat"/>
  <camera name="right" pos=".08 -2.2 1.35" mode="targetbody" target="lookat"/>
  <body name="occluder" pos="0 -1.0 .55">
    <geom type="box" size=".12 .04 .55" rgba=".35 .35 .38 1"/>
  </body>
  <body name="object" pos="0 0 .35">
    <freejoint/>
    <geom type="sphere" size=".11" rgba=".95 .15 .20 1"/>
  </body>
 </worldbody>
</mujoco>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/data/stereo_occlusion.npz")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    jid = int(model.body_jntadr[obj_bid])
    qadr = int(model.jnt_qposadr[jid])
    renderer = mujoco.Renderer(model, height=args.image_size, width=args.image_size)

    all_pixels, all_pos, all_vis = [], [], []
    for ep in range(args.episodes):
        direction = 1.0 if rng.random() < 0.5 else -1.0
        start = -0.65 * direction
        y_amp = float(rng.uniform(0.12, 0.20))
        y_phase = float(rng.uniform(0, 2 * np.pi))
        x_amp = float(rng.uniform(0.55, 0.7))
        pixels = np.empty((args.frames, 2, args.image_size, args.image_size, 3), dtype=np.uint8)
        positions = np.empty((args.frames, 3), dtype=np.float32)
        visible = np.empty(args.frames, dtype=bool)
        for t in range(args.frames):
            u = t / max(1, args.frames - 1)
            x = direction * (-x_amp + 2 * x_amp * u)
            y = y_amp * np.sin(y_phase + 2 * np.pi * u)
            pos = np.array([x, y, 0.35], dtype=np.float32)
            data.qpos[qadr : qadr + 7] = [pos[0], pos[1], pos[2], 1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(model, data)
            for view, cam in enumerate(("left", "right")):
                renderer.update_scene(data, camera=cam)
                pixels[t, view] = renderer.render()
            red = (pixels[t, :, :, :, 0] > 180) & (pixels[t, :, :, :, 1] < 80) & (pixels[t, :, :, :, 2] < 80)
            visible[t] = bool(red.sum() >= 3)
            positions[t] = pos
        all_pixels.append(pixels)
        all_pos.append(positions)
        all_vis.append(visible)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        pixels=np.stack(all_pixels, axis=0),
        positions=np.stack(all_pos, axis=0),
        visible=np.stack(all_vis, axis=0),
    )
    print(f"saved {out}: pixels={np.stack(all_pixels).shape} visible={np.mean(all_vis):.3f}")


if __name__ == "__main__":
    main()
