#!/usr/bin/env python
"""Small side-by-side probe of MuJoCo and PyBullet.

Builds an equivalent tiny 3-D room with a movable box and a free sphere, runs
physics, queries contacts, renders one camera frame and reports rough timing.
This is a feasibility/resource probe, not the final embodied world.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

# MuJoCo needs an offscreen backend on a headless host.
os.environ.setdefault("MUJOCO_GL", "egl")


def probe_mujoco(steps: int = 1000, size: int = 160):
    import mujoco
    xml = """
    <mujoco model="probe">
      <compiler angle="degree"/>
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <light pos="0 0 4" dir="0 0 -1"/>
        <camera name="fixed" pos="2.2 -2.8 2.4" mode="targetbody" target="stone"/>
        <geom name="floor" type="plane" size="2 2 .1" rgba=".28 .45 .30 1"/>
        <body name="stone" pos="0.2 0 0.10">
          <freejoint/>
          <geom type="box" size=".10 .10 .10" density="400" rgba=".62 .62 .62 1"/>
        </body>
        <body name="agent" pos="-0.35 0 0.22">
          <freejoint/>
          <geom type="sphere" size=".08" density="400" rgba=".20 .62 .95 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    agent_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "agent")
    # give the agent a forward push as an initial velocity
    jid = int(model.body_jntadr[agent_bid])
    dof = int(model.jnt_dofadr[jid])
    data.qvel[dof] = 1.2
    t0 = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(model, data)
    dt = time.perf_counter() - t0
    contacts = int(data.ncon)
    # find the stone body and report its displacement
    stone_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "stone")
    stone_pos = data.xpos[stone_bid].copy()
    # camera rendering
    rendered = False
    try:
        renderer = mujoco.Renderer(model, height=size, width=size)
        renderer.update_scene(data, camera="fixed")
        img = renderer.render()
        rendered = True
    except Exception as exc:  # noqa: BLE001
        img = None
        render_error = repr(exc)
    return {
        "steps": steps,
        "seconds": dt,
        "steps_per_sec": steps / max(dt, 1e-9),
        "contacts_last": contacts,
        "stone_position": stone_pos.tolist(),
        "rendered": rendered,
        "render_error": None if rendered else render_error,
        "image": img,
    }


def probe_pybullet(steps: int = 1000, size: int = 160):
    import pybullet as p
    cid = p.connect(p.DIRECT)
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1 / 500)
    plane_shape = p.createCollisionShape(p.GEOM_PLANE)
    plane = p.createMultiBody(0, plane_shape, basePosition=[0, 0, 0])
    # static-looking cosmetic ground color via a large thin box is unnecessary
    stone_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 0.1, 0.1])
    stone = p.createMultiBody(2.0, stone_shape, basePosition=[0.2, 0, 0.1])
    agent_shape = p.createCollisionShape(p.GEOM_SPHERE, radius=0.08)
    agent = p.createMultiBody(2.0, agent_shape, basePosition=[-0.35, 0, 0.22])
    p.resetBaseVelocity(agent, [1.2, 0, 0])
    t0 = time.perf_counter()
    for _ in range(steps):
        p.stepSimulation()
    dt = time.perf_counter() - t0
    contacts = p.getContactPoints(agent, stone)
    stone_pos = p.getBasePositionAndOrientation(stone)[0]
    view = p.computeViewMatrixFromYawPitchRoll([0, 0, 0.2], distance=2.0, yaw=45, pitch=-25, roll=0, upAxisIndex=2)
    proj = p.computeProjectionMatrixFOV(60, 1.0, 0.1, 10.0)
    rendered = True
    render_error = None
    img = None
    try:
        w, h, rgba, depth, mask = p.getCameraImage(size, size, view, proj, renderer=p.ER_TINY_RENDERER)
        img = np.reshape(rgba, (h, w, 4))[:, :, :3].astype(np.uint8)
    except Exception as exc:  # noqa: BLE001
        rendered = False
        render_error = repr(exc)
    p.disconnect(cid)
    return {
        "steps": steps,
        "seconds": dt,
        "steps_per_sec": steps / max(dt, 1e-9),
        "contacts_last": len(contacts),
        "stone_position": list(stone_pos),
        "rendered": rendered,
        "render_error": render_error,
        "image": img,
    }


def main() -> None:
    out = Path("artifacts/runs/sim_probe")
    out.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        plt = None
    results = {}
    for name, fn in (("mujoco", probe_mujoco), ("pybullet", probe_pybullet)):
        print(f"--- {name} ---")
        res = fn()
        img = res.pop("image", None)
        results[name] = res
        if img is not None:
            np.save(out / f"{name}_frame.npy", img)
            if plt is not None:
                fig, ax = plt.subplots(figsize=(3.2, 3.2))
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(f"{name} 3-D probe")
                fig.tight_layout()
                fig.savefig(out / f"{name}_frame.png", dpi=150)
                plt.close(fig)
        print(json.dumps({k: v for k, v in res.items() if k != "image"}, indent=2))
    with (out / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"done: {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
