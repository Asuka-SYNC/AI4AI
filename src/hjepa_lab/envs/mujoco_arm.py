"""MuJoCo robot-arm sensorimotor testbed.

This is the first P0/P1 scaffold, not yet the full fast/slow cognitive system:

* 2-link arm with joint-target position actuators;
* gravity + accelerometer/gyro on the hand;
* wrist force/touch sensors;
* two synchronized cameras;
* a synthetic 16-band contact-audio signal;
* a free object on a table (no food, no reward);
* action = two joint target angles (the low-level position servo is the fast
  reflex inside MuJoCo).

The environment mainly exposes a rich sensor interface: visual, proprioceptive,
force/touch, gravity/acceleration and auditory contact information.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

import os
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402


XML = """
<mujoco model="arm_testbed">
 <compiler angle="degree"/>
 <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
 <worldbody>
  <light pos="0 0 3" dir="0 0 -1"/>
  <geom name="floor" type="plane" size="2 2 .1" rgba=".22 .30 .24 1"/>
  <body name="lookat" pos=".30 0 .30">
    <geom type="sphere" size=".001" rgba="0 0 0 0" contype="0" conaffinity="0"/>
  </body>
  <camera name="left" pos="-.09 -2.0 1.25" mode="targetbody" target="lookat"/>
  <camera name="right" pos=".09 -2.0 1.25" mode="targetbody" target="lookat"/>
  <body name="base" pos="0 0 .40">
    <geom type="box" size=".07 .07 .04" rgba=".20 .20 .20 1"/>
    <body name="link1" pos="0 0 .04">
      <joint name="j1" type="hinge" axis="0 1 0" range="-150 150" damping=".25"/>
      <geom type="capsule" fromto="0 0 0 .27 0 0" size=".035" rgba=".70 .45 .25 1"/>
      <body name="link2" pos=".27 0 0">
        <joint name="j2" type="hinge" axis="0 1 0" range="-150 150" damping=".25"/>
        <geom type="capsule" fromto="0 0 0 .25 0 0" size=".030" rgba=".82 .60 .28 1"/>
        <body name="hand" pos=".25 0 0">
          <geom type="sphere" size=".050" mass=".20" rgba=".20 .60 1 1"/>
          <site name="tip" pos="0 0 0" size=".012" rgba="1 0 0 1"/>
        </body>
      </body>
    </body>
  </body>
  <body name="table" pos=".58 0 .09">
    <geom type="box" size=".18 .18 .09" rgba=".38 .34 .30 1"/>
  </body>
  <body name="object" pos=".55 0 .22">
    <freejoint/>
    <geom name="object_geom" type="sphere" size=".06" density="300" friction=".9 .1 .1" rgba=".92 .55 .18 1"/>
  </body>
 </worldbody>
 <actuator>
  <position joint="j1" kp="10000" kv="100" ctrlrange="-1.5 1.5"/>
  <position joint="j2" kp="10000" kv="100" ctrlrange="-1.5 1.5"/>
 </actuator>
 <sensor>
  <jointpos joint="j1"/><jointvel joint="j1"/>
  <jointpos joint="j2"/><jointvel joint="j2"/>
  <touch name="hand_touch" site="tip"/>
  <force name="hand_force" site="tip"/>
  <accelerometer name="hand_acc" site="tip"/>
  <gyro name="hand_gyro" site="tip"/>
 </sensor>
</mujoco>
"""


@dataclass
class MujocoArmConfig:
    image_size: int = 64
    frame_skip: int = 4
    audio_bands: int = 16
    max_substeps: int = 4


class MujocoArmWorld:
    """Sensor-rich arm testbed.  Actions are desired joint angles."""

    def __init__(self, cfg: Optional[MujocoArmConfig] = None, seed: int = 0):
        self.cfg = cfg or MujocoArmConfig()
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=self.cfg.image_size, width=self.cfg.image_size)
        self.audio = np.zeros(self.cfg.audio_bands, dtype=np.float32)
        self._sensor_ids = {}
        for name in ("hand_touch", "hand_force", "hand_acc", "hand_gyro"):
            self._sensor_ids[name] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        self._j1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j1")
        self._j2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j2")
        self._q1 = int(self.model.jnt_qposadr[self._j1])
        self._q2 = int(self.model.jnt_qposadr[self._j2])
        self._hand = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self._object = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._q1] = 0.0
        self.data.qpos[self._q2] = 0.0
        self.data.ctrl[:] = 0.0
        self.audio[:] = 0.0
        # settle arm/object a little
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        return self.observation()

    # ------------------------------------------------------------------
    def _sensor(self, name: str) -> np.ndarray:
        sid = self._sensor_ids[name]
        adr = int(self.model.sensor_adr[sid])
        dim = int(self.model.sensor_dim[sid])
        return self.data.sensordata[adr : adr + dim].copy()

    def _contact_audio(self) -> None:
        # Simple event-based contact sound: hand-object is a high band,
        # object-table is a middle band, arm/other contact a low band.
        names = {}
        for name in ("hand", "object", "table"):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            names[bid] = name
        new = np.zeros_like(self.audio)
        force = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            mujoco.mj_contactForce(self.model, self.data, i, force)
            mag = abs(float(force[0]))
            if mag <= 1e-6:
                continue
            c = self.data.contact[i]
            g1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or ""
            g2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or ""
            if "hand" in g1 or "hand" in g2:
                band = 10
            elif "object" in g1 or "object" in g2:
                band = 5
            else:
                band = 1
            new[band % len(new)] += np.log1p(mag)
        self.audio = np.clip(0.82 * self.audio + new, 0.0, 20.0).astype(np.float32)

    def observation(self) -> Dict[str, Any]:
        qpos = self.data.qpos[np.array([self._q1, self._q2])].astype(np.float32).copy()
        qvel_idx = [int(self.model.jnt_dofadr[self._j1]), int(self.model.jnt_dofadr[self._j2])]
        qvel = self.data.qvel[qvel_idx].astype(np.float32).copy()
        act_force = self.data.actuator_force.astype(np.float32).copy()
        touch = self._sensor("hand_touch").astype(np.float32)
        force = self._sensor("hand_force").astype(np.float32)
        acc = self._sensor("hand_acc").astype(np.float32)
        gyro = self._sensor("hand_gyro").astype(np.float32)
        gravity = np.asarray(self.model.opt.gravity, dtype=np.float32).copy()
        hand_pos = self.data.xpos[self._hand].astype(np.float32).copy()
        vision = self.render()
        return {
            "qpos": qpos,
            "qvel": qvel,
            "actuator_force": act_force,
            "touch": touch,
            "force": force,
            "acc": acc,
            "gyro": gyro,
            "gravity": gravity,
            "hand_pos": hand_pos,
            "audio": self.audio.copy(),
            "vision": vision,
        }

    def observation_vector(self) -> np.ndarray:
        o = self.observation()
        parts = [
            o["qpos"], o["qvel"], o["actuator_force"], o["touch"], o["force"],
            o["acc"], o["gyro"], o["gravity"], o["hand_pos"], o["audio"],
        ]
        return np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1) for p in parts], axis=0)

    @property
    def obs_dim(self) -> int:
        return 38

    def step(self, target: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        target = np.asarray(target, dtype=np.float32).reshape(2)
        self.data.ctrl[:] = np.clip(target, -1.5, 1.5)
        for _ in range(max(1, int(self.cfg.frame_skip))):
            mujoco.mj_step(self.model, self.data)
        self._contact_audio()
        return self.observation(), self.info()

    def info(self) -> Dict[str, Any]:
        return {
            "ncon": int(self.data.ncon),
            "touch": float(self._sensor("hand_touch")[0]),
            "force_norm": float(np.linalg.norm(self._sensor("hand_force"))),
            "audio_energy": float(np.linalg.norm(self.audio)),
            "hand_pos": self.data.xpos[self._hand].astype(float).tolist(),
            "object_pos": self.data.xpos[self._object].astype(float).tolist(),
        }

    def render(self) -> np.ndarray:
        imgs = []
        for cam in ("left", "right"):
            self.renderer.update_scene(self.data, camera=cam)
            imgs.append(self.renderer.render())
        return np.stack(imgs, axis=0).astype(np.uint8)
