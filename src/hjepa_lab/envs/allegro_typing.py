"""Two-Allegro-hand typing testbed.

The testbed contains two simple 2-link SCARA-style arms, each carrying an
Allegro Hand, a 26-key labelled keyboard, and a dynamic screen.  The camera
observations include both hands, the keyboard and the screen.  The first task is
single-character typing; multi-character curricula can use the same interface.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import os
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ASSET_DIR = Path(__file__).resolve().parents[3] / "assets"
ALLEGRO_DIR = ASSET_DIR / "wonik_allegro"
TYPING_DIR = ASSET_DIR / "typing"


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        Path("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ):
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


class AllegroTypingWorld:
    """Typing environment with two Allegro Hands and simple SCARA arms.

    Actions are joint position targets:
    ``[left_arm_j1, left_arm_j2, right_arm_j1, right_arm_j2, *hand_joints]``
    where each hand contributes 16 finger targets.
    """

    action_dim = 4 + 2 * 16
    obs_dim = 2 * (2 + 2 + 16 * 2) + 26  # qpos/qvel + next-char one-hot (approx below)

    def __init__(
        self,
        image_size: int = 128,
        frame_skip: int = 4,
        target: str = "A",
        seed: int = 0,
    ) -> None:
        self.image_size = int(image_size)
        self.frame_skip = int(frame_skip)
        self.rng = np.random.default_rng(seed)
        self.target_text = target
        self.typed_text = ""
        self._key_holding: set[str] = set()
        spec = self._build_spec()
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        # Slightly stiffen the Allegro finger position servos; the vendored hand
        # XML uses kp=1, which is too soft for reliable key presses.
        for act_id in range(4, self.model.nu):
            self.model.actuator_gainprm[act_id, 0] = 30.0
            self.model.actuator_biasprm[act_id, 1] = -30.0
            self.model.actuator_biasprm[act_id, 2] = -1.0
        self.renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        self.key_geoms: Dict[str, str] = {}
        for ch in LETTERS:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{ch}")
            self.key_geoms[f"key_{ch}"] = ch
        self.screen_texture = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXTURE, "screen_tex")
        self._screen_size = (
            int(self.model.tex_width[self.screen_texture]),
            int(self.model.tex_height[self.screen_texture]),
        )
        self.arm_joints = ["left_j1", "left_j2", "right_j1", "right_j2"]
        self.hand_tip_body_ids = {
            i for i in range(self.model.nbody)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) or "").endswith("_tip")
        }
        self.reset(target=target, seed=seed)

    # ------------------------------------------------------------------
    def _build_spec(self) -> mujoco.MjSpec:
        assets = [f'<mesh name="keycap" file="{TYPING_DIR / "keycap.stl"}"/>']
        for ch in LETTERS:
            path = TYPING_DIR / "letters" / f"{ch}.png"
            assets.append(
                f'<texture name="key_tex_{ch}" type="2d" file="{path}" width="64" height="64"/>')
            assets.append(f'<material name="key_mat_{ch}" texture="key_tex_{ch}"/>')
        screen_path = TYPING_DIR / "screen_initial.png"
        assets.append(
            f'<texture name="screen_tex" type="2d" file="{screen_path}" width="256" height="96"/>')
        assets.append('<material name="screen_mat" texture="screen_tex"/>')
        assets.append('<material name="keycap_mat" rgba=".92 .92 .88 1" specular=".35" shininess=".6"/>')
        assets.append('<texture name="floor_tex" type="2d" builtin="checker" width="128" height="128" rgb1=".13 .17 .18" rgb2=".17 .22 .22"/>')
        assets.append('<material name="floor_mat" texture="floor_tex" texrepeat="3 3"/>')
        asset_xml = "\n".join(assets)

        keys = []
        keyboard_rows = [("ABCDEFGHI", 0.34), ("JKLMNOPQR", 0.38), ("STUVWXYZ", 0.42)]
        for letters, x in keyboard_rows:
            ys = np.linspace(-0.16, 0.16, len(letters))
            for ch, y in zip(letters, ys):
                keys.append(
                    f'<geom name="key_{ch}" type="mesh" mesh="keycap" pos="{x:.3f} {y:.3f} .2925" '
                    f'material="keycap_mat" friction="1 .1 .1"/>'
                )
                keys.append(
                    f'<geom name="label_{ch}" type="plane" pos="{x:.3f} {y:.3f} .3007" '
                    f'size=".0145 .0145 .001" material="key_mat_{ch}" contype="0" conaffinity="0"/>'
                )
        key_xml = "\n".join(keys)

        arms = []
        for side, y in (("left", -0.27), ("right", 0.27)):
            arms.append(f'<body name="{side}_base" pos="0 {y} .39">'
                        f'<geom type="box" size=".035 .035 .035" rgba=".22 .22 .25 1" contype="0" conaffinity="0"/>'
                        f'<body name="{side}_upper" pos="0 0 .02">'
                        f'<joint name="{side}_j1" type="hinge" axis="0 0 1" range="-1.6 1.6" damping=".2"/>'
                        f'<geom type="capsule" fromto="0 0 0 .28 0 0" size=".022" rgba=".70 .45 .25 1" contype="0" conaffinity="0"/>'
                        f'<body name="{side}_fore" pos=".28 0 0">'
                        f'<joint name="{side}_j2" type="hinge" axis="0 0 1" range="-1.8 1.8" damping=".2"/>'
                        f'<geom type="capsule" fromto="0 0 0 .24 0 0" size=".019" rgba=".78 .56 .30 1" contype="0" conaffinity="0"/>'
                        f'<body name="{side}_wrist" pos=".24 0 0">'
                        f'<geom type="sphere" size=".03" rgba=".20 .60 1 1" contype="0" conaffinity="0"/>'
                        f'<site name="{side}_mount" pos="0 0 0" quat="0.7071068 0 0.7071068 0"/>'
                        f'</body></body></body></body>')
        arm_xml = "\n".join(arms)

        xml = f"""
<mujoco model="allegro_typing">
  <compiler angle="radian" meshdir="{ALLEGRO_DIR / 'assets'}"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><global offwidth="640" offheight="640"/><headlight ambient=".45 .45 .45" diffuse=".55 .55 .55"/></visual>
  <asset>
    {asset_xml}
  </asset>
  <worldbody>
    <light pos="0 -1 2" dir="0 0 -1" diffuse=".8 .8 .8"/>
    <light pos=".5 -1 .7" dir="0 0 -1" diffuse=".5 .5 .5"/>
    <geom name="floor" type="plane" size="2 2 .1" material="floor_mat"/>
    <body name="look" pos=".35 .06 .32">
      <geom type="sphere" size=".001" contype="0" conaffinity="0"/>
    </body>
    <camera name="left" pos=".05 -0.65 .98" mode="targetbody" target="look"/>
    <camera name="right" pos=".17 -0.65 .98" mode="targetbody" target="look"/>
    {arm_xml}
    <body name="keyboard_base" pos=".38 0 .275">
      <geom type="box" size=".115 .185 .015" rgba=".14 .16 .18 1"/>
    </body>
    {key_xml}
    <body name="screen" pos=".38 .48 .48">
      <geom type="box" size=".27 .008 .10" material="screen_mat"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="left_j1" kp="5000" kv="50" ctrlrange="-1.8 1.8"/>
    <position joint="left_j2" kp="5000" kv="50" ctrlrange="-1.8 1.8"/>
    <position joint="right_j1" kp="5000" kv="50" ctrlrange="-1.8 1.8"/>
    <position joint="right_j2" kp="5000" kv="50" ctrlrange="-1.8 1.8"/>
  </actuator>
</mujoco>
"""
        spec = mujoco.MjSpec.from_string(xml)
        for side in ("left", "right"):
            hand = mujoco.MjSpec.from_file(str(ALLEGRO_DIR / f"{side}_hand.xml"))
            spec.attach(hand, site=f"{side}_mount", prefix=f"{side}_hand_")
        return spec

    # ------------------------------------------------------------------
    def _screen_image(self) -> Image.Image:
        w, h = self._screen_size
        img = Image.new("RGB", (w, h), (14, 17, 27))
        draw = ImageDraw.Draw(img)
        f = _font(27)
        draw.text((10, 7), f"TARGET: {self.target_text}", font=f, fill=(238, 238, 238))
        draw.text((10, 50), f"TYPED:  {self.typed_text}", font=f, fill=(120, 220, 160))
        return img

    def _update_screen(self) -> None:
        img = np.asarray(self._screen_image(), dtype=np.uint8).reshape(-1)
        adr = int(self.model.tex_adr[self.screen_texture])
        data = self.model.tex_data
        data[adr:adr + img.size] = img.astype(data.dtype)
        mujoco.mjr_uploadTexture(self.model, self.renderer._mjr_context, self.screen_texture)

    def reset(self, target: Optional[str] = None, seed: Optional[int] = None) -> Dict[str, Any]:
        if target is not None:
            self.target_text = target
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self.typed_text = ""
        self._key_holding = set()
        mujoco.mj_resetData(self.model, self.data)
        self.data.ctrl[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self._update_screen()
        return self.observation()

    # ------------------------------------------------------------------
    def _contacts_pressed(self) -> None:
        force = np.zeros(6, dtype=np.float64)
        active: set[str] = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            name1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or ""
            name2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or ""
            key_name = name1 if name1 in self.key_geoms else (name2 if name2 in self.key_geoms else "")
            if not key_name:
                continue
            other_geom = int(c.geom2 if key_name == name1 else c.geom1)
            other_body = int(self.model.geom_bodyid[other_geom])
            if other_body not in self.hand_tip_body_ids:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force)
            if abs(float(force[0])) < 0.05:
                continue
            active.add(key_name)
        for key in list(active):
            if key not in self._key_holding:
                ch = self.key_geoms[key]
                # only correct prefix keys advance the typed text
                if self.target_text.startswith(self.typed_text + ch):
                    self.typed_text += ch
        self._key_holding = active

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape[0] != self.action_dim:
            raise ValueError(f"expected action dim {self.action_dim}, got {action.shape}")
        lo = self.model.actuator_ctrlrange[:, 0]
        hi = self.model.actuator_ctrlrange[:, 1]
        self.data.ctrl[:] = np.clip(action, lo, hi)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._contacts_pressed()
        self._update_screen()
        done = self.typed_text == self.target_text and len(self.target_text) > 0
        reward = 0.0
        if self.typed_text and self.target_text.startswith(self.typed_text):
            reward = float(len(self.typed_text))
        info = {
            "target": self.target_text,
            "typed": self.typed_text,
            "correct_prefix": self.target_text.startswith(self.typed_text),
            "ncon": int(self.data.ncon),
            "done": done,
        }
        return self.observation(), reward, done, info

    # ------------------------------------------------------------------
    def observation(self) -> Dict[str, Any]:
        qpos = self.data.qpos.astype(np.float32).copy()
        qvel = self.data.qvel.astype(np.float32).copy()
        next_char = ""
        if self.target_text.startswith(self.typed_text) and len(self.typed_text) < len(self.target_text):
            next_char = self.target_text[len(self.typed_text)]
        onehot = np.zeros(len(LETTERS), dtype=np.float32)
        if next_char:
            onehot[LETTERS.index(next_char)] = 1.0
        images = []
        for cam in ("left", "right"):
            self.renderer.update_scene(self.data, camera=cam)
            images.append(self.renderer.render())
        vision = np.stack(images, axis=0).astype(np.uint8)
        return {
            "vision": vision,
            "qpos": qpos,
            "qvel": qvel,
            "next_target": onehot,
            "target": self.target_text,
            "typed": self.typed_text,
        }

    def observation_vector(self) -> np.ndarray:
        o = self.observation()
        return np.concatenate([
            o["qpos"], o["qvel"], o["next_target"]
        ]).astype(np.float32)

    def render(self) -> np.ndarray:
        images = []
        for cam in ("left", "right"):
            self.renderer.update_scene(self.data, camera=cam)
            images.append(self.renderer.render())
        return np.stack(images, axis=0).astype(np.uint8)

    def close(self) -> None:
        self.renderer.close()
