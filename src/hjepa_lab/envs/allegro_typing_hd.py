"""HD two-ALOHA-arm / two-Allegro-hand typing testbed.

This replaces the abstract SCARA links with the MuJoCo Menagerie ALOHA dual-arm
robot, attaches two Allegro Hands, and adds four camera views (front, top,
left, right).  The first task is still single-character typing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ASSET_DIR = Path(__file__).resolve().parents[3] / "assets"
ALLEGRO_DIR = ASSET_DIR / "wonik_allegro"
ALOHA_DIR = ASSET_DIR / "aloha"
TYPING_DIR = ASSET_DIR / "typing"


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        Path("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ):
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


class AllegroTypingHDWorld:
    action_dim = 12 + 32  # 6 arm joints x 2 + 16 finger joints x 2
    obs_dim = 2 * 44 + 26

    # MuJoCo free-camera viewpoints (lookat, distance, azimuth, elevation).
    views = [
        ("front", [0.0, 0.0, 0.33], 1.18, 90.0, -14.0),
        ("top", [0.0, 0.0, 0.34], 1.28, 90.0, -87.0),
        ("left", [0.0, 0.0, 0.34], 1.12, 45.0, -20.0),
        ("right", [0.0, 0.0, 0.34], 1.12, 135.0, -20.0),
        ("keyboard", [0.0, 0.0, 0.32], 0.62, 90.0, -42.0),
    ]

    def __init__(
        self,
        image_size: int = 256,
        frame_skip: int = 4,
        target: str = "A",
        seed: int = 0,
        hand_kp: float = 30.0,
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
        self.renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        # Stiffen the finger position servos.
        for act_id in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_id) or ""
            if name.startswith(("left_hand_", "right_hand_")):
                self.model.actuator_gainprm[act_id, 0] = hand_kp
                self.model.actuator_biasprm[act_id, 1] = -hand_kp
                self.model.actuator_biasprm[act_id, 2] = -1.0
        self.key_geoms = {f"key_{ch}": ch for ch in list(LETTERS) + ["DEL"]}
        for ch in list(LETTERS) + ["DEL"]:
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{ch}") < 0:
                raise RuntimeError(f"missing key_{ch}")
        self.screen_texture = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXTURE, "screen_tex")
        self.screen_size = (
            int(self.model.tex_width[self.screen_texture]),
            int(self.model.tex_height[self.screen_texture]),
        )
        self.hand_tip_body_ids = {
            i for i in range(self.model.nbody)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) or "").endswith("_tip")
        }
        self.reset(target=target, seed=seed)

    # ------------------------------------------------------------------
    def _build_spec(self) -> mujoco.MjSpec:
        spec = mujoco.MjSpec.from_file(str(ALOHA_DIR / "aloha.xml"))

        # Remove the two stock grippers and their actuators; keep the gripper
        # sites, which become wrist mounts for the Allegro hands.
        for side in ("left", "right"):
            for suffix in ("gripper_base", "left_finger_link", "right_finger_link"):
                body = spec.body(f"{side}/{suffix}")
                if body is not None:
                    spec.delete(body)
            for actuator in list(spec.actuators):
                if actuator.name == f"{side}/gripper":
                    spec.delete(actuator)

        for side in ("left", "right"):
            site = spec.site(f"{side}/gripper")
            # Make the hand's local +x (finger direction) point down.
            site.quat = [0.7071068, 0.0, 0.7071068, 0.0]
            hand = mujoco.MjSpec.from_file(str(ALLEGRO_DIR / f"{side}_hand.xml"))
            spec.attach(hand, site=site, prefix=f"{side}_hand_")

        # Assets.
        def add_tex_mat(tex_name: str, mat_name: str, path: Path, role: int = 1) -> None:
            spec.add_texture(
                name=tex_name, type=mujoco.mjtTexture.mjTEXTURE_2D,
                file=str(path), width=64, height=64,
            )
            textures = [""] * 10
            textures[role] = tex_name
            spec.add_material(name=mat_name, textures=textures)

        for ch in list(LETTERS) + ["DEL"]:
            add_tex_mat(f"key_tex_{ch}", f"key_mat_{ch}", TYPING_DIR / "letters" / f"{ch}.png")
        # The screen has a wider texture.
        spec.add_texture(
            name="screen_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str(TYPING_DIR / "screen_initial.png"), width=256, height=96,
        )
        textures = [""] * 10
        textures[1] = "screen_tex"
        spec.add_material(name="screen_mat", textures=textures)
        spec.add_mesh(name="keycap", file=str(TYPING_DIR / "keycap.stl"))
        spec.add_material(name="keycap_mat", rgba=[0.92, 0.92, 0.88, 1.0],
                          specular=0.35, shininess=0.6)
        spec.add_texture(
            name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            width=128, height=128, rgb1=[0.13, 0.17, 0.18], rgb2=[0.17, 0.22, 0.22],
        )
        textures = [""] * 10
        textures[1] = "floor_tex"
        spec.add_material(name="floor_mat", textures=textures, texrepeat=[3.0, 3.0])
        spec.add_texture(
            name="sky_tex", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
            width=512, height=512, rgb1=[0.25, 0.32, 0.38], rgb2=[0.08, 0.10, 0.13],
        )

        # Viewing and rendering quality.
        spec.visual.global_.offwidth = 1024
        spec.visual.global_.offheight = 1024
        spec.visual.headlight.ambient = [0.50, 0.50, 0.50]
        spec.visual.headlight.diffuse = [0.60, 0.60, 0.60]

        # Floor, table, keyboard and screen.
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                                size=[2.0, 2.0, 0.1], material="floor_mat")
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[0.0, 0.0, 0.15], size=[0.50, 0.50, 0.15],
                                rgba=[0.25, 0.22, 0.2, 1.0], contype=0, conaffinity=0)
        spec.worldbody.add_geom(name="keyboard_base", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[0.0, 0.0, 0.303], size=[0.19, 0.20, 0.015],
                                rgba=[0.12, 0.14, 0.16, 1.0], contype=0, conaffinity=0)
        rows = [("ABCDEFGHI", -0.04), ("JKLMNOPQR", 0.0), ("STUVWXYZ", 0.04)]
        for letters, x in rows:
            ys = np.linspace(-0.16, 0.16, len(letters))
            for ch, y in zip(letters, ys):
                spec.worldbody.add_geom(
                    name=f"key_{ch}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="keycap",
                    pos=[x, y, 0.318], material="keycap_mat", friction=[1.0, 0.1, 0.1],
                )
                spec.worldbody.add_geom(
                    name=f"label_{ch}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[x, y, 0.3264], size=[0.0145, 0.0145, 0.00035],
                    material=f"key_mat_{ch}", contype=0, conaffinity=0,
                )
        # Delete/backspace key at the right of the bottom row.
        spec.worldbody.add_geom(
            name="key_DEL", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="keycap",
            pos=[0.04, 0.16, 0.318], material="keycap_mat", friction=[1.0, 0.1, 0.1],
        )
        spec.worldbody.add_geom(
            name="label_DEL", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.04, 0.16, 0.3264], size=[0.0145, 0.0145, 0.00035],
            material="key_mat_DEL", contype=0, conaffinity=0,
        )
        spec.worldbody.add_geom(name="screen", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[0.0, 0.60, 0.48], size=[0.34, 0.008, 0.10],
                                material="screen_mat", contype=0, conaffinity=0)

        spec.worldbody.add_light(pos=[0.0, -1.0, 2.0], dir=[0, 0, -1],
                                 diffuse=[0.8, 0.8, 0.8], castshadow=1)
        spec.worldbody.add_light(pos=[0.8, -0.5, 1.3], dir=[-0.4, 0.2, -1],
                                 diffuse=[0.4, 0.4, 0.4], castshadow=1)
        spec.worldbody.add_light(pos=[-0.8, -0.5, 1.3], dir=[0.4, 0.2, -1],
                                 diffuse=[0.35, 0.35, 0.35], castshadow=1)
        return spec

    # ------------------------------------------------------------------
    def _screen_image(self) -> Image.Image:
        w, h = self.screen_size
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
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._update_screen()
        return self.observation()

    # ------------------------------------------------------------------
    def _apply_key(self, ch: str) -> None:
        if ch == "DEL":
            if self.typed_text:
                self.typed_text = self.typed_text[:-1]
        elif self.target_text.startswith(self.typed_text + ch):
            self.typed_text += ch

    def _contacts_pressed(self) -> None:
        force = np.zeros(6, dtype=np.float64)
        active: set[str] = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            n1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or ""
            n2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or ""
            key_name = n1 if n1 in self.key_geoms else (n2 if n2 in self.key_geoms else "")
            if not key_name:
                continue
            other_geom = int(c.geom2 if key_name == n1 else c.geom1)
            other_body = int(self.model.geom_bodyid[other_geom])
            if other_body not in self.hand_tip_body_ids:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force)
            if abs(float(force[0])) < 0.05:
                continue
            active.add(key_name)
        for key in active:
            if key not in self._key_holding:
                ch = self.key_geoms[key]
                self._apply_key(ch)
        self._key_holding = active

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape[0] != self.action_dim:
            raise ValueError(f"expected action dim {self.action_dim}, got {action.shape}")
        self.data.ctrl[:] = np.clip(action, self.model.actuator_ctrlrange[:, 0],
                                    self.model.actuator_ctrlrange[:, 1])
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._contacts_pressed()
        self._update_screen()
        done = self.typed_text == self.target_text and bool(self.target_text)
        reward = float(len(self.typed_text)) if self.typed_text else 0.0
        info = {
            "target": self.target_text,
            "typed": self.typed_text,
            "correct_prefix": self.target_text.startswith(self.typed_text),
            "ncon": int(self.data.ncon),
        }
        return self.observation(), reward, done, info

    # ------------------------------------------------------------------
    def _render_view(self, view) -> np.ndarray:
        _, lookat, distance, azimuth, elevation = view
        camera = mujoco.MjvCamera()
        camera.lookat[:] = lookat
        camera.distance = distance
        camera.azimuth = azimuth
        camera.elevation = elevation
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    def observation(self) -> Dict[str, Any]:
        qpos = self.data.qpos.astype(np.float32).copy()
        qvel = self.data.qvel.astype(np.float32).copy()
        next_char = ""
        if self.target_text.startswith(self.typed_text) and len(self.typed_text) < len(self.target_text):
            next_char = self.target_text[len(self.typed_text)]
        onehot = np.zeros(len(LETTERS), dtype=np.float32)
        if next_char:
            onehot[LETTERS.index(next_char)] = 1.0
        vision = np.stack([self._render_view(v) for v in self.views], axis=0).astype(np.uint8)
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
        return np.concatenate([o["qpos"], o["qvel"], o["next_target"]]).astype(np.float32)

    def render(self) -> np.ndarray:
        return self.observation()["vision"]

    def close(self) -> None:
        self.renderer.close()
