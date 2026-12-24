import unittest

import numpy as np

from hjepa_lab.envs.mujoco_arm import MujocoArmWorld


class TestMujocoArm(unittest.TestCase):
    def test_sensor_shapes(self):
        env = MujocoArmWorld(seed=0)
        obs = env.observation()
        self.assertEqual(obs["vision"].shape, (2, 64, 64, 3))
        self.assertEqual(obs["audio"].shape, (16,))
        self.assertEqual(obs["gravity"].shape, (3,))
        self.assertEqual(env.observation_vector().shape, (env.obs_dim,))
        self.assertEqual(obs["force"].shape, (3,))

    def test_step(self):
        env = MujocoArmWorld(seed=0)
        obs, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        self.assertIn("force_norm", info)
        self.assertEqual(obs["vision"].shape, (2, 64, 64, 3))


if __name__ == "__main__":
    unittest.main()
