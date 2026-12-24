import unittest
import numpy as np

from hjepa_lab.envs.push_world import PushWorld, PushWorldConfig


class TestPushWorld(unittest.TestCase):
    def test_reset_render_step(self):
        env = PushWorld(PushWorldConfig(image_size=48, max_steps=20, task="reach"), seed=3)
        obs, info = env.reset(seed=3)
        self.assertEqual(obs.shape, (48, 48, 3))
        self.assertEqual(obs.dtype, np.uint8)
        self.assertGreaterEqual(int(obs.min()), 0)
        self.assertLessEqual(int(obs.max()), 255)
        self.assertLess(int(obs.min()), int(obs.max()))
        for _ in range(5):
            obs, reward, terminated, truncated, info = env.step(np.array([0.1, -0.2], dtype=np.float32))
            self.assertEqual(obs.shape, (48, 48, 3))
            self.assertTrue(np.isfinite(reward))
            if terminated or truncated:
                break
        self.assertIn("success", info)

    def test_set_state_and_expert(self):
        env = PushWorld(PushWorldConfig(image_size=32, max_steps=40, task="reach"), seed=7)
        env.reset(seed=7)
        state = env.state()
        obs, info = env.set_state(state)
        self.assertEqual(obs.shape, (32, 32, 3))
        for _ in range(40):
            a = env.expert_action(noise=0.0, rng=np.random.default_rng(0))
            _, _, terminated, truncated, info = env.step(a)
            if terminated or truncated:
                break
        self.assertTrue(env.success or env.step_count >= 40)


if __name__ == "__main__":
    unittest.main()
