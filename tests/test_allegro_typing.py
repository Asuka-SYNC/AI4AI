import unittest

import numpy as np

from hjepa_lab.envs.allegro_typing import AllegroTypingWorld, LETTERS


class TestAllegroTyping(unittest.TestCase):
    def test_shapes(self):
        env = AllegroTypingWorld(image_size=64, target="A")
        self.assertEqual(env.action_dim, 36)
        self.assertEqual(env.observation_vector().shape, (98,))
        obs = env.observation()
        self.assertEqual(obs["vision"].shape, (2, 64, 64, 3))
        self.assertEqual(obs["qpos"].shape, (36,))
        self.assertEqual(obs["next_target"].shape, (26,))
        self.assertEqual(int(obs["next_target"].argmax()), 0)

    def test_step(self):
        env = AllegroTypingWorld(image_size=64, target="A")
        obs, reward, done, info = env.step(np.zeros(env.action_dim))
        self.assertFalse(done)
        self.assertEqual(info["typed"], "")
        self.assertEqual(info["target"], "A")

    def test_sequence_target(self):
        env = AllegroTypingWorld(image_size=64, target="HELLO")
        obs = env.reset(target="HELLO")
        self.assertEqual(int(obs["next_target"].argmax()), LETTERS.index("H"))
        env.typed_text = "HE"
        self.assertEqual(int(env.observation()["next_target"].argmax()), LETTERS.index("L"))


if __name__ == "__main__":
    unittest.main()
