import unittest

import numpy as np

from hjepa_lab.envs.allegro_typing_hd import AllegroTypingHDWorld, LETTERS


class TestAllegroTypingHD(unittest.TestCase):
    def test_shapes(self):
        env = AllegroTypingHDWorld(image_size=64, target="A")
        self.assertEqual(env.action_dim, 44)
        obs = env.observation()
        self.assertEqual(obs["vision"].shape, (5, 64, 64, 3))
        self.assertEqual(obs["qpos"].shape, (44,))
        self.assertEqual(obs["next_target"].shape, (26,))
        self.assertEqual(env.observation_vector().shape, (114,))

    def test_step(self):
        env = AllegroTypingHDWorld(image_size=64, target="A")
        obs, reward, done, info = env.step(np.zeros(env.action_dim))
        self.assertFalse(done)
        self.assertEqual(info["target"], "A")
        self.assertEqual(info["typed"], "")

    def test_backspace(self):
        env = AllegroTypingHDWorld(image_size=64, target="HELLO")
        env.typed_text = "HE"
        env._apply_key("DEL")
        self.assertEqual(env.typed_text, "H")
        env._apply_key("DEL")
        env._apply_key("DEL")
        self.assertEqual(env.typed_text, "")

    def test_del_key_exists(self):
        env = AllegroTypingHDWorld(image_size=64, target="A")
        self.assertIn("key_DEL", env.key_geoms)
        self.assertEqual(len(env.key_geoms), 27)

    def test_sequence_target(self):
        env = AllegroTypingHDWorld(image_size=64, target="HELLO")
        obs = env.reset(target="HELLO")
        self.assertEqual(int(obs["next_target"].argmax()), LETTERS.index("H"))


if __name__ == "__main__":
    unittest.main()
