import unittest

import numpy as np

from hjepa_lab.envs.coop_grid import CoopGridConfig, CoopGridWorld
from hjepa_lab.models.coop_policy import CoopPolicy


class TestCoopGrid(unittest.TestCase):
    def test_observation_and_scene(self):
        w = CoopGridWorld(CoopGridConfig(), seed=0)
        obs = w.observation()
        self.assertEqual(obs.shape, (w.obs_dim,))
        self.assertEqual(obs.shape[0], 3 * 6 * 6)
        self.assertEqual(int(w.heights[3, 2]), 1)
        self.assertEqual(int(w.heights[3, 4]), 2)

    def test_hand_coded_push_and_climb(self):
        w = CoopGridWorld(CoopGridConfig(), seed=0)
        # push the height-1 stone from (2,3) to (3,3)
        w.step(5)
        self.assertEqual(int(w.heights[3, 3]), 1)
        # walk to the stone, climb it, climb the platform and eat food
        for a in (1, 1, 1):
            w.step(a)
        self.assertTrue(w.done)
        self.assertEqual(int(w.foods.sum()), 0)
        self.assertGreaterEqual(w.max_height, 2)

    def test_policy_roundtrip(self):
        p = CoopPolicy(108, hidden_dim=32, n_layers=1, rng=np.random.default_rng(0))
        q = CoopPolicy(108, hidden_dim=32, n_layers=1)
        q.set_flat(p.flat())
        obs = np.random.randn(108).astype(np.float32)
        self.assertTrue(np.allclose(p.logits(obs), q.logits(obs)))
        self.assertEqual(p.act(obs), q.act(obs))


if __name__ == "__main__":
    unittest.main()
