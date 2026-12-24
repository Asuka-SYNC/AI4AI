import unittest

import numpy as np

from hjepa_lab.envs.eco_world import EcoWorld, EcoWorldConfig
from hjepa_lab.models.eco_policy import EcoPolicy


class TestEcoWorld(unittest.TestCase):
    def test_reset_shapes(self):
        w = EcoWorld(EcoWorldConfig(image_size=32), seed=0)
        img = w.render()
        self.assertEqual(img.shape, (32, 32, 3))
        self.assertEqual(w.observation_vector().shape, (w.obs_dim,))
        _, _, _, info = w.step(np.zeros(3, dtype=np.float32), render_obs=False)
        self.assertIn("fitness", info)

    def test_stone_pickup_and_kill(self):
        w = EcoWorld(EcoWorldConfig(n_predators=2, n_stones=2), seed=0)
        w.agent[:] = np.array([0.5, 0.5], dtype=np.float32)
        w.facing[:] = np.array([1.0, 0.0], dtype=np.float32)
        w.stones[0] = np.array([0.5, 0.5], dtype=np.float32)
        w.stone_alive[0] = True
        w.holding = False
        w.predators[0] = np.array([0.7, 0.5], dtype=np.float32)
        w.predator_alive[0] = True
        w.step(np.array([0.0, 0.0, 1.0], dtype=np.float32), render_obs=False)
        self.assertTrue(w.holding)
        w.step(np.array([1.0, 0.0, 1.0], dtype=np.float32), render_obs=False)
        for _ in range(20):
            w.step(np.zeros(3, dtype=np.float32), render_obs=False)
        self.assertFalse(bool(w.predator_alive[0]))
        self.assertGreaterEqual(w.kills, 1)

    def test_food_and_predator_contact(self):
        w = EcoWorld(EcoWorldConfig(n_predators=2, n_food=4), seed=0)
        w.agent[:] = np.array([0.5, 0.5], dtype=np.float32)
        w.foods[0] = np.array([0.5, 0.5], dtype=np.float32)
        w.food_alive[0] = True
        before = w.energy
        w.step(np.zeros(3, dtype=np.float32), render_obs=False)
        self.assertEqual(w.food_eaten, 1)
        self.assertGreater(w.energy, before)
        # force contact with a predator
        w.predators[0] = w.agent.copy()
        w.predator_alive[0] = True
        health = w.health
        w.step(np.zeros(3, dtype=np.float32), render_obs=False)
        self.assertLess(w.health, health)


    def test_observe_events_ablation(self):
        for observe in (True, False):
            w = EcoWorld(EcoWorldConfig(n_predators=1, n_stones=1, n_food=0, observe_events=observe, fixed_kill_layout=True), seed=0)
            w.step(np.array([0.0, 0.0, 1.0], dtype=np.float32), render_obs=False)
            w.step(np.array([0.0, 0.0, 1.0], dtype=np.float32), render_obs=False)
            self.assertEqual(len(w.projectiles), 1)
            obs = w.observation_vector()
            self.assertEqual(obs.shape, (w.obs_dim,))
            if observe:
                # after the last action (throw), the projectile block should be non-zero
                self.assertGreater(float(np.abs(obs[-16:]).sum()), 0.0)
            else:
                self.assertTrue(np.allclose(obs[-16:], 0.0))
    def test_policy_roundtrip(self):
        p = EcoPolicy(45, rng=np.random.default_rng(0))
        q = EcoPolicy(45)
        q.set_flat(p.flat())
        obs = np.random.randn(45).astype(np.float32)
        self.assertTrue(np.allclose(p.forward(obs), q.forward(obs)))
        self.assertEqual(p.forward(obs).shape, (3,))


if __name__ == "__main__":
    unittest.main()
