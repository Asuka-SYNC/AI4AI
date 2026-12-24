import unittest

import numpy as np
import torch

from hjepa_lab.envs.coop_multi import CoopMultiConfig, CoopMultiWorld
from hjepa_lab.models.coop_comm_policy import CoopCommPolicy
from hjepa_lab.models.coop_comm_actor import CoopCommActor
from hjepa_lab.models.growth import expand_policy_genome


class TestCoopMulti(unittest.TestCase):
    def test_observation_shapes(self):
        w = CoopMultiWorld(CoopMultiConfig(), seed=0)
        obs = w.observation()
        self.assertEqual(obs.shape, (2, w.obs_dim))
        self.assertEqual(obs.shape[1], 3 * 7 * 5 + 2 + 2 + 12)

    def test_hand_coded_target_left(self):
        w = CoopMultiWorld(CoopMultiConfig(), seed=0)
        w.target_side = 0
        w.foods[:] = False
        w.foods[2, 1] = True
        # both push west (action 7)
        w.step(np.array([7, 7]), messages=np.zeros((2, 12)))
        self.assertEqual(int(w.stone_moves), 1)
        self.assertEqual(int(w.correct_pushes), 1)
        # move agent 0 to stone/platform; agent1 waits
        for a in (3, 2, 3):
            w.step(np.array([a, 8]), messages=np.zeros((2, 12)))
            if w.done:
                break
        self.assertTrue(w.success)


    def test_torch_actor_shapes(self):
        actor = CoopCommActor(121, hidden_dim=32, n_layers=1)
        obs = torch.randn(4, 121)
        logits, msgs = actor(obs)
        self.assertEqual(tuple(logits.shape), (4, 9))
        self.assertEqual(tuple(msgs.shape), (4, 12))
        self.assertTrue(torch.all(msgs >= -1) and torch.all(msgs <= 1))

    def test_function_preserving_expansion(self):
        old = CoopCommPolicy(121, hidden_dim=32, n_layers=2, rng=np.random.default_rng(0))
        genome = old.flat()
        expanded = expand_policy_genome(genome, 121, 9, 12, 2, 32, 128)
        new = CoopCommPolicy(121, hidden_dim=128, n_layers=2)
        new.set_flat(expanded)
        obs = np.random.randn(121).astype(np.float32)
        self.assertTrue(np.allclose(old._raw(obs), new._raw(obs), atol=1e-5))
    def test_policy_roundtrip(self):
        p = CoopCommPolicy(121, hidden_dim=32, n_layers=1, rng=np.random.default_rng(0))
        q = CoopCommPolicy(121, hidden_dim=32, n_layers=1)
        q.set_flat(p.flat())
        obs = np.random.randn(121).astype(np.float32)
        a1, m1 = p.act(obs)
        a2, m2 = q.act(obs)
        self.assertEqual(a1, a2)
        self.assertTrue(np.allclose(m1, m2))
        self.assertEqual(m1.shape, (12,))


if __name__ == "__main__":
    unittest.main()
