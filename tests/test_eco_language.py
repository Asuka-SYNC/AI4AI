import unittest

import numpy as np

from hjepa_lab.envs.eco_language import GroundedInstructionKill


class TestEcoLanguage(unittest.TestCase):
    def test_observation_and_instruction_vector(self):
        task = GroundedInstructionKill(seed=0)
        obs0 = task.reset(instruction=0, seed=0)
        obs1 = task.reset(instruction=1, seed=0)
        self.assertEqual(obs0.shape, (task.obs_dim,))
        self.assertEqual(obs1.shape, (task.obs_dim,))
        self.assertTrue(np.allclose(obs0[-2:], [1.0, 0.0]))
        self.assertTrue(np.allclose(obs1[-2:], [0.0, 1.0]))

    def test_hand_coded_kill_red(self):
        task = GroundedInstructionKill(seed=0)
        task.reset(instruction=0, seed=0)
        task.step(np.array([0.0, 0.0, 1.0], dtype=np.float32))
        task.step(np.array([0.0, 0.0, 1.0], dtype=np.float32))
        info = None
        for _ in range(20):
            _, _, done, info = task.step(np.zeros(3, dtype=np.float32))
            if done:
                break
        self.assertTrue(info["target_dead"])
        self.assertEqual(info["instruction"], 0)


if __name__ == "__main__":
    unittest.main()
