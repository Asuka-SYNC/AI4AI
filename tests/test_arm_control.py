import unittest
import numpy as np

from hjepa_lab.control import FastReflex, SlowWorkspace


class TestArmControl(unittest.TestCase):
    def test_reflex_force_threshold(self):
        r = FastReflex(force_threshold=10.0, hold_steps=2)
        self.assertTrue(np.allclose(r.act(0.0), [0.6, 0.0]))
        self.assertTrue(np.allclose(r.act(20.0), [0.0, 0.0]))
        self.assertTrue(np.allclose(r.act(0.0), [0.0, 0.0]))  # held
        self.assertTrue(np.allclose(r.act(0.0), [0.6, 0.0]))

    def test_slow_schedule(self):
        s = SlowWorkspace()
        self.assertTrue(np.allclose(s.step(0), [0.6, 0.0]))
        self.assertTrue(np.allclose(s.step(80), [0.0, 0.0]))
        self.assertTrue(np.allclose(s.step(160), [0.6, 0.0]))


if __name__ == "__main__":
    unittest.main()
