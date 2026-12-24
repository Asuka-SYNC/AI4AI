import unittest
import numpy as np

from hjepa_lab.data.collect import TrajectoryDataset


class TestDataset(unittest.TestCase):
    def test_sample_clip_and_policy_batch(self):
        ds = TrajectoryDataset("artifacts/data/reach_val.npz", success_only=True)
        self.assertGreater(len(ds), 0)
        clip = ds.sample_clip(4, 5, np.random.default_rng(0), success_only=True)
        self.assertEqual(clip["pixels"].shape, (4, 5, ds.image_size, ds.image_size, 3))
        self.assertEqual(clip["actions"].shape, (4, 4, ds.action_dim))
        self.assertEqual(clip["states"].shape, (4, 5, 10))
        batch = ds.sample_policy_batch(4, 4, np.random.default_rng(1), success_only=True)
        self.assertEqual(batch["current"].shape, (4, ds.image_size, ds.image_size, 3))
        self.assertEqual(batch["goal"].shape, (4, ds.image_size, ds.image_size, 3))
        self.assertEqual(batch["actions"].shape, (4, 4, ds.action_dim))
        self.assertEqual(batch["states"].shape, (4, 10))


if __name__ == "__main__":
    unittest.main()
