import unittest
import torch

from hjepa_lab.models.stereo_jepa import StereoJEPA


class TestStereoJEPA(unittest.TestCase):
    def test_shapes(self):
        model = StereoJEPA(image_size=64, embed_dim=32, width=8, n_layers=1, n_heads=2, mono=False)
        obs = torch.rand(2, 5, 2, 3, 64, 64)
        out = model(obs)
        self.assertEqual(tuple(out["z"].shape), (2, 5, 32))
        self.assertEqual(tuple(out["pos_pred"].shape), (2, 5, 3))
        self.assertEqual(tuple(out["next_pred"].shape), (2, 4, 32))

    def test_mono_shapes(self):
        model = StereoJEPA(image_size=64, embed_dim=32, width=8, n_layers=1, n_heads=2, mono=True)
        out = model(torch.rand(1, 4, 2, 3, 64, 64))
        self.assertEqual(tuple(out["pos_pred"].shape), (1, 4, 3))


if __name__ == "__main__":
    unittest.main()
