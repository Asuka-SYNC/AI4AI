import unittest

import torch

from hjepa_lab.config import load_config
from hjepa_lab.models.factory import build_gate, build_hierarchy, build_jepa, build_policy, build_token_controller
from hjepa_lab.models.policy import PolicyEnsemble
from hjepa_lab.models.token_controller import LatentVQ
from hjepa_lab.eval.planning import plan_level1, plan_level2


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config("configs/smoke_reach.yaml")
        cls.B, cls.T = 2, 5
        cls.obs = torch.rand(cls.B, cls.T, 3, 48, 48)
        cls.states = torch.rand(cls.B, cls.T, 10)
        cls.proprio = cls.states[..., 6:10]
        cls.actions = torch.randn(cls.B, cls.T - 1, 2)

    def test_jepa_and_idm(self):
        m = build_jepa(self.cfg, action_dim=2, image_size=48, use_actions=True)
        out = m(self.obs, self.actions, self.states, self.proprio)
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()
        midm = build_jepa(self.cfg, action_dim=2, image_size=48, use_actions=True, with_idm=True)
        mask = torch.rand(self.B, self.T - 1) < 0.2
        out2 = midm(self.obs, self.actions, mask, self.states, self.proprio)
        self.assertTrue(torch.isfinite(out2["loss"]))

    def test_hierarchy_and_planner(self):
        h = build_hierarchy(self.cfg, action_dim=2, image_size=48)
        T2 = 9
        obs = torch.rand(self.B, T2, 3, 48, 48)
        states = torch.rand(self.B, T2, 10)
        proprio = states[..., 6:10]
        actions = torch.randn(self.B, T2 - 1, 2)
        out = h(obs, actions, states, proprio)
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()
        z1 = torch.randn(1, 1, 128)
        z2 = torch.randn(1, 1, 128)
        goal2 = torch.randn(1, 128)
        top = plan_level2(h, z2, goal2, horizon=1, samples=4, iters=1, topk=2)
        self.assertEqual(top["actions"].shape[-1], 2)
        low = plan_level1(h, z1, top["predicted_z2"][0], horizon=4, samples=4, iters=1, topk=2)
        self.assertEqual(low["actions"].shape, (4, 2))

    def test_policy_token_gate(self):
        pol = build_policy(self.cfg, current_dim=128, goal_dim=128, action_dim=2, horizon=4)
        y = pol(torch.randn(3, 128), torch.randn(3, 128))
        self.assertEqual(y.shape, (3, 4, 2))
        ens = PolicyEnsemble([pol, build_policy(self.cfg, current_dim=128, goal_dim=128, action_dim=2, horizon=4)])
        mean, std = ens(torch.randn(3, 128), torch.randn(3, 128))
        self.assertEqual(mean.shape, (3, 4, 2))
        self.assertEqual(std.shape, (3, 4, 2))
        vq = LatentVQ(128, 4, 64)
        out = vq(torch.randn(5, 128))
        self.assertEqual(out["tokens"].shape, (5, 4))
        tc = build_token_controller(self.cfg, codebook_size=64, n_tokens=4)
        prompt = tc.make_prompt(out["tokens"][:3], out["tokens"][:3])
        logits = tc(prompt, torch.randint(0, 9, (3, 4)))
        self.assertEqual(logits.shape, (3, 4, 9))
        gate = build_gate(self.cfg, feature_dim=8)
        self.assertEqual(gate(torch.randn(3, 8)).shape, (3,))


if __name__ == "__main__":
    unittest.main()
