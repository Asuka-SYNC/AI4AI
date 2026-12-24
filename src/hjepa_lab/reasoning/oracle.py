"""JEPA query interface for the reasoning layer.

The reasoning workspace does not run JEPA itself; it asks this object for
goal encodings, latent readouts and rollouts.  The world model remains a
separate module.
"""
from __future__ import annotations

import numpy as np
import torch

from hjepa_lab.models.hierarchy import HierarchicalJEPA
from hjepa_lab.utils.tensor import image_batch_to_nchw


class JEPAQuery:
    def __init__(self, world: HierarchicalJEPA, device: torch.device):
        self.world = world
        self.device = device
        self.world.to(device).eval()

    @torch.no_grad()
    def encode_goal(self, goal_obs: np.ndarray, proprio: torch.Tensor | None = None):
        if goal_obs.ndim == 3:
            goal_obs = goal_obs[None]
        x = image_batch_to_nchw(goal_obs, device=self.device).unsqueeze(1)
        if proprio is not None:
            proprio = proprio.to(self.device)
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
        z1 = self.world.level1.encode(x, proprio)[:, 0]
        z2 = self.world.level2.encode(z1)
        return z1, z2

    @torch.no_grad()
    def decode_goal(self, goal_value: torch.Tensor) -> torch.Tensor:
        value = goal_value.to(self.device).reshape(1, -1)
        return self.world.level2.state_probe(value)[0]

    @torch.no_grad()
    def verify_goal(self, goal_value: torch.Tensor, target: torch.Tensor) -> float:
        """Query JEPA: decode a goal latent and compare it with the instruction.

        This is a readout, not a planner.  It lets the workspace use the JEPA
        latent space to check whether a retrieved goal is consistent with the
        current instruction.
        """
        state = self.decode_goal(goal_value)
        tgt = torch.as_tensor(target, dtype=state.dtype, device=state.device).reshape(-1)[:2]
        err = torch.mean((state[4:6] - tgt) ** 2)
        return float(torch.exp(-err / 0.01).clamp(0.0, 1.0).cpu())

    @torch.no_grad()
    def score_candidates(self, goal_values: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        values = goal_values.to(self.device)
        return torch.tensor([self.verify_goal(v, target) for v in values], dtype=torch.float32, device=self.device)


    @torch.no_grad()
    def score_action_candidates(
        self,
        z1_hist: torch.Tensor,
        goal_z2: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        """Score action sequences by latent rollout distance to a goal.

        z1_hist: [1, H, D1]; goal_z2: [1 or D2]; candidates: [M, H, A].
        Returns cost [M] (lower is better).  This is the model-based JEPA query
        used by the slow reasoning layer; it is separate from the fast policy.
        """
        z = z1_hist.to(self.device)
        if goal_z2.ndim == 1:
            goal = goal_z2.to(self.device).unsqueeze(0)
        elif goal_z2.ndim == 3:
            goal = goal_z2[:, 0].to(self.device)
        else:
            goal = goal_z2.to(self.device)
        cand = candidates.to(self.device).float()
        m, h, a = cand.shape
        z_rep = z.expand(m, -1, -1)
        a_emb = self.world.level1.embed_actions(cand)
        pred_z1 = self.world.level1.predictor.rollout(z_rep, a_emb)[:, -1]
        pred_z2 = self.world.level2.encode(pred_z1)
        return (pred_z2 - goal).pow(2).mean(dim=-1)

    @torch.no_grad()
    def rollout_level1(self, z1_hist: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Run a level-1 latent rollout (used by the future planner/proposal path)."""
        z = z1_hist.to(self.device)
        a = self.world.level1.embed_actions(actions.to(self.device))
        return self.world.level1.predictor.rollout(z, a)
