"""Two-level hierarchical JEPA (H-JEPA-inspired).

Level 1 maps pixels to a fast latent at every frame.  Level 2 encodes a
temporal subsample of level-1 latents and predicts farther ahead in its own
latent space using macro-action chunks.  The implementation follows the main
structural ideas of H-JEPA (Zhang et al., 2026) while keeping the model small
enough for the local testbed:

  * higher levels consume lower-level embeddings, not raw pixels;
  * each level has its own latent space and action encoder;
  * planning is top-down: the upper level produces a subgoal latent, and the
    lower level is optimized to reach it (cost in the upper level's space).

The planner itself lives in ``hjepa_lab.eval.planning``.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn

from hjepa_lab.models.jepa import JEPAWorldModel


class HierarchicalJEPA(nn.Module):
    def __init__(
        self,
        level1: JEPAWorldModel,
        level2: JEPAWorldModel,
        stride: int = 4,
        level2_loss_weight: float = 1.0,
    ):
        super().__init__()
        self.level1 = level1
        self.level2 = level2
        self.stride = int(stride)
        self.level2_loss_weight = float(level2_loss_weight)

    # ------------------------------------------------------------------
    # encoding
    # ------------------------------------------------------------------
    def encode_level1(
        self, obs: torch.Tensor, target: bool = False, proprio: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.level1.target_encode(obs, proprio) if target else self.level1.encode(obs, proprio)

    def coarse_indices(self, n_frames: int, device: torch.device) -> torch.Tensor:
        return torch.arange(0, n_frames, self.stride, device=device)

    def encode_levels(
        self, obs: torch.Tensor, target: bool = False, proprio: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode a frame sequence at both levels.

        obs: [B, T, C, H, W].  Returns z1 [B,T,D1], z2 [B,L,D2], and the coarse
        frame indices used for z2.
        """
        z1 = self.encode_level1(obs, target=target, proprio=proprio)
        idx = self.coarse_indices(obs.shape[1], obs.device)
        p_coarse = proprio[:, idx] if proprio is not None else None
        z2 = self.level2.target_encode(z1[:, idx], p_coarse) if target else self.level2.encode(z1[:, idx], p_coarse)
        return z1, z2, idx

    def encode_single(
        self, obs: torch.Tensor, proprio: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode one frame (or a batch of frames) at both levels."""
        if obs.ndim == 4:
            obs = obs.unsqueeze(1)
        if proprio is not None and proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)
        z1 = self.level1.encode(obs, proprio)[:, 0]
        z2 = self.level2.encode(z1, proprio)
        return z1, z2

    def encode_goal(
        self, goal: torch.Tensor, proprio: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if goal.ndim == 3:
            goal = goal.unsqueeze(0)
        if goal.ndim == 4:
            goal = goal.unsqueeze(1)
        if proprio is not None and proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)
        z1 = self.level1.encode(goal, proprio)[:, 0]
        z2 = self.level2.encode(z1, proprio)
        return z1, z2

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        states: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Joint level-1 and level-2 latent prediction loss.

        obs: [B, T, C, H, W] with T = 1 + stride * (L-1) for some L>=2.
        actions: [B, T-1, A].
        """
        B, T = obs.shape[:2]
        if (T - 1) % self.stride != 0:
            raise ValueError(
                f"T-1={T-1} must be divisible by stride={self.stride} for hierarchy training"
            )
        L = 1 + (T - 1) // self.stride
        if L < 2:
            raise ValueError("need at least two coarse frames")

        z1 = self.level1.encode(obs, proprio)
        z1_t = self.level1.target_encode(obs, proprio)
        l1 = self.level1.loss_from_latents(
            z1, z1_t, actions=actions, context_len=T - 1, states=states[:, :-1] if states is not None else None
        )

        idx = self.coarse_indices(T, obs.device)
        proprio_coarse = proprio[:, idx] if proprio is not None else None
        z2 = self.level2.encode(z1[:, idx], proprio_coarse)
        z2_t = self.level2.target_encode(z1_t[:, idx], proprio_coarse)
        # Macro actions: one chunk of `stride` primitive actions per coarse step.
        p = actions.reshape(B, L - 1, self.stride, actions.shape[-1])
        macro = p.reshape(B, L - 1, self.stride * actions.shape[-1])
        l2_states = states[:, idx] if states is not None else None
        l2 = self.level2.loss_from_latents(z2, z2_t, actions=macro, context_len=L - 1, states=l2_states[:, :-1] if l2_states is not None else None)

        total = l1["loss"] + self.level2_loss_weight * l2["loss"]
        return {
            "loss": total,
            "level1": l1["loss"],
            "level2": l2["loss"],
            "level1_pred": l1["pred_loss"],
            "level2_pred": l2["pred_loss"],
            "level1_reg": l1["reg_loss"],
            "level2_reg": l2["reg_loss"],
            "level1_state": l1.get("state_loss", total.new_tensor(0.0)),
            "level2_state": l2.get("state_loss", total.new_tensor(0.0)),
        }

    def forward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        states: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.loss(obs, actions, states, proprio)

    @torch.no_grad()
    def update_target(self) -> None:
        self.level1.update_target()
        self.level2.update_target()

    def train(self, mode: bool = True):
        super().train(mode)
        self.level1.train(mode)
        self.level2.train(mode)
        # JEPAWorldModel.train keeps each target encoder in eval mode.
        return self
