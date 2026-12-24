"""IDM-JEPA: inverse dynamics inside a JEPA world model.

This follows the design of IDM-JEPA (Perrier & Marceau Caron, 2026): an inverse
dynamics model predicts a latent/continuous action code from consecutive latent
states, and the code is routed through the *same* action encoder as ground-truth
actions.  During training, labeled transitions use real actions; unlabeled
transitions use inferred codes.  The planner can still search over real actions.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

from hjepa_lab.models.jepa import JEPAWorldModel, vicreg_loss


class InverseDynamicsModel(nn.Module):
    def __init__(self, latent_dim: int, code_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.code_dim = int(code_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(2 * latent_dim),
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, code_dim),
        )

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, z_next], dim=-1))


class IDMJEPA(JEPAWorldModel):
    def __init__(
        self,
        *args,
        idm: Optional[InverseDynamicsModel] = None,
        idm_loss_weight: float = 1.0,
        detach_idm_inputs: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.idm = idm
        self.idm_loss_weight = float(idm_loss_weight)
        self.detach_idm_inputs = bool(detach_idm_inputs)
        if self.idm is not None and self.action_encoder is not None:
            # Codes must be interchangeable with real actions when they share
            # the action encoder (the IDM-JEPA design).
            if getattr(self.action_encoder, "input_dim", None) != self.idm.code_dim:
                raise ValueError(
                    f"IDM code_dim {self.idm.code_dim} != action encoder input_dim "
                    f"{getattr(self.action_encoder, 'input_dim', None)}"
                )

    def infer_codes(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        if self.idm is None:
            raise RuntimeError("IDMJEPA has no idm module")
        if self.detach_idm_inputs:
            z_t, z_next = z_t.detach(), z_next.detach()
        return self.idm(z_t, z_next)

    def loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        states: Optional[torch.Tensor] = None,
        target_input: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Semi-supervised JEPA loss.

        actions: [B, T-1, A] real action labels (values at unlabeled positions
        are ignored).  action_mask: [B, T-1] bool, True = label is available.
        """
        if self.idm is None:
            raise RuntimeError("IDMJEPA.loss called without an idm module")
        if obs.shape[1] < 2:
            raise ValueError("need at least two frames")
        if actions.shape[1] != obs.shape[1] - 1:
            raise ValueError("actions must have T-1 transitions")
        B, T = obs.shape[:2]
        if action_mask is None:
            action_mask = torch.ones(B, T - 1, dtype=torch.bool, device=obs.device)
        else:
            action_mask = action_mask.bool()
            if action_mask.shape != (B, T - 1):
                raise ValueError(f"action_mask should be {(B, T - 1)}, got {tuple(action_mask.shape)}")

        z_all = self.encode(obs, proprio)  # [B, T, D]
        z_ctx = z_all[:, :-1]
        z_next = z_all[:, 1:]
        code = self.infer_codes(z_ctx, z_next)  # [B, T-1, A]
        # Mix ground-truth actions and inferred codes through the same encoder.
        mixed = torch.where(action_mask[..., None], actions, code)
        a_emb = self.embed_actions(mixed)
        pred = self.predictor(z_ctx, a_emb)

        target_stream = target_input if target_input is not None else obs
        z_tgt = self.target_encode(target_stream[:, 1:], proprio[:, 1:] if proprio is not None else None)
        pred_loss = F.mse_loss(pred, z_tgt.detach())
        reg = self.vicreg_weight * vicreg_loss(z_all, cov_weight=self.cov_weight)
        state_loss = z_all.new_tensor(0.0)
        if self.state_probe is not None and states is not None:
            state_loss = F.mse_loss(self.state_probe(z_ctx), states[:, :-1] * self.state_scale)

        if action_mask.any():
            idm_loss = F.mse_loss(code[action_mask], actions[action_mask])
        else:
            idm_loss = code.new_tensor(0.0)
        total = pred_loss + reg + self.idm_loss_weight * idm_loss + self.aux_state_weight * state_loss
        return {
            "loss": total,
            "pred_loss": pred_loss,
            "reg_loss": reg,
            "idm_loss": idm_loss,
            "state_loss": state_loss,
            "label_rate": action_mask.float().mean(),
        }

    def forward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        states: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        target_input: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.loss(obs, actions, action_mask, states, target_input, proprio)

    @torch.no_grad()
    def infer_action_codes(self, obs: torch.Tensor, proprio: Optional[torch.Tensor] = None) -> torch.Tensor:
        z_all = self.encode(obs, proprio)
        return self.infer_codes(z_all[:, :-1], z_all[:, 1:])
