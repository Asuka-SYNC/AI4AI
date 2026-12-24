"""JEPA world model: latent prediction with an EMA target encoder."""
from __future__ import annotations

import copy
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn


def vicreg_loss(z: torch.Tensor, eps: float = 1e-4, cov_weight: float = 0.04) -> torch.Tensor:
    """Variance + off-diagonal covariance regularizer (anti-collapse)."""
    z = z.reshape(-1, z.shape[-1]).float()
    n, d = z.shape
    if n < 2:
        return z.new_tensor(0.0)
    z = z - z.mean(dim=0, keepdim=True)
    var = z.pow(2).sum(dim=0) / (n - 1)
    var_loss = torch.relu(1.0 - torch.sqrt(var + eps)).mean()
    cov = (z.T @ z) / (n - 1)
    off = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
    cov_loss = off / d
    return var_loss + cov_weight * cov_loss


class JEPAWorldModel(nn.Module):
    """Latent dynamics model.

    The online encoder produces context latents; the EMA target encoder produces
    prediction targets.  The predictor is a causal transformer over
    (latent, action-embedding) tokens.  For action-free pretraining, pass
    ``use_actions=False`` and the predictor receives a learned/zero action
    embedding.
    """

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        action_encoder: Optional[nn.Module] = None,
        use_actions: bool = True,
        action_dim: int = 2,
        ema_decay: float = 0.995,
        vicreg_weight: float = 0.05,
        cov_weight: float = 0.04,
        state_dim: int = 0,
        aux_state_weight: float = 0.0,
        state_hidden_dim: int = 256,
        use_ema_target: bool = False,
        rollout_n: int = 0,
        rollout_weight: float = 0.5,
        state_scale: Optional[list] = None,
        proprio_dim: int = 0,
        proprio_hidden_dim: int = 64,
    ):
        super().__init__()
        self.encoder = encoder
        self.target_encoder = copy.deepcopy(encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.proprio_dim = int(proprio_dim)
        self.proprio_encoder = None
        if self.proprio_dim > 0:
            latent_dim = int(getattr(predictor, "latent_dim", 0))
            if latent_dim <= 0:
                raise ValueError("proprio_encoder requires predictor.latent_dim")
            self.proprio_encoder = nn.Sequential(
                nn.LayerNorm(self.proprio_dim),
                nn.Linear(self.proprio_dim, proprio_hidden_dim),
                nn.SiLU(),
                nn.Linear(proprio_hidden_dim, latent_dim),
            )
        self.use_actions = bool(use_actions)
        self.action_dim = int(action_dim)
        self.ema_decay = float(ema_decay)
        self.use_ema_target = bool(use_ema_target)
        self.vicreg_weight = float(vicreg_weight)
        self.cov_weight = float(cov_weight)
        self.aux_state_weight = float(aux_state_weight)
        self.rollout_n = int(rollout_n)
        self.rollout_weight = float(rollout_weight)
        self.state_dim = int(state_dim)
        if self.state_dim > 0:
            scale = torch.ones(self.state_dim) if state_scale is None else torch.as_tensor(state_scale, dtype=torch.float32)
            if scale.numel() != self.state_dim:
                raise ValueError("state_scale must have state_dim entries")
            self.register_buffer("state_scale", scale)
        else:
            self.register_buffer("state_scale", torch.ones(0))
        self.state_probe = None
        if self.state_dim > 0:
            latent_dim = int(getattr(predictor, "latent_dim", 0))
            if latent_dim <= 0:
                raise ValueError("state_probe requires predictor.latent_dim")
            self.state_probe = nn.Sequential(
                nn.LayerNorm(latent_dim),
                nn.Linear(latent_dim, state_hidden_dim),
                nn.SiLU(),
                nn.Linear(state_hidden_dim, self.state_dim),
            )
        self.register_buffer("ema_steps", torch.zeros((), dtype=torch.long))

    # ------------------------------------------------------------------
    # encoding / prediction
    # ------------------------------------------------------------------
    def _proprio(self, z: torch.Tensor, proprio: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if self.proprio_encoder is None:
            return None
        if proprio is None:
            proprio = z.new_zeros(*z.shape[:-1], self.proprio_dim)
        return self.proprio_encoder(proprio)

    def encode(self, x: torch.Tensor, proprio: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = self.encoder(x)
        p = self._proprio(z, proprio)
        return z if p is None else z + p

    def target_encode(self, x: torch.Tensor, proprio: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.use_ema_target:
            # H-JEPA/LeWM-style target: online encoder with stop-gradient.
            return self.encode(x, proprio).detach()
        with torch.no_grad():
            z = self.target_encoder(x)
            p = self._proprio(z, proprio)
            return z if p is None else z + p

    def embed_actions(self, actions: torch.Tensor) -> torch.Tensor:
        if self.action_encoder is None:
            raise RuntimeError("no action encoder configured")
        return self.action_encoder(actions)

    def predict(self, z: torch.Tensor, actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Predict next latents for the aligned context sequence.

        z: [B, T, D]; actions: [B, T, A] aligned with z positions.  Returns
        predictions of the same shape, where position t is z_{t+1}.
        """
        if self.use_actions:
            if actions is None:
                actions = z.new_zeros(z.shape[0], z.shape[1], self.action_dim)
            a_emb = self.embed_actions(actions)
        else:
            a_emb = None
        return self.predictor(z, a_emb)

    def predict_next(self, z_hist: torch.Tensor, actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """One-step prediction from a latent history.

        z_hist: [B, T, D]; actions: [B, T, A] aligned with the history.  The
        last output is the predicted next latent.  Returns [B, D].
        """
        return self.predict(z_hist, actions)[:, -1, :]

    # ------------------------------------------------------------------
    # multi-step rollout loss
    # ------------------------------------------------------------------
    def rollout_loss_from_embeddings(
        self,
        z0: torch.Tensor,
        action_emb: Optional[torch.Tensor],
        target_latents: torch.Tensor,
    ) -> torch.Tensor:
        """Autoregressive rollout loss from a single current latent.

        z0: [B, 1, D]; action_emb: [B, n, Ae] (or None for action-free);
        target_latents: [B, n, D].  The predictor is applied one step at a time
        and predicted latents are fed back as the next state.
        """
        n = target_latents.shape[1]
        z = z0
        losses = []
        for k in range(n):
            a = None if action_emb is None else action_emb[:, k : k + 1]
            # action_emb is already embedded; call the predictor directly.
            pred = self.predictor(z, a)[:, -1:, :]
            losses.append(F.mse_loss(pred, target_latents[:, k : k + 1].detach()))
            z = pred
        return torch.stack(losses).mean()

    # ------------------------------------------------------------------
    # training loss
    # ------------------------------------------------------------------
    def loss(
        self,
        obs: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        states: Optional[torch.Tensor] = None,
        target_input: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Teacher-forced latent prediction loss.

        obs: [B, T, ...] frames (or lower-level latents for upper levels).
        actions: [B, T-1, A] used for transitions obs[t] -> obs[t+1].
        target_input: optional target stream; default is obs.  For a hierarchy,
        pass the EMA level-1 latents so the upper target encoder sees the right
        representation.
        """
        if obs.ndim < 3:
            raise ValueError("obs must have shape [B, T, ...]")
        if obs.shape[1] < 2:
            raise ValueError("need at least two frames")
        if actions is not None and actions.shape[1] != obs.shape[1] - 1:
            raise ValueError(
                f"actions should have T-1={obs.shape[1]-1} transitions, got {actions.shape[1]}"
            )
        ctx = obs[:, :-1]
        tgt_input = target_input if target_input is not None else obs
        tgt = tgt_input[:, 1:]

        z = self.encode(ctx, proprio[:, :-1] if proprio is not None else None)  # [B, T-1, D]
        z_tgt = self.target_encode(tgt, proprio[:, 1:] if proprio is not None else None)  # [B, T-1, D]
        pred = self.predict(z, actions)  # [B, T-1, D]
        pred_loss = F.mse_loss(pred, z_tgt.detach())
        reg = self.vicreg_weight * vicreg_loss(z, cov_weight=self.cov_weight)
        state_loss = z.new_tensor(0.0)
        if self.state_probe is not None and states is not None:
            state_target = states[:, :-1] * self.state_scale
            state_pred = self.state_probe(z)
            state_loss = F.mse_loss(state_pred, state_target)
        rollout_loss = z.new_tensor(0.0)
        if self.rollout_n > 0 and obs.shape[1] > self.rollout_n:
            n = min(self.rollout_n, obs.shape[1] - 1)
            z0 = z[:, :1]
            if self.use_actions and actions is not None:
                a_roll = self.embed_actions(actions[:, :n])
            else:
                a_roll = None
            future = z_tgt[:, :n]
            rollout_loss = self.rollout_loss_from_embeddings(z0, a_roll, future)
        total = pred_loss + reg + self.aux_state_weight * state_loss + self.rollout_weight * rollout_loss
        return {
            "loss": total,
            "pred_loss": pred_loss,
            "reg_loss": reg,
            "state_loss": state_loss,
            "rollout_loss": rollout_loss,
            "latent_dim": z.new_tensor(z.shape[-1]),
        }

    def loss_from_latents(
        self,
        z_seq: torch.Tensor,
        z_tgt_seq: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        context_len: Optional[int] = None,
        states: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """JEPA loss when both context and target latents are already encoded.

        Used by the hierarchical model for the upper level, where the target
        stream comes from the lower level's EMA target encoder.
        """
        if context_len is None:
            context_len = z_seq.shape[1] - 1
        z = z_seq[:, :context_len]
        tgt = z_tgt_seq[:, 1 : context_len + 1]
        if actions is not None:
            actions = actions[:, :context_len]
        pred = self.predict(z, actions)
        pred_loss = F.mse_loss(pred, tgt.detach())
        reg = self.vicreg_weight * vicreg_loss(z, cov_weight=self.cov_weight)
        state_loss = z.new_tensor(0.0)
        if self.state_probe is not None and states is not None:
            state_target = states[:, :context_len] * self.state_scale
            state_pred = self.state_probe(z)
            state_loss = F.mse_loss(state_pred, state_target)
        rollout_loss = z.new_tensor(0.0)
        if self.rollout_n > 0 and z_seq.shape[1] > self.rollout_n:
            n = min(self.rollout_n, z_seq.shape[1] - 1)
            z0 = z_seq[:, :1]
            a_roll = None
            if self.use_actions and actions is not None:
                a_roll = self.embed_actions(actions[:, :n])
            rollout_loss = self.rollout_loss_from_embeddings(z0, a_roll, z_tgt_seq[:, 1 : 1 + n])
        return {
            "loss": pred_loss + reg + self.aux_state_weight * state_loss + self.rollout_weight * rollout_loss,
            "pred_loss": pred_loss,
            "reg_loss": reg,
            "state_loss": state_loss,
            "rollout_loss": rollout_loss,
        }

    def forward(
        self,
        obs: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        states: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        target_input: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.loss(obs, actions, states, target_input, proprio)

    # ------------------------------------------------------------------
    # EMA
    # ------------------------------------------------------------------
    @torch.no_grad()
    def update_target(self) -> None:
        decay = self.ema_decay
        for p, pt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b, bt in zip(self.encoder.buffers(), self.target_encoder.buffers()):
            bt.data.copy_(b.data)
        self.ema_steps += 1

    def train(self, mode: bool = True):
        super().train(mode)
        # The target encoder is always in eval mode (no dropout).
        self.target_encoder.eval()
        return self
