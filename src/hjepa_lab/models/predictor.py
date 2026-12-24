"""Action encoders and causal latent predictors."""
from __future__ import annotations

import torch
from torch import nn


class ActionEncoder(nn.Module):
    """MLP mapping raw actions (or inferred latent codes) to an embedding."""

    def __init__(self, input_dim: int, emb_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = int(input_dim)
        self.emb_dim = int(emb_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CausalTransformerPredictor(nn.Module):
    """Predict the next latent from a causal history of latents + actions.

    Input tensors are aligned so that z[:, t] and action_emb[:, t] produce a
    prediction of z[:, t+1].  Training compares every output position with the
    next target latent (teacher forcing); rollout uses the last position.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        action_emb_dim: int = 64,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        max_len: int = 128,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_emb_dim = action_emb_dim
        self.max_len = max_len
        self.z_proj = nn.Linear(latent_dim, d_model)
        self.a_proj = nn.Linear(action_emb_dim, d_model)
        # A constant no-action embedding (not a trainable parameter) keeps
        # action-free and planning rollouts well-defined without creating an
        # unused DDP parameter.
        self.register_buffer("no_action", torch.zeros(action_emb_dim))
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=int(d_model * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, latent_dim)

    def forward(self, z: torch.Tensor, action_emb: torch.Tensor | None = None) -> torch.Tensor:
        b, t, _ = z.shape
        if t > self.max_len:
            raise ValueError(f"sequence length {t} exceeds max_len {self.max_len}")
        if action_emb is None:
            a = self.no_action.view(1, 1, -1).expand(b, t, -1)
        else:
            a = action_emb
        x = self.z_proj(z) + self.a_proj(a)
        x = x + self.pos[:, :t]
        mask = torch.ones(t, t, device=z.device, dtype=torch.bool).triu(1)
        x = self.encoder(x, mask=mask)
        x = self.norm(x)
        return self.out(x)

    def rollout(self, z_hist: torch.Tensor, action_emb_seq: torch.Tensor) -> torch.Tensor:
        """Autoregressively predict future latents.

        z_hist: [B, H, D] (at least one latent)
        action_emb_seq: [B, K, Ae] one action embedding per future transition.
        Returns predicted future latents [B, K, D].
        """
        z = z_hist
        preds = []
        for k in range(action_emb_seq.shape[1]):
            h = z.shape[1]
            # Past action embeddings are unknown at planning time; use the
            # learned no-action embedding for context and the candidate action
            # for the current transition.  (During training the model sees real
            # past actions, so this is a mild distribution shift that we found
            # acceptable for the small testbed.)
            a_ctx = self.no_action.view(1, 1, -1).expand(z.shape[0], h, -1).clone()
            a_ctx[:, -1:, :] = action_emb_seq[:, k : k + 1]
            out = self.forward(z, a_ctx)[:, -1:, :]
            preds.append(out)
            z = torch.cat([z, out], dim=1)
            # Keep the context bounded; the model can attend to up to max_len.
            if z.shape[1] > self.max_len:
                z = z[:, -self.max_len :]
        return torch.cat(preds, dim=1)


def build_predictor(cfg: dict, latent_dim: int, action_emb_dim: int, max_len: int = 128):
    return CausalTransformerPredictor(
        latent_dim=latent_dim,
        action_emb_dim=action_emb_dim,
        d_model=int(cfg.get("d_model", 128)),
        n_layers=int(cfg.get("n_layers", 2)),
        n_heads=int(cfg.get("n_heads", 4)),
        mlp_ratio=float(cfg.get("mlp_ratio", 2.0)),
        dropout=float(cfg.get("dropout", 0.0)),
        max_len=max_len,
    )
