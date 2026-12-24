"""Latent tokenization and a small token-level slow controller.

The slow controller is not a language model trained on web text.  It is a
causal transformer over discrete tokens extracted from JEPA latents (VQ) plus
discrete macro-action tokens.  This isolates the architectural question from
the scale question: can a slow, serial, symbolic workspace read from a fast
latent system and produce a coarse plan?
"""
from __future__ import annotations

from typing import Tuple, Optional

import torch
import torch.nn.functional as F
from torch import nn


class VectorQuantizer(nn.Module):
    def __init__(self, num_codes: int = 64, code_dim: int = 32, commitment: float = 0.25):
        super().__init__()
        self.num_codes = int(num_codes)
        self.code_dim = int(code_dim)
        self.commitment = float(commitment)
        self.codebook = nn.Embedding(num_codes, code_dim)
        self.codebook.weight.data.uniform_(-1.0 / num_codes, 1.0 / num_codes)

    def forward(self, x: torch.Tensor):
        # x: [N, D]
        x = x.float()
        codebook = self.codebook.weight.float()
        dist = (
            x.pow(2).sum(dim=1, keepdim=True)
            + codebook.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * x @ codebook.T
        )
        idx = dist.argmin(dim=1)
        q = self.codebook(idx)
        # Straight-through estimator.
        q_st = x + (q - x).detach()
        code_loss = F.mse_loss(q, x.detach())
        commit_loss = F.mse_loss(x, q.detach())
        loss = code_loss + self.commitment * commit_loss
        return q_st, idx, loss


class LatentVQ(nn.Module):
    """Split a latent vector into chunks and quantize each chunk.

    A small decoder reconstructs the original latent so the codebook receives a
    meaningful training signal (rather than only a commitment loss).
    """

    def __init__(self, latent_dim: int = 128, n_tokens: int = 4, num_codes: int = 64, hidden_dim: int = 256):
        super().__init__()
        if latent_dim % n_tokens != 0:
            raise ValueError("latent_dim must be divisible by n_tokens")
        self.latent_dim = int(latent_dim)
        self.n_tokens = int(n_tokens)
        self.sub_dim = latent_dim // n_tokens
        self.num_codes = int(num_codes)
        self.vq = VectorQuantizer(num_codes, self.sub_dim)
        self.decoder = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor):
        shape = z.shape[:-1]
        flat = z.reshape(-1, self.latent_dim)
        chunks = flat.reshape(-1, self.n_tokens, self.sub_dim)
        quantized = []
        indices = []
        vq_loss = 0.0
        for k in range(self.n_tokens):
            q, idx, loss = self.vq(chunks[:, k, :])
            quantized.append(q)
            indices.append(idx)
            vq_loss = vq_loss + loss
        q_cat = torch.cat(quantized, dim=-1)
        recon = self.decoder(q_cat)
        recon_loss = F.mse_loss(recon, flat)
        indices = torch.stack(indices, dim=1)  # [N, n_tokens]
        indices = indices.reshape(*shape, self.n_tokens)
        return {
            "tokens": indices,
            "quantized": q_cat.reshape(*shape, self.latent_dim),
            "recon": recon.reshape(*shape, self.latent_dim),
            "recon_loss": recon_loss,
            "vq_loss": vq_loss / self.n_tokens,
        }

    @torch.no_grad()
    def tokenize(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward(z)["tokens"]


# Macro-action vocabulary: 8 directions + stop.
NUM_MACRO_ACTIONS = 9
STOP_ACTION = 8


def actions_to_macro_classes(actions: torch.Tensor, threshold: float = 0.15) -> torch.Tensor:
    """Discretize action chunks (last two dims) into 8 directions + stop.

    actions: [..., T, A] with A>=2.  The mean of the chunk is binned.
    """
    mean = actions[..., :2].mean(dim=-2)
    mag = mean.norm(dim=-1)
    angle = torch.atan2(mean[..., 1], mean[..., 0])
    sector = torch.floor((angle + torch.pi) / (2 * torch.pi) * 8.0).long().clamp(0, 7)
    return torch.where(mag < threshold, torch.full_like(sector, STOP_ACTION), sector)


class TokenController(nn.Module):
    """Causal transformer over latent/action tokens.

    Prompt = [BOS] + state tokens + [SEP] + goal tokens + [THINK].
    Target = a sequence of macro-action classes (higher-level plan tokens).
    """

    def __init__(
        self,
        codebook_size: int,
        n_tokens: int = 4,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        max_len: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.codebook_size = int(codebook_size)
        self.n_tokens = int(n_tokens)
        self.num_macro_actions = NUM_MACRO_ACTIONS
        # specials: BOS, SEP, THINK, PAD
        self.BOS = codebook_size + NUM_MACRO_ACTIONS
        self.SEP = self.BOS + 1
        self.THINK = self.SEP + 1
        self.PAD = self.THINK + 1
        self.action_offset = codebook_size
        self.vocab_size = self.PAD + 1
        self.prompt_len = 1 + n_tokens + 1 + n_tokens + 1  # BOS + state + SEP + goal + THINK
        self.d_model = d_model
        self.embed = nn.Embedding(self.vocab_size, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.num_macro_actions)

    def make_prompt(self, state_tokens: torch.Tensor, goal_tokens: torch.Tensor) -> torch.Tensor:
        b = state_tokens.shape[0]
        state = state_tokens.reshape(b, -1)
        goal = goal_tokens.reshape(b, -1)
        if state.shape[1] != self.n_tokens or goal.shape[1] != self.n_tokens:
            raise ValueError("state/goal token tensors must contain n_tokens codes each")
        bos = torch.full((b, 1), self.BOS, dtype=torch.long, device=state.device)
        sep = torch.full((b, 1), self.SEP, dtype=torch.long, device=state.device)
        think = torch.full((b, 1), self.THINK, dtype=torch.long, device=state.device)
        return torch.cat([bos, state, sep, goal, think], dim=1)

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        h = self.embed(x) + self.pos[:, :t]
        mask = torch.ones(t, t, device=x.device, dtype=torch.bool).triu(1)
        h = self.encoder(h, mask=mask)
        return self.norm(h)

    def forward(self, prompt: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # targets: [B, L] macro-action classes in [0, num_macro_actions)
        b, L = targets.shape
        action_ids = targets + self.action_offset
        x = torch.cat([prompt, action_ids[:, :-1]], dim=1)
        h = self._logits(x)
        # The last prompt token (THINK) predicts the first plan token; each
        # generated plan token then predicts the next one.
        start = prompt.shape[1] - 1
        h = h[:, start : start + L, :]
        return self.head(h)

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, plan_len: int = 4, greedy: bool = True) -> torch.Tensor:
        b = prompt.shape[0]
        generated = []
        seq = prompt
        for _ in range(plan_len):
            h = self._logits(seq)[:, -1, :]
            logits = self.head(h)
            if greedy:
                nxt = logits.argmax(dim=-1)
            else:
                nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).squeeze(-1)
            generated.append(nxt)
            seq = torch.cat([seq, (nxt + self.action_offset).unsqueeze(1)], dim=1)
        return torch.stack(generated, dim=1)
