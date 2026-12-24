#!/usr/bin/env python
"""Small future-frame probe on the stereo object-permanence data.

A frozen stereo encoder produces a latent per frame.  A 3-frame window
[past, current, future] is passed to a tiny bidirectional transformer probe,
which predicts the current object position.  The future slot is either zero
(causal), the real next frame latent (oracle), or a forward-predicted latent
(predicted).  Real future frames are only an upper bound; they are not an
online policy input.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hjepa_lab.config import parse_args, resolve_config, pick_device
from hjepa_lab.models.stereo_jepa import StereoJEPA
from hjepa_lab.utils.logging import save_json
from hjepa_lab.utils.seed import set_seed


class WindowProbe(nn.Module):
    def __init__(self, dim: int = 64, d_model: int = 64, n_heads: int = 4, n_layers: int = 1):
        super().__init__()
        self.proj = nn.Linear(dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, 3, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, 3))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        x = self.proj(windows) + self.pos
        h = self.enc(x)
        return self.head(h[:, 1])


class FuturePredictor(nn.Module):
    def __init__(self, dim: int = 64, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim)
        )

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        return self.net(pair)


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    device = pick_device(cfg)
    set_seed(int(cfg.get("seed", 0)))
    data = np.load("artifacts/data/stereo_occlusion.npz")
    pixels = data["pixels"].astype(np.float32) / 255.0
    positions = data["positions"].astype(np.float32)
    visible = data["visible"].astype(bool)
    n_train = 80
    n_val = 20
    scale = torch.tensor([0.7, 0.2, 0.35], device=device)
    mc = cfg.get("model", {})
    encoder = StereoJEPA(
        image_size=64, embed_dim=int(mc.get("embed_dim", 64)), width=int(mc.get("width", 16)),
        n_layers=int(mc.get("n_layers", 2)), n_heads=int(mc.get("n_heads", 4)), mono=False,
    ).to(device)
    ckpt = torch.load("artifacts/runs/stereo_occlusion/checkpoints/stereo.pt", map_location="cpu", weights_only=False)
    encoder.load_state_dict(ckpt["model"])
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def encode_episodes(episodes):
        out = []
        for e in episodes:
            x = torch.from_numpy(pixels[e].transpose(0, 1, 4, 2, 3)[None]).to(device)  # [1,T,2,3,H,W]
            out.append(encoder.encode(x)[0].cpu())
        return torch.stack(out, dim=0)  # [N,T,D]

    z_train = encode_episodes(range(n_train))
    z_val = encode_episodes(range(len(pixels) - n_val, len(pixels)))
    d = z_train.shape[-1]
    print(f"[future] latents {z_train.shape}")

    # Train a forward predictor z_t, z_{t-1} -> z_{t+1}.
    pred = FuturePredictor(dim=d).to(device)
    opt = torch.optim.AdamW(pred.parameters(), lr=1e-3)
    zt = z_train.to(device)
    for step in range(1, 501):
        e = torch.randint(0, n_train, (64,))
        t = torch.randint(1, zt.shape[1] - 1, (64,))
        pair = torch.cat([zt[e, t - 1], zt[e, t]], dim=-1)
        target = zt[e, t + 1]
        loss = F.mse_loss(pred(pair), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            print(f"[future] predictor step {step} mse={float(loss.detach()):.4f}")

    @torch.no_grad()
    def predict_future(z):
        # z: [N,T,D]; returns predicted next latent at every time
        out = torch.zeros_like(z)
        for t in range(z.shape[1]):
            prev = z[:, t - 1] if t > 0 else torch.zeros_like(z[:, t])
            out[:, t] = pred(torch.cat([prev, z[:, t]], dim=-1))
        return out

    pred_train = predict_future(z_train.to(device)).cpu()
    pred_val = predict_future(z_val.to(device)).cpu()

    def make_windows(z, future, mode):
        # windows: [N,T,3,3,D] (3 tokens per t; 3 conditions)
        n, t, _ = z.shape
        w = torch.zeros((n, t, 3, d))
        w[:, :, 1] = z
        w[:, 1:, 0] = z[:, :-1]
        if mode == "oracle":
            w[:, :-1, 2] = z[:, 1:]
        elif mode == "predicted":
            w[:, :, 2] = future
        return w

    def train_probe(mode, train_z, train_future, val_z, val_future):
        probe = WindowProbe(dim=d).to(device)
        optp = torch.optim.AdamW(probe.parameters(), lr=1e-3)
        train_w = make_windows(train_z, train_future, mode).to(device)
        train_y = torch.from_numpy(positions[:n_train] / scale.detach().cpu().numpy()).to(device)
        for step in range(1, 501):
            e = torch.randint(0, n_train, (128,))
            t = torch.randint(0, train_w.shape[1], (128,))
            w = train_w[e, t]
            y = train_y[e, t]
            loss = F.mse_loss(probe(w), y)
            optp.zero_grad(set_to_none=True)
            loss.backward()
            optp.step()
        probe.eval()
        val_w = make_windows(val_z, val_future, mode).to(device)
        val_y = torch.from_numpy(positions[len(pixels) - n_val :] / scale.detach().cpu().numpy()).to(device)
        val_vis = torch.from_numpy(visible[len(pixels) - n_val :]).to(device)
        with torch.no_grad():
            pred_pos = probe(val_w.reshape(-1, 3, d)).reshape(val_y.shape)
            err = (((pred_pos - val_y) * scale) ** 2).mean(dim=-1)
            def rmse(mask):
                return float(torch.sqrt(err[mask].mean())) if mask.any() else None
            all_mask = torch.ones_like(val_vis, dtype=torch.bool)
            return {
                "rmse_all": rmse(all_mask),
                "rmse_visible": rmse(val_vis),
                "rmse_occluded": rmse(~val_vis),
            }
        return None

    results = {}
    for mode in ("causal", "oracle", "predicted"):
        train_future = pred_train if mode == "predicted" else pred_train
        val_future = pred_val if mode == "predicted" else pred_val
        results[mode] = train_probe(mode, z_train, train_future, z_val, val_future)
        print(f"[future] {mode}: {results[mode]}")
    out_dir = Path("artifacts/runs/stereo_future_window")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "metrics.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
