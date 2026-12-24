#!/usr/bin/env python
"""Train the stereo object-permanence world-model probe."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hjepa_lab.config import parse_args, resolve_config, pick_device
from hjepa_lab.models.stereo_jepa import StereoJEPA
from hjepa_lab.models.jepa import vicreg_loss
from hjepa_lab.utils.logging import save_json
from hjepa_lab.utils.seed import set_seed


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    device = pick_device(cfg)
    set_seed(int(cfg.get("seed", 0)))
    tc = cfg.get("train", {})
    mc = cfg.get("model", {})
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/stereo_occlusion"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    data = np.load(cfg.get("data_path", "artifacts/data/stereo_occlusion.npz"))
    pixels = data["pixels"].astype(np.uint8)
    positions = data["positions"].astype(np.float32)
    visible = data["visible"].astype(bool)
    n_train = int(tc.get("train_episodes", 80))
    n_val = int(tc.get("val_episodes", 20))
    train_idx = np.arange(0, min(n_train, len(pixels)))
    val_idx = np.arange(len(pixels) - min(n_val, len(pixels)), len(pixels))
    seq_len = int(tc.get("seq_len", 16))
    batch_size = int(tc.get("batch_size", 16))
    steps = int(tc.get("steps", 500))
    lr = float(tc.get("lr", 5e-4))
    pos_weight = float(tc.get("pos_weight", 10.0))
    jepa_weight = float(tc.get("jepa_weight", 1.0))
    vicreg_weight = float(tc.get("vicreg_weight", 0.05))
    scale = torch.tensor([0.7, 0.2, 0.35], device=device)
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 801)
    print(f"[stereo] device={device} train={len(train_idx)} val={len(val_idx)} pixels={pixels.shape}")

    def make_model(mono: bool):
        return StereoJEPA(
            image_size=int(mc.get("image_size", 64)),
            embed_dim=int(mc.get("embed_dim", 64)),
            width=int(mc.get("width", 16)),
            n_layers=int(mc.get("n_layers", 2)),
            n_heads=int(mc.get("n_heads", 4)),
            mono=mono,
            max_len=int(mc.get("max_len", 64)),
        ).to(device)

    def sample(idx, n, seq):
        eps = idx[rng.integers(0, len(idx), n)]
        starts = rng.integers(0, pixels.shape[1] - seq + 1, n)
        x = np.empty((n, seq, 2, 3, 64, 64), dtype=np.float32)
        y = np.empty((n, seq, 3), dtype=np.float32)
        v = np.empty((n, seq), dtype=bool)
        for i, (e, s) in enumerate(zip(eps, starts)):
            frame = pixels[e, s : s + seq]
            x[i] = frame.astype(np.float32).transpose(0, 1, 4, 2, 3) / 255.0
            y[i] = positions[e, s : s + seq] / scale.detach().cpu().numpy()
            v[i] = visible[e, s : s + seq]
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), torch.from_numpy(v).to(device)

    def evaluate(model):
        model.eval()
        mse_all, mse_vis, mse_hidden = [], [], []
        raw_err_all, raw_err_vis, raw_err_hidden = [], [], []
        with torch.no_grad():
            for e in val_idx:
                x = torch.from_numpy(pixels[e].astype(np.float32).transpose(0, 1, 4, 2, 3)[None] / 255.0).to(device)
                y = torch.from_numpy(positions[e][None] / scale.detach().cpu().numpy()).to(device)
                v = torch.from_numpy(visible[e][None]).to(device)
                out = model(x)
                err = ((out["pos_pred"] - y) ** 2).mean(dim=-1)
                mse_all.append(err.mean().item())
                raw_err = (((out["pos_pred"] - y) * scale) ** 2).mean(dim=-1)
                raw_err_all.append(raw_err.mean().item())
                if v.any():
                    mse_vis.append(err[v].mean().item())
                    raw_err_vis.append(raw_err[v].mean().item())
                if (~v).any():
                    mse_hidden.append(err[~v].mean().item())
                    raw_err_hidden.append(raw_err[~v].mean().item())
        def rmse(vals):
            return float(np.sqrt(np.mean(vals))) if vals else None
        return {
            "mse_all_scaled": float(np.mean(mse_all)),
            "mse_visible_scaled": float(np.mean(mse_vis)) if mse_vis else None,
            "mse_occluded_scaled": float(np.mean(mse_hidden)) if mse_hidden else None,
            "rmse_all_raw": rmse(raw_err_all),
            "rmse_visible_raw": rmse(raw_err_vis),
            "rmse_occluded_raw": rmse(raw_err_hidden),
        }

    results = {}
    for mono in (False, True):
        name = "mono" if mono else "stereo"
        model = make_model(mono)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(tc.get("weight_decay", 1e-4)))
        model.train()
        for step in range(1, steps + 1):
            x, y, _ = sample(train_idx, batch_size, seq_len)
            out = model(x)
            pos_loss = F.mse_loss(out["pos_pred"], y)
            latent_loss = F.mse_loss(out["next_pred"], out["z"][:, 1:].detach())
            reg = vicreg_loss(out["z"], cov_weight=0.04)
            loss = pos_weight * pos_loss + jepa_weight * latent_loss + vicreg_weight * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 100 == 0 or step == 1:
                print(f"[{name}] step {step} pos={float(pos_loss.detach()):.4f} jepa={float(latent_loss.detach()):.4f} reg={float(reg.detach()):.4f}")
        metrics = evaluate(model)
        print(f"[{name}] eval {metrics}")
        results[name] = metrics
        torch.save({"model": model.state_dict()}, run_dir / "checkpoints" / f"{name}.pt")
    save_json(run_dir / "metrics.json", results)
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
