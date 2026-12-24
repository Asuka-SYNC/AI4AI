#!/usr/bin/env python
"""First single-key behavior-cloning baseline (ResNet34, 21M params)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
from torch.utils.data import DataLoader, TensorDataset

from hjepa_lab.envs.allegro_typing import AllegroTypingWorld, LETTERS
from hjepa_lab.utils.logging import save_json


class TypingBC(nn.Module):
    def __init__(self, action_dim: int = 36):
        super().__init__()
        backbone = tvm.resnet34(weights=None)
        backbone.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.goal = nn.Linear(26, 64)
        self.head = nn.Sequential(
            nn.Linear(512 + 64, 256), nn.ReLU(inplace=True), nn.Linear(256, action_dim)
        )

    def forward(self, images, goals):
        return self.head(torch.cat([self.backbone(images), self.goal(goals)], dim=-1))


def load_data():
    data = np.load("artifacts/data/typing_single_key_demos.npz")
    images = data["images"].astype(np.float32) / 255.0  # N,2,H,W,3
    images = images.transpose(0, 1, 4, 2, 3).reshape(-1, 6, *images.shape[2:4])
    return (
        torch.from_numpy(images),
        torch.from_numpy(data["goals"]),
        torch.from_numpy(data["actions"]),
    )


def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, goals, actions = load_data()
    policy = TypingBC().to(device)
    n_params = sum(p.numel() for p in policy.parameters())
    opt = torch.optim.AdamW(policy.parameters(), lr=2e-4, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(images, goals, actions), batch_size=32, shuffle=True)
    for epoch in range(150):
        policy.train()
        total = 0.0
        for img, goal, act in loader:
            img, goal, act = img.to(device), goal.to(device), act.to(device)
            loss = nn.functional.mse_loss(policy(img, goal), act)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * img.shape[0]
        if epoch % 20 == 0 or epoch == 149:
            print(f"epoch {epoch} loss {total / len(images):.6f}")
    policy.eval()
    out = Path("artifacts/runs/typing_bc")
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    torch.save({"model": policy.state_dict(), "n_params": n_params},
               out / "checkpoints" / "policy.pt")

    env = AllegroTypingWorld(image_size=64, target="A")
    results = {}
    for letter in LETTERS:
        obs = env.reset(target=letter)
        done = False
        for _ in range(80):
            img = torch.from_numpy(obs["vision"].astype(np.float32) / 255.0)
            img = img.permute(0, 3, 1, 2).reshape(1, 6, 64, 64).to(device)
            goal = torch.from_numpy(obs["next_target"]).float()[None].to(device)
            with torch.no_grad():
                action = policy(img, goal)[0].cpu().numpy()
            obs, reward, done, info = env.step(action)
            if done:
                break
        results[letter] = {"typed": info["typed"], "success": bool(done)}
    successes = sum(v["success"] for v in results.values())
    metrics = {"n_params": n_params, "success": successes, "total": len(LETTERS),
               "per_key": results}
    save_json(out / "metrics.json", metrics)
    print(json.dumps({"n_params": n_params, "success": successes, "total": len(LETTERS)}, indent=2))


if __name__ == "__main__":
    main()
