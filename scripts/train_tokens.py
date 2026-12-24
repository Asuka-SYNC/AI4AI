#!/usr/bin/env python
"""Train a latent VQ tokenizer and a slow macro-action token controller."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from hjepa_lab.config import parse_args, resolve_config, pick_device, to_plain
from hjepa_lab.data.collect import TrajectoryDataset
from hjepa_lab.models.factory import build_hierarchy, build_token_controller
from hjepa_lab.models.token_controller import LatentVQ, actions_to_macro_classes
from hjepa_lab.utils.logging import MetricLogger, count_parameters
from hjepa_lab.utils.seed import set_seed
from hjepa_lab.utils.tensor import image_batch_to_nchw


def pixels_to_tensor(p: np.ndarray) -> torch.Tensor:
    # [B, T, H, W, 3] -> [B, T, 3, H, W]
    return torch.from_numpy(p).float().div_(255.0).permute(0, 1, 4, 2, 3).contiguous()


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    device = pick_device(cfg)
    set_seed(int(cfg.get("seed", 0)))
    threads = int(cfg.get("num_threads", 0) or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/smoke")) / "tokens"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(to_plain(cfg), f, sort_keys=False)
    logger = MetricLogger(run_dir / "logs", use_tensorboard=bool(cfg.get("tensorboard", False)))
    print(f"[train_tokens] device={device}")

    ds_cfg = cfg.data
    train_ds = TrajectoryDataset(ds_cfg.train_path, max_episodes=ds_cfg.get("max_train_episodes"))
    val_ds = TrajectoryDataset(ds_cfg.val_path, max_episodes=ds_cfg.get("max_val_episodes"))
    tc = cfg.get("token_controller", {})
    tt = cfg.get("token_train", {})
    n_tokens = int(tc.get("n_tokens", 4))
    codebook_size = int(tc.get("codebook_size", 64))
    plan_len = int(tc.get("plan_len", 4))
    stride = int(cfg.get("hierarchy", {}).get("stride", 4))
    batch_size = int(tt.get("batch_size", 32))
    lr = float(tt.get("lr", 5e-4))
    wd = float(tt.get("weight_decay", 0.01))
    grad_clip = float(tt.get("grad_clip", 1.0))
    log_every = int(tt.get("log_every", 20))
    save_every = int(tt.get("save_every", 100))

    world_path = Path(tt.get("world_model", Path(cfg.get("run_dir", "artifacts/runs/smoke")) / "hjepa/checkpoints/best.pt"))
    if not world_path.exists():
        raise FileNotFoundError(f"world model checkpoint not found: {world_path}")
    world = build_hierarchy(cfg, action_dim=train_ds.action_dim, image_size=train_ds.image_size)
    ckpt = torch.load(world_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    res = world.load_state_dict(state, strict=False)
    print(f"[train_tokens] loaded world model: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
    world.to(device).eval()
    for p in world.parameters():
        p.requires_grad_(False)

    embed_dim = int(cfg.get("model", {}).get("embed_dim", 128))
    vq = LatentVQ(latent_dim=embed_dim, n_tokens=n_tokens, num_codes=codebook_size).to(device)
    print(f"[train_tokens] VQ parameters={count_parameters(vq):,}")
    vq_steps = int(tt.get("vq_max_steps", 200))
    vq_opt = torch.optim.AdamW(vq.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(int(cfg.get("seed", 0)))

    @torch.no_grad()
    def encode_frames(pixels_np):
        x = pixels_to_tensor(pixels_np).to(device)
        return world.level1.encode(x)  # [B, T, D]

    for step in range(1, vq_steps + 1):
        b = train_ds.sample_clip(batch_size, 2, rng)
        z = encode_frames(b["pixels"]).reshape(-1, embed_dim)
        out = vq(z)
        loss = out["recon_loss"] + out["vq_loss"]
        vq_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vq.parameters(), grad_clip)
        vq_opt.step()
        if step % log_every == 0 or step == 1:
            metrics = {"vq/loss": float(loss.detach().cpu()), "vq/recon": float(out["recon_loss"].detach().cpu()), "vq/code": float(out["vq_loss"].detach().cpu())}
            logger.log(metrics, step)
            if step == 1 or step % (log_every * 5) == 0:
                print(f"[vq] step {step}/{vq_steps} loss={metrics['vq/loss']:.4f} recon={metrics['vq/recon']:.4f}")
        if step % save_every == 0:
            torch.save({"model": vq.state_dict(), "step": step}, run_dir / "checkpoints" / "vq_last.pt")
    torch.save({"model": vq.state_dict(), "step": vq_steps}, run_dir / "checkpoints" / "vq_last.pt")
    vq.eval()

    controller = build_token_controller(cfg, codebook_size=codebook_size, n_tokens=n_tokens).to(device)
    print(f"[train_tokens] token controller parameters={count_parameters(controller):,}")
    controller_steps = int(tt.get("controller_max_steps", 200))
    opt = torch.optim.AdamW(controller.parameters(), lr=lr, weight_decay=wd)
    frames = plan_len * stride + 1
    best_acc = 0.0

    def make_batch(rng_, success_only=True, ds=None):
        ds = ds or train_ds
        b = ds.sample_clip(batch_size, frames, rng_, success_only=success_only)
        actions = torch.from_numpy(b["actions"]).float().to(device)  # [B, plan_len*stride, A]
        chunks = actions.reshape(batch_size, plan_len, stride, actions.shape[-1])
        macro = actions_to_macro_classes(chunks)  # [B, plan_len]
        with torch.no_grad():
            proprio_state = torch.from_numpy(np.asarray(b["states"])[:, 0, 6:10]).float().to(device).unsqueeze(1)
            proprio_goal = torch.zeros_like(proprio_state)
            z1_state = world.level1.encode(pixels_to_tensor(b["pixels"][:, :1]).to(device), proprio_state)[:, 0]  # [B,D]
            z1_goal = world.level1.encode(image_batch_to_nchw(b["goals"], device=device).unsqueeze(1), proprio_goal)[:, 0]
            state_tokens = vq.tokenize(z1_state)
            goal_tokens = vq.tokenize(z1_goal)
            prompt = controller.make_prompt(state_tokens, goal_tokens)
        return prompt, macro

    def eval_acc(batches=2):
        controller.eval()
        accs = []
        with torch.no_grad():
            for _ in range(batches):
                prompt, macro = make_batch(np.random.default_rng(98765), success_only=True, ds=val_ds)
                logits = controller(prompt, macro)
                pred = logits.argmax(dim=-1)
                accs.append(float((pred == macro).float().mean().cpu()))
        controller.train()
        return float(np.mean(accs))

    for step in range(1, controller_steps + 1):
        controller.train()
        prompt, macro = make_batch(rng, success_only=True)
        logits = controller(prompt, macro)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), macro.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(controller.parameters(), grad_clip)
        opt.step()
        if step % log_every == 0 or step == 1:
            acc = float((logits.argmax(dim=-1) == macro).float().mean().detach().cpu())
            val_acc_now = eval_acc(batches=2)
            metrics = {"token/loss": float(loss.detach().cpu()), "token/train_acc": acc, "token/val_acc": val_acc_now}
            logger.log(metrics, step)
            if step == 1 or step % (log_every * 5) == 0:
                print(f"[token] step {step}/{controller_steps} loss={metrics['token/loss']:.4f} train_acc={acc:.3f} val_acc={val_acc_now:.3f}")
        if step % save_every == 0:
            acc = eval_acc()
            if acc > best_acc:
                best_acc = acc
                torch.save({"model": controller.state_dict(), "vq": vq.state_dict(), "step": step, "val_acc": acc}, run_dir / "checkpoints" / "token_controller_best.pt")
    acc = eval_acc(batches=4)
    torch.save({"model": controller.state_dict(), "vq": vq.state_dict(), "step": controller_steps, "val_acc": acc}, run_dir / "checkpoints" / "token_controller_last.pt")
    if acc > best_acc:
        torch.save({"model": controller.state_dict(), "vq": vq.state_dict(), "step": controller_steps, "val_acc": acc}, run_dir / "checkpoints" / "token_controller_best.pt")
        best_acc = acc
    logger.log({"event": "done", "vq_steps": vq_steps, "controller_steps": controller_steps, "val_acc": best_acc}, step=controller_steps)
    logger.close()
    print(f"done: {run_dir} (macro-action token accuracy {best_acc:.3f})")


if __name__ == "__main__":
    main()
