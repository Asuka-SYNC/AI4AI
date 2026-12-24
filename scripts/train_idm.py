#!/usr/bin/env python
"""Semi-supervised IDM-JEPA training with sparse action labels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from hjepa_lab.config import parse_args, resolve_config, to_plain
from hjepa_lab.data.collect import TrajectoryDataset
from hjepa_lab.models.factory import build_jepa
from hjepa_lab.training.common import (
    autocast_ctx,
    load_partial,
    make_optimizer,
    make_scheduler,
    print_runtime,
    reduce_mean,
    save_stage_checkpoint,
    setup_runtime,
    summary,
    unwrap_model,
    wrap_model,
)
from hjepa_lab.utils.logging import MetricLogger


def pixels_to_tensor(p: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(p).float().div_(255.0).permute(0, 1, 4, 2, 3).contiguous()


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    runtime = setup_runtime(cfg)
    print_runtime(runtime, "train_idm")
    run_dir = Path(cfg.get("run_dir", "artifacts/runs/smoke")) / "idm_jepa"
    run_dir.mkdir(parents=True, exist_ok=True)
    if runtime.is_main:
        with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(to_plain(cfg), f, sort_keys=False)
    logger = MetricLogger(run_dir / "logs", use_tensorboard=bool(cfg.get("tensorboard", False))) if runtime.is_main else None
    ds_cfg = cfg.data
    train_ds = TrajectoryDataset(ds_cfg.train_path, max_episodes=ds_cfg.get("max_train_episodes"))
    val_ds = TrajectoryDataset(ds_cfg.val_path, max_episodes=ds_cfg.get("max_val_episodes"))
    frames = int(ds_cfg.get("frames", 4))
    tc = cfg.get("idm_train", {})
    batch_size = int(tc.get("batch_size", cfg.get("batch_size", 16)))
    max_steps = int(tc.get("max_steps", 200))
    log_every = int(tc.get("log_every", 20))
    eval_every = int(tc.get("eval_every", 100))
    save_every = int(tc.get("save_every", 100))
    lr = float(tc.get("lr", 5e-4))
    wd = float(tc.get("weight_decay", 0.01))
    grad_clip = float(tc.get("grad_clip", 1.0))
    warmup = int(tc.get("warmup_steps", 0))
    min_lr_ratio = float(tc.get("min_lr_ratio", 0.05))
    label_frac = float(tc.get("label_frac", 0.05))

    model = build_jepa(cfg, action_dim=train_ds.action_dim, image_size=train_ds.image_size, use_actions=True, with_idm=True)
    init_ckpt = cfg.get("idm", {}).get("init_checkpoint", None)
    if init_ckpt:
        if Path(init_ckpt).exists():
            load_partial(model, init_ckpt, torch.device("cpu"), strict=False)
        elif runtime.is_main:
            print(f"[warn] IDM init checkpoint missing: {init_ckpt}")
    model.to(runtime.device)
    model = wrap_model(model, runtime)
    unwrapped = unwrap_model(model)
    if runtime.is_main:
        summary(unwrapped, "idm_jepa")
    optimizer = make_optimizer(model, lr=lr, weight_decay=wd)
    scheduler = make_scheduler(optimizer, max_steps=max_steps, warmup_steps=warmup, min_lr_ratio=min_lr_ratio)
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + runtime.rank)
    val_rng = np.random.default_rng(13579)

    def sample(rng_):
        b = train_ds.sample_clip(batch_size, frames, rng_)
        return b, pixels_to_tensor(b["pixels"]), torch.from_numpy(b["actions"]).float(), torch.from_numpy(b["states"]).float()

    def eval_metrics(batches=2):
        model.eval()
        totals = {}
        with torch.no_grad():
            for _ in range(batches):
                b = val_ds.sample_clip(batch_size, frames, val_rng)
                pixels = pixels_to_tensor(b["pixels"]).to(runtime.device)
                actions = torch.from_numpy(b["actions"]).float().to(runtime.device)
                states = torch.from_numpy(b["states"]).float().to(runtime.device)
                proprio = states[..., 6:10]
                mask = torch.ones(actions.shape[:2], dtype=torch.bool, device=runtime.device)
                out = model(pixels, actions, mask, states, proprio)
                for k, v in out.items():
                    if k == "label_rate":
                        continue
                    totals[k] = totals.get(k, 0.0) + float(v.detach().cpu())
        for k in totals:
            totals[k] /= batches
        model.train()
        return totals

    best_val = float("inf")
    if runtime.is_main and logger is not None:
        logger.log({"event": "start", "label_frac": label_frac, "parameters": sum(p.numel() for p in unwrapped.parameters())}, step=0)

    for step in range(1, max_steps + 1):
        model.train()
        _, pixels, actions, states = sample(rng)
        pixels = pixels.to(runtime.device)
        actions = actions.to(runtime.device)
        states = states.to(runtime.device)
        proprio = states[..., 6:10]
        mask = torch.rand(actions.shape[:2], device=runtime.device) < label_frac
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(runtime.device, bool(cfg.get("amp", False))):
            out = model(pixels, actions, mask, states, proprio)
            loss = out["loss"]
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        unwrapped.update_target()

        if step % log_every == 0 or step == 1:
            metrics = {
                "train/loss": reduce_mean(float(loss.detach().cpu()), runtime),
                "train/pred_loss": reduce_mean(float(out["pred_loss"].detach().cpu()), runtime),
                "train/idm_loss": reduce_mean(float(out["idm_loss"].detach().cpu()), runtime),
                "train/label_rate": reduce_mean(float(out["label_rate"].detach().cpu()), runtime),
                "train/state_loss": reduce_mean(float(out["state_loss"].detach().cpu()), runtime),
                "train/lr": optimizer.param_groups[0]["lr"],
            }
            if runtime.is_main and logger is not None:
                logger.log(metrics, step)
                if step == 1 or step % (log_every * 5) == 0:
                    print(
                        f"[idm] step {step}/{max_steps} loss={metrics['train/loss']:.4f} "
                        f"idm={metrics['train/idm_loss']:.4f} labels={metrics['train/label_rate']:.3f}"
                    )

        if step % eval_every == 0 or step == max_steps:
            val_metrics = eval_metrics()
            if runtime.is_main and logger is not None:
                logger.log({f"val/{k}": reduce_mean(v, runtime) for k, v in val_metrics.items()}, step)
            if runtime.is_main and val_metrics["idm_loss"] < best_val:
                best_val = val_metrics["idm_loss"]
                save_stage_checkpoint(unwrapped, runtime, run_dir / "checkpoints" / "best.pt", metrics={f"val/{k}": v for k, v in val_metrics.items()}, step=step)
            if runtime.is_main:
                print(f"[idm] val step {step}: {json.dumps({k: round(float(v), 4) for k, v in val_metrics.items()})}")

        if step % save_every == 0 and runtime.is_main:
            save_stage_checkpoint(unwrapped, runtime, run_dir / "checkpoints" / "last.pt", step=step)

    if runtime.is_main:
        save_stage_checkpoint(unwrapped, runtime, run_dir / "checkpoints" / "last.pt", step=max_steps)
        if logger is not None:
            logger.log({"event": "done", "best_val": best_val, "steps": max_steps}, step=max_steps)
            logger.close()
    if runtime.distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if runtime.is_main:
        print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
