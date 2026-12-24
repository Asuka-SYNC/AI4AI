#!/usr/bin/env python
"""Train an action-free or action-conditioned JEPA world model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
    # [B, T, H, W, 3] uint8 -> [B, T, 3, H, W] float in [0, 1]
    return torch.from_numpy(p).float().div_(255.0).permute(0, 1, 4, 2, 3).contiguous()


def sample_batch(ds: TrajectoryDataset, rng: np.random.Generator, batch_size: int, frames: int):
    b = ds.sample_clip(batch_size, frames, rng)
    pixels = pixels_to_tensor(b["pixels"])
    actions = torch.from_numpy(b["actions"]).float()
    states = torch.from_numpy(b["states"]).float()
    return b, pixels, actions, states


def eval_loss(model, ds, device, rng, batch_size, frames, use_actions, batches=2):
    model.eval()
    totals = {}
    with torch.no_grad():
        for _ in range(batches):
            _, pixels, actions, states = sample_batch(ds, rng, batch_size, frames)
            pixels = pixels.to(device)
            actions = actions.to(device)
            states = states.to(device)
            proprio = states[..., 6:10]
            out = model(pixels, actions if use_actions else None, states, proprio)
            for k, v in out.items():
                if k in ("latent_dim",):
                    continue
                totals[k] = totals.get(k, 0.0) + float(v.detach().cpu())
    for k in totals:
        totals[k] /= batches
    model.train()
    return totals


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    runtime = setup_runtime(cfg)
    print_runtime(runtime, "train_jepa")
    mode = str(cfg.get("mode", "action_conditioned"))
    use_actions = mode != "action_free"
    if mode not in ("action_free", "action_conditioned"):
        raise ValueError(f"unknown jepa mode {mode!r}")

    run_dir = Path(cfg.get("run_dir", "artifacts/runs/smoke")) / f"jepa_{mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if runtime.is_main:
        with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(to_plain(cfg), f, sort_keys=False)
    logger = MetricLogger(run_dir / "logs", use_tensorboard=bool(cfg.get("tensorboard", False))) if runtime.is_main else None

    ds_cfg = cfg.data
    train_ds = TrajectoryDataset(ds_cfg.train_path, max_episodes=ds_cfg.get("max_train_episodes"))
    val_ds = TrajectoryDataset(ds_cfg.val_path, max_episodes=ds_cfg.get("max_val_episodes"))
    frames = int(ds_cfg.get("frames", 4))
    batch_size = int(cfg.get("batch_size", 32))
    train_cfg = cfg.get("jepa_train", cfg.get("train", {}))
    max_steps = int(train_cfg.get("max_steps", 500))
    log_every = int(train_cfg.get("log_every", 20))
    eval_every = int(train_cfg.get("eval_every", 100))
    save_every = int(train_cfg.get("save_every", 250))
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    warmup_steps = int(train_cfg.get("warmup_steps", 0))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.05))

    model = build_jepa(
        cfg,
        action_dim=train_ds.action_dim,
        image_size=train_ds.image_size,
        use_actions=use_actions,
        with_idm=False,
    )
    init_ckpt = cfg.get("init_checkpoint", None)
    if init_ckpt:
        if Path(init_ckpt).exists():
            load_partial(model, init_ckpt, torch.device("cpu"), strict=False)
        elif runtime.is_main:
            print(f"[warn] init checkpoint not found, training from scratch: {init_ckpt}")
    model.to(runtime.device)
    model = wrap_model(model, runtime)
    unwrapped = unwrap_model(model)
    if runtime.is_main:
        summary(unwrapped, f"jepa_{mode}")
    optimizer = make_optimizer(model, lr=lr, weight_decay=weight_decay)
    scheduler = make_scheduler(optimizer, max_steps=max_steps, warmup_steps=warmup_steps, min_lr_ratio=min_lr_ratio)
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + runtime.rank)
    val_rng = np.random.default_rng(12345)
    best_val = float("inf")

    if runtime.is_main and logger is not None:
        logger.log(
            {
                "event": "start",
                "mode": mode,
                "parameters": sum(p.numel() for p in unwrapped.parameters()),
                "device": str(runtime.device),
                "world_size": runtime.world_size,
                "use_actions": use_actions,
            },
            step=0,
        )

    for step in range(1, max_steps + 1):
        model.train()
        _, pixels, actions, states = sample_batch(train_ds, rng, batch_size, frames)
        pixels = pixels.to(runtime.device, non_blocking=True)
        actions = actions.to(runtime.device, non_blocking=True)
        states = states.to(runtime.device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(runtime.device, bool(cfg.get("amp", False))):
            proprio = states[..., 6:10]
            out = model(pixels, actions if use_actions else None, states, proprio)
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
                "train/reg_loss": reduce_mean(float(out["reg_loss"].detach().cpu()), runtime),
                "train/state_loss": reduce_mean(float(out.get("state_loss", torch.tensor(0.0)).detach().cpu()), runtime),
                "train/grad_norm": reduce_mean(float(grad_norm), runtime),
                "train/lr": optimizer.param_groups[0]["lr"],
            }
            if runtime.is_main and logger is not None:
                logger.log(metrics, step)
                if step == 1 or step % (log_every * 5) == 0:
                    print(
                        f"[{mode}] step {step}/{max_steps} loss={metrics['train/loss']:.4f} "
                        f"pred={metrics['train/pred_loss']:.4f} reg={metrics['train/reg_loss']:.4f} "
                        f"lr={metrics['train/lr']:.2e}"
                    )

        if step % eval_every == 0 or step == max_steps:
            val_metrics = eval_loss(model, val_ds, runtime.device, val_rng, batch_size, frames, use_actions, batches=2)
            with torch.no_grad():
                _, pv, av, sv = sample_batch(val_ds, np.random.default_rng(777), batch_size, frames)
                pv = pv.to(runtime.device)
                z = unwrapped.encode(pv[:, :-1])
                latent_std = float(z.std(dim=(0, 1)).mean().detach().cpu())
            if runtime.is_main and logger is not None:
                metrics = {f"val/{k}": reduce_mean(v, runtime) for k, v in val_metrics.items()}
                metrics["val/latent_std"] = reduce_mean(latent_std, runtime)
                logger.log(metrics, step)
            if runtime.is_main and val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                save_stage_checkpoint(
                    unwrapped,
                    runtime,
                    run_dir / "checkpoints" / "best.pt",
                    metrics={f"val/{k}": v for k, v in val_metrics.items()},
                    step=step,
                    mode=mode,
                )
            if runtime.is_main:
                print(f"[{mode}] val step {step}: {json.dumps({k: round(float(v), 4) for k, v in val_metrics.items()})}")

        if step % save_every == 0 and runtime.is_main:
            save_stage_checkpoint(unwrapped, runtime, run_dir / "checkpoints" / "last.pt", step=step, mode=mode)

    if runtime.is_main:
        save_stage_checkpoint(unwrapped, runtime, run_dir / "checkpoints" / "last.pt", step=max_steps, mode=mode)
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
