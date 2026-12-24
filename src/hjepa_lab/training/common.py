"""Shared runtime utilities for the training scripts."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from hjepa_lab.config import init_distributed, pick_device
from hjepa_lab.utils.logging import MetricLogger, count_parameters, load_checkpoint, save_checkpoint
from hjepa_lab.utils.seed import set_seed


@dataclass
class Runtime:
    rank: int
    world_size: int
    local_rank: int
    distributed: bool
    device: torch.device
    is_main: bool


def setup_runtime(cfg: Any) -> Runtime:
    rank, world_size, local_rank, distributed = init_distributed(cfg)
    device = pick_device(cfg, rank)
    seed = int(cfg.get("seed", 0))
    set_seed(seed + rank)
    # Avoid excessive CPU thread oversubscription during multi-process smoke runs.
    threads = int(cfg.get("num_threads", 0) or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    elif device.type == "cpu":
        torch.set_num_threads(max(1, min(32, os.cpu_count() or 1)))
    return Runtime(rank, world_size, local_rank, distributed, device, rank == 0)


def wrap_model(model: nn.Module, runtime: Runtime) -> nn.Module:
    if not runtime.distributed:
        return model
    if runtime.device.type == "cuda":
        return DDP(
            model,
            device_ids=[runtime.local_rank],
            output_device=runtime.local_rank,
            find_unused_parameters=False,
        )
    return DDP(model, find_unused_parameters=False)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def make_optimizer(model: nn.Module, lr: float, weight_decay: float = 0.01, betas=(0.9, 0.95)):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)


def make_scheduler(optimizer, max_steps: int, warmup_steps: int = 0, min_lr_ratio: float = 0.05):
    max_steps = max(1, int(max_steps))
    warmup_steps = max(0, min(int(warmup_steps), max_steps - 1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, max_steps - warmup_steps - 1))
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def autocast_ctx(device: torch.device, enabled: bool):
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def reduce_mean(value: float, runtime: Runtime) -> float:
    # Custom metric all-reduce is deliberately disabled: with CPU/gloo DDP it
    # can interleave with DDP's gradient collectives.  Metrics are logged from
    # rank 0; gradient sync is handled by DDP itself.
    return float(value)


def save_stage_checkpoint(
    model: nn.Module,
    runtime: Runtime,
    path: str | Path,
    metrics: Optional[Dict[str, Any]] = None,
    **extra: Any,
) -> None:
    if runtime.is_main:
        save_checkpoint(path, unwrap_model(model), metrics=metrics or {}, **extra)


def load_stage_checkpoint(
    model: nn.Module,
    path: str | Path,
    device: torch.device,
    strict: bool = True,
) -> Dict[str, Any]:
    return load_checkpoint(path, model, strict=strict, map_location=device)


def load_partial(model: nn.Module, path: str | Path, device: torch.device, strict: bool = False) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    result = model.load_state_dict(state, strict=strict)
    print(f"[load_partial] {path}: missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}")
    if result.missing_keys:
        print("  missing:", result.missing_keys[:8], "..." if len(result.missing_keys) > 8 else "")
    if result.unexpected_keys:
        print("  unexpected:", result.unexpected_keys[:8], "..." if len(result.unexpected_keys) > 8 else "")
    return ckpt if isinstance(ckpt, dict) else {"model": state}


def generated_metrics_path(logger: MetricLogger) -> Path:
    return logger.log_dir / "metrics.jsonl"


def summary(model: nn.Module, name: str = "model") -> None:
    total = count_parameters(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{name}] parameters={total:,} trainable={trainable:,}")


def print_runtime(runtime: Runtime, name: str) -> None:
    if runtime.is_main:
        print(
            f"[{name}] rank={runtime.rank}/{runtime.world_size} "
            f"device={runtime.device} distributed={runtime.distributed}"
        )
