"""Configuration and distributed-runtime helpers.

The project uses YAML files plus a small set of CLI overrides.  The goal is to
keep the research code dependency-light (no Hydra) while still making every
stage reproducible from a config file.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import yaml


class AttrDict(dict):
    """Dictionary with recursive attribute access."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _to_attr(obj: Any) -> Any:
    if isinstance(obj, dict):
        return AttrDict({k: _to_attr(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_attr(v) for v in obj]
    return obj


def to_plain(obj: Any) -> Any:
    """Recursively convert AttrDicts (and nested mappings) to plain Python."""
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    return obj


def load_config(path: str | Path) -> AttrDict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = _to_attr(raw)
    cfg["_config_path"] = str(path)
    return cfg


def set_by_path(cfg: Dict[str, Any], dotted: str, value: str) -> None:
    """Set a nested key from a CLI `key=value` pair, parsing YAML values."""
    parts = dotted.split(".")
    cur: Dict[str, Any] = cfg
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    try:
        parsed = yaml.safe_load(value)
    except yaml.YAMLError:
        parsed = value
    cur[parts[-1]] = parsed


def parse_args(description: str = "", add_config: bool = True) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    if add_config:
        parser.add_argument("--config", type=str, default=None, help="YAML config file")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, help="auto|cpu|cuda")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a nested config key; may be repeated.",
    )
    return parser.parse_args()


def resolve_config(args: argparse.Namespace) -> AttrDict:
    if args.config is None:
        raise SystemExit("--config is required for this script")
    cfg = load_config(args.config)
    for pair in args.override:
        if "=" not in pair:
            raise SystemExit(f"bad override (expected key=value): {pair}")
        k, v = pair.split("=", 1)
        set_by_path(cfg, k, v)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.device is not None:
        cfg["device"] = args.device
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    return cfg


def cfg_value(cfg: Any, path: str, default: Any = None) -> Any:
    cur = cfg
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def pick_device(cfg: Any, rank: int = 0) -> torch.device:
    requested = str(cfg_value(cfg, "device", "auto")).lower()
    cuda_available = torch.cuda.is_available()
    if requested == "auto":
        device = torch.device("cuda" if cuda_available else "cpu")
    elif requested.startswith("cuda"):
        if not cuda_available:
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is False. "
                "Check driver/device passthrough, or run with --device cpu / --device auto."
            )
        device = torch.device(requested)
    elif requested == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(f"unknown device {requested!r}")
    if device.type == "cuda" and torch.cuda.device_count() > 1 and ":" not in str(device):
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"cuda:{local_rank}")
    return device


def init_distributed(cfg: Any) -> Tuple[int, int, int, bool]:
    """Initialise torch.distributed when launched via torchrun.

    Returns (rank, world_size, local_rank, distributed).  With one process this
    is a no-op, so the same scripts run on a laptop and on a multi-GPU node.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return 0, 1, 0, False
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    use_cuda = torch.cuda.is_available() and str(cfg_value(cfg, "device", "auto")).lower() != "cpu"
    backend = "nccl" if use_cuda else "gloo"
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend=backend)
    if use_cuda:
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank, True


def barrier() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
