#!/usr/bin/env python
"""Collect a small pixel-world dataset (expert + random exploration)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hjepa_lab.data.collect import collect_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="artifacts/data/train.npz")
    p.add_argument("--num-expert", type=int, default=64)
    p.add_argument("--num-random", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--action-noise", type=float, default=0.03)
    p.add_argument("--image-size", type=int, default=48)
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--task", type=str, default="push")
    p.add_argument("--block-target-min", type=float, default=0.18)
    p.add_argument("--block-target-max", type=float, default=0.35)
    args = p.parse_args()
    meta = collect_dataset(
        num_expert=args.num_expert,
        num_random=args.num_random,
        out_path=args.out,
        seed=args.seed,
        action_noise=args.action_noise,
        image_size=args.image_size,
        max_steps=args.max_steps,
        task=args.task,
        block_target_min=args.block_target_min,
        block_target_max=args.block_target_max,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
