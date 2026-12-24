"""Tensor conversion helpers shared by training/eval scripts."""
from __future__ import annotations

import numpy as np
import torch


def pixels_to_tensor(p: np.ndarray, device=None) -> torch.Tensor:
    """Convert [..., H, W, 3] uint8 numpy frames to [..., 3, H, W] float [0,1]."""
    t = torch.from_numpy(np.asarray(p)).float().div_(255.0)
    t = t.movedim(-1, -3).contiguous()
    if device is not None:
        t = t.to(device)
    return t


def image_batch_to_nchw(p: np.ndarray, device=None) -> torch.Tensor:
    """[B,H,W,3] -> [B,3,H,W]."""
    t = torch.from_numpy(np.asarray(p)).float().div_(255.0).permute(0, 3, 1, 2).contiguous()
    if device is not None:
        t = t.to(device)
    return t
