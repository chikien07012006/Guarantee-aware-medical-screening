"""Baseline classification losses. All take logits (B,) and float labels (B,)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def bce(logits, y):
    return F.binary_cross_entropy_with_logits(logits, y)


def weighted_bce(logits, y, pos_weight: float):
    pw = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)


def focal(logits, y, gamma: float = 2.0, alpha: float = 0.5):
    """Binary focal loss (Lin et al. 2017). alpha=0.5 means no class re-weighting."""
    ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * y + (1 - p) * (1 - y)
    a_t = alpha * y + (1 - alpha) * (1 - y)
    return (2 * a_t * (1 - p_t) ** gamma * ce).mean()      # factor 2 keeps scale equal to BCE at gamma=0


def make_loss(name: str, pos_weight: float | None = None, gamma: float = 2.0):
    if name == "bce":
        return bce
    if name == "wbce":
        if pos_weight is None:
            raise ValueError("wbce needs pos_weight")
        return lambda l, y: weighted_bce(l, y, pos_weight)
    if name == "focal":
        return lambda l, y: focal(l, y, gamma=gamma)
    raise ValueError(f"unknown loss {name!r}")
