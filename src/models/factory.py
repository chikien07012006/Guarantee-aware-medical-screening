"""Backbones: ImageNet-pretrained timm models with a single-logit head."""

from __future__ import annotations

import timm
import torch

BACKBONES = {
    "resnet50": "resnet50",
    "vit_s16": "vit_small_patch16_224",
}


def create_model(backbone: str, pretrained: bool = True) -> torch.nn.Module:
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}; choose from {sorted(BACKBONES)}")
    return timm.create_model(BACKBONES[backbone], pretrained=pretrained, num_classes=1)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
