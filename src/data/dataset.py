"""Image cache, class-balanced batching, and GPU augmentation for ISIC 2020 (224 px).

All 33,126 images are decoded once into a uint8 memmap (N, 224, 224, 3) whose row
order is the row order of the metadata CSV. Splits are lists of row indices, so
every consumer (train / val / cal / test) shares the same cache.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIZE = 224


def image_path(root: Path, isic_id: str) -> Path:
    return Path(root) / "train-image" / "image" / f"{isic_id}.jpg"


def build_cache(root, cache_path) -> Path:
    """Decode every image listed in train-metadata.csv into a uint8 memmap (idempotent)."""
    from PIL import Image
    from tqdm import tqdm

    root, cache_path = Path(root), Path(cache_path)
    df = pd.read_csv(root / "train-metadata.csv")
    shape = (len(df), SIZE, SIZE, 3)
    if cache_path.exists():
        existing = np.load(cache_path, mmap_mode="r")
        if existing.shape == shape and existing.dtype == np.uint8:
            return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
    for i, isic_id in enumerate(tqdm(df["isic_id"], desc="caching images")):
        with Image.open(image_path(root, isic_id)) as im:
            im = im.convert("RGB")
            if im.size != (SIZE, SIZE):
                raise ValueError(f"{isic_id}: unexpected size {im.size}")
            arr[i] = np.asarray(im)
    arr.flush()
    del arr
    tmp.rename(cache_path)
    return cache_path


def load_cache(cache_path) -> np.ndarray:
    return np.load(cache_path, mmap_mode="r")


def split_indices(df: pd.DataFrame, patient_ids) -> np.ndarray:
    """Row indices (sorted) of all images belonging to the given patients."""
    return np.flatnonzero(df["patient_id"].isin(set(patient_ids)).to_numpy())


def balanced_epoch_indices(labels: np.ndarray, rng: np.random.Generator, n: int | None = None) -> np.ndarray:
    """Class-balanced sample with replacement: each draw is positive with prob 0.5."""
    labels = np.asarray(labels)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    n = len(labels) if n is None else n
    is_pos = rng.random(n) < 0.5
    out = np.where(is_pos, rng.choice(pos, n), rng.choice(neg, n))
    return out


def natural_epoch_indices(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return rng.permutation(len(labels))


class BatchLoader:
    """Iterates batches of (uint8 NCHW tensor, float labels, row indices).

    ``indices`` are rows into ``images``/``labels``. sampler: 'balanced' | 'natural' | 'sequential'.
    Deterministic given (seed, epoch). Normalisation/augmentation happen on-device.
    """

    def __init__(self, images, labels, indices, batch_size=32, sampler="sequential",
                 seed=0, epoch_size=None, drop_last=False):
        self.images, self.labels = images, np.asarray(labels)
        self.indices = np.asarray(indices)
        self.batch_size, self.sampler = batch_size, sampler
        self.seed, self.drop_last = seed, drop_last
        self.epoch = 0
        if sampler not in {"balanced", "natural", "sequential"}:
            raise ValueError(sampler)
        if epoch_size is not None and epoch_size < 1:
            raise ValueError("epoch_size must be positive")
        self.epoch_size = len(self.indices) if epoch_size is None else epoch_size
        if sampler != "balanced":
            self.epoch_size = min(self.epoch_size, len(self.indices))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def epoch_rows(self) -> np.ndarray:
        lab = self.labels[self.indices]
        rng = np.random.default_rng([self.seed, self.epoch])
        if self.sampler == "balanced":
            local = balanced_epoch_indices(lab, rng, self.epoch_size)
        elif self.sampler == "natural":
            local = natural_epoch_indices(lab, rng)
        else:
            local = np.arange(len(lab))
        return self.indices[local[:self.epoch_size]]

    def __len__(self) -> int:
        n = self.epoch_size
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self):
        rows = self.epoch_rows()
        for i in range(0, len(rows), self.batch_size):
            r = rows[i : i + self.batch_size]
            if self.drop_last and len(r) < self.batch_size:
                break
            order = np.argsort(r)                       # sorted reads are friendlier to the memmap
            x = np.empty((len(r), SIZE, SIZE, 3), np.uint8)
            x[order] = self.images[r[order]]
            yield (torch.from_numpy(x).permute(0, 3, 1, 2),
                   torch.from_numpy(self.labels[r].astype(np.float32)),
                   torch.from_numpy(r))


def normalize(x_uint8: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x_uint8.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x_uint8.device).view(1, 3, 1, 1)
    return (x_uint8.float() / 255.0 - mean) / std


def augment(x_uint8: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Batch augmentation on-device; returns a normalised float tensor.

    Random flips, rotation (any angle; dermoscopy has no canonical orientation), mild
    scale, brightness/contrast/saturation jitter. Same op set on every sample, random
    parameters per sample.
    """
    dev = x_uint8.device
    B = x_uint8.shape[0]
    g = generator

    def rnd(*shape):
        return torch.rand(*shape, generator=g, device=dev)

    x = x_uint8.float() / 255.0
    # colour jitter: brightness, contrast, saturation in [0.8, 1.2]
    b, c, s = (0.8 + 0.4 * rnd(B, 1, 1, 1) for _ in range(3))
    x = x * b
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * c + m
    gray = x.mean(dim=1, keepdim=True)
    x = ((x - gray) * s + gray).clamp(0, 1)
    # geometric: rotation + flips + scale in one affine warp
    theta = rnd(B) * 2 * math.pi
    scale = 0.9 + 0.2 * rnd(B)
    fx = torch.where(rnd(B) < 0.5, -1.0, 1.0)
    fy = torch.where(rnd(B) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(theta) / scale, torch.sin(theta) / scale
    A = torch.stack([torch.stack([cos * fx, -sin, torch.zeros_like(cos)], 1),
                     torch.stack([sin, cos * fy, torch.zeros_like(cos)], 1)], 1)
    grid = F.affine_grid(A, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    return (x - mean) / std
