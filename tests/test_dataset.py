from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.dataset import (
    BatchLoader, SIZE, augment, balanced_epoch_indices, image_path, load_cache, normalize, split_indices,
)
from src.data.split import make_split

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cache/isic224_u8.npy"
CSV = ROOT / "data/isic2020/train-metadata.csv"


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 400
    labels = (rng.random(n) < 0.05).astype(int)          # ~5% positives
    images = rng.integers(0, 256, (n, SIZE, SIZE, 3), dtype=np.uint8)
    return images, labels


def test_balanced_sampler_is_balanced(toy):
    _, labels = toy
    idx = balanced_epoch_indices(labels, np.random.default_rng(0), 20000)
    assert labels[idx].mean() == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("sampler", ["balanced", "natural", "sequential"])
def test_loader_shapes_and_epoch_size(toy, sampler):
    images, labels = toy
    ld = BatchLoader(images, labels, np.arange(400), batch_size=32, sampler=sampler, seed=1, epoch_size=320)
    batches = list(ld)
    assert len(batches) == len(ld) == 10
    x, y, r = batches[0]
    assert x.shape == (32, 3, SIZE, SIZE) and x.dtype == torch.uint8 and y.dtype == torch.float32
    assert torch.equal(x[0].permute(1, 2, 0), torch.from_numpy(images[r[0].item()]))   # rows map to images
    assert np.array_equal(y.numpy(), labels[r.numpy()])


def test_loader_batches_are_balanced_in_expectation(toy):
    images, labels = toy
    ld = BatchLoader(images, labels, np.arange(400), batch_size=64, sampler="balanced", seed=0, epoch_size=6400)
    ys = torch.cat([y for _, y, _ in ld])
    assert ys.mean().item() == pytest.approx(0.5, abs=0.03)


def test_loader_is_deterministic_per_epoch_and_varies_across_epochs(toy):
    images, labels = toy
    mk = lambda: BatchLoader(images, labels, np.arange(400), 32, "balanced", seed=3)
    a, b = mk(), mk()
    assert np.array_equal(a.epoch_rows(), b.epoch_rows())
    b.set_epoch(1)
    assert not np.array_equal(a.epoch_rows(), b.epoch_rows())


def test_loader_only_yields_requested_rows(toy):
    images, labels = toy
    subset = np.arange(100, 180)
    for sampler in ("balanced", "natural", "sequential"):
        ld = BatchLoader(images, labels, subset, 16, sampler, seed=0)
        seen = np.concatenate([r.numpy() for _, _, r in ld])
        assert set(seen) <= set(subset), sampler
    nat = np.concatenate([r.numpy() for _, _, r in BatchLoader(images, labels, subset, 16, "natural")])
    assert sorted(nat) == list(subset)                  # natural = permutation, each row exactly once


def test_augment_shape_range_and_randomness():
    x = torch.randint(0, 256, (8, 3, SIZE, SIZE), dtype=torch.uint8)
    g = torch.Generator().manual_seed(0)
    a = augment(x, g)
    assert a.shape == (8, 3, SIZE, SIZE) and torch.isfinite(a).all()
    assert a.min() >= -2.2 and a.max() <= 2.7                     # ImageNet-normalised range
    assert not torch.allclose(a, normalize(x))
    g.manual_seed(0)
    assert torch.equal(augment(x, g), a)                          # reproducible with a generator
    assert not torch.equal(augment(x, g), a)


def test_augment_identity_like_statistics():
    """Augmentation must not shift the overall pixel statistics wildly."""
    x = torch.full((16, 3, SIZE, SIZE), 128, dtype=torch.uint8)
    a = augment(x, torch.Generator().manual_seed(1))
    assert abs(a.mean().item() - normalize(x).mean().item()) < 0.5


# ---------- real data ----------
needs_data = pytest.mark.skipif(not (CACHE.exists() and CSV.exists()), reason="ISIC data/cache not present")


@needs_data
def test_cache_matches_source_jpegs():
    from PIL import Image
    df = pd.read_csv(CSV)
    cache = load_cache(CACHE)
    assert cache.shape == (len(df), SIZE, SIZE, 3) and cache.dtype == np.uint8
    for i in np.random.default_rng(0).choice(len(df), 25, replace=False):
        with Image.open(image_path(ROOT / "data/isic2020", df.isic_id[i])) as im:
            assert np.array_equal(np.asarray(im.convert("RGB")), cache[i])
    assert cache[::997].reshape(len(cache[::997]), -1).max(axis=1).min() > 0      # no all-black (unwritten) rows


@needs_data
def test_train_loader_never_touches_other_splits():
    df = pd.read_csv(CSV)
    split, counts = make_split(df, seed=0)
    idx = {k: split_indices(df, v) for k, v in split.items()}
    assert sum(len(v) for v in idx.values()) == len(df)
    for a in idx:
        for b in idx:
            if a < b:
                assert not set(idx[a]) & set(idx[b])
    cache = load_cache(CACHE)
    ld = BatchLoader(cache, df.target.to_numpy(), idx["train"], 32, "balanced", seed=0)
    seen = np.concatenate([r.numpy() for _, _, r in ld])
    train_patients = set(split["train"])
    assert set(df.patient_id.iloc[seen]) <= train_patients
    assert df.target.to_numpy()[seen].mean() == pytest.approx(0.5, abs=0.03)
