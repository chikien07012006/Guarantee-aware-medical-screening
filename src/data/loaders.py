import hashlib
import os
import random
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from .manifest import read_json, verify_manifest
from .splits import SPLITS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def image_transform(image_size: int, augment: bool) -> transforms.Compose:
    operations = [transforms.Resize((image_size, image_size), antialias=True)]
    if augment:
        operations.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ])
    operations.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(operations)


class ISICDataset(Dataset):
    def __init__(self, rows: list[dict], image_dir: Path, transform: transforms.Compose):
        self.rows = rows
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        path = self.image_dir / row["image_path"]
        encoded = path.read_bytes()
        if hashlib.sha256(encoded).hexdigest() != row["sha256"]:
            raise ValueError(f"JPEG checksum differs from the frozen manifest for {path}")
        with Image.open(BytesIO(encoded), formats=("JPEG",)) as image:
            pixels = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return {
            "image": pixels,
            "label": torch.tensor(row["label"], dtype=torch.float32),
            "image_id": row["image_id"],
            "patient_id": row["patient_id"],
        }


def make_loaders(
    config: dict, *, calibration_fraction: float | None = None,
) -> dict[str, DataLoader]:
    data, settings = config["data"], config["loader"]
    directory = Path(data["manifest_dir"])
    rows, _ = verify_manifest(directory, config=config, require_images=True)
    if calibration_fraction is not None:
        sweep = read_json(directory / "calibration_sweep.json")
        candidates = {entry["fraction"]: entry["patient_ids"] for entry in sweep}
        if calibration_fraction not in candidates:
            raise ValueError(f"Unknown calibration fraction {calibration_fraction}")
        selected = set(candidates[calibration_fraction])
        rows = [row for row in rows
                if row["split"] != "calibration" or row["patient_id"] in selected]

    image_dir = Path(data["image_dir"])
    if not image_dir.is_dir():
        raise FileNotFoundError(f"JPEG directory {image_dir} does not exist")
    sampler_name = settings["sampler"]
    if sampler_name not in {"shuffle", "inverse_frequency"}:
        raise ValueError(f"Unknown training sampler {sampler_name}")
    loaders = {}
    for index, split in enumerate(SPLITS):
        train = split == "train"
        split_rows = [row for row in rows if row["split"] == split]
        dataset = ISICDataset(split_rows, image_dir, image_transform(
            settings["image_size"], augment=train and settings["augment"],
        ))
        seed = config["seed"] + 2 * index
        sampler = None
        if train and sampler_name == "inverse_frequency":
            counts = Counter(row["label"] for row in split_rows)
            if len(counts) != 2:
                raise ValueError("Inverse-frequency sampling requires both classes in train")
            weights = [1 / counts[row["label"]] for row in split_rows]
            sampler = WeightedRandomSampler(
                weights, len(weights), replacement=True,
                generator=torch.Generator().manual_seed(seed + 1),
            )
        loaders[split] = DataLoader(
            dataset,
            batch_size=settings["batch_size"],
            num_workers=settings["num_workers"],
            shuffle=train and sampler is None,
            sampler=sampler,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed),
        )
    return loaders
