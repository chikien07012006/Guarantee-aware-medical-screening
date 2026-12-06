import argparse
import hashlib
import os
from itertools import islice
from pathlib import Path

import torch

from .config import load_config
from .loaders import make_loaders, seed_everything
from .manifest import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Exercise the ISIC loaders on CPU.")
    parser.add_argument("--config", type=Path,
                        default=Path(os.environ.get("SCREENING_CONFIG", "configs/isic2020.yaml")))
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--calibration-fraction", type=float)
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("--batches must be positive")
    config = load_config(args.config)
    seed_everything(config["seed"], config["deterministic"])
    loaders = make_loaders(config, calibration_fraction=args.calibration_fraction)
    summary = {}
    for split, loader in loaders.items():
        count = positives = 0
        digest = hashlib.sha256()
        for batch in islice(loader, args.batches):
            pixels, labels = batch["image"], batch["label"]
            if pixels.shape[1:] != (3, config["loader"]["image_size"], config["loader"]["image_size"]):
                raise ValueError(f"Unexpected image batch shape in {split}: {pixels.shape}")
            if not torch.isfinite(pixels).all():
                raise ValueError(f"Non-finite image pixels in {split}")
            count += len(labels)
            positives += int(labels.sum())
            digest.update("\n".join(batch["image_id"]).encode())
            digest.update(pixels.numpy().tobytes())
            digest.update(labels.numpy().tobytes())
        summary[split] = {"images_read": count, "positives_read": positives,
                          "batch_sha256": digest.hexdigest()}
        print(split, summary[split], flush=True)
    if run_dir := os.environ.get("SCREENING_RUN_DIR"):
        write_json(Path(run_dir) / "loader_smoke.json", summary)


if __name__ == "__main__":
    main()
