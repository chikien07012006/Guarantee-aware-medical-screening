"""Grad-CAM for melanomas at the patient-calibrated NP threshold: false negatives or true positives."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.data.dataset import load_cache, normalize
from src.evaluation.evaluate import thresholds
from src.models.factory import create_model, get_device


def _target_layer(model, backbone):
    if backbone == "resnet50":
        return model.layer4[-1], None

    height, width = model.patch_embed.grid_size

    def tokens_to_grid(tokens):
        patches = tokens[:, model.num_prefix_tokens:]
        return patches.reshape(len(patches), height, width, -1).permute(0, 3, 1, 2)

    return model.blocks[-1].norm1, tokens_to_grid


KINDS = {
    "fn": ("False negatives", "_gradcam.png"),
    "tp": ("True positives (highest logit per patient)", "_gradcam_tp.png"),
}


def plot_cases(run_dir, out_dir, *, kind="fn", limit=4, cache=None, metadata=None):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}")
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config = manifest["config"]
    if manifest.get("validation_only"):
        raise ValueError(f"{run_dir} contains validation scores only")

    with np.load(run_dir / "scores.npz") as saved:
        operating_point = thresholds(saved["cal_y"], saved["cal_logit"], manifest.get("alpha", 0.05),
                                     manifest.get("delta", 0.05), saved["cal_patient"])["np_umbrella"]
        if not operating_point["valid"]:
            raise ValueError(f"{run_dir} has too few independent calibration positives")
        threshold = operating_point["t"]
        scores, labels = saved["test_logit"], saved["test_y"]
        flagged = scores > threshold
        cases = np.flatnonzero((labels == 1) & (flagged if kind == "tp" else ~flagged))
        if not cases.size:
            return None
        # One image per patient: the lowest-scoring miss, or the most confident hit.
        order = np.argsort(-scores[cases] if kind == "tp" else scores[cases], kind="stable")
        ordered = cases[order]
        patients = saved["test_patient"]
        _, first = np.unique(patients[ordered], return_index=True)
        chosen = ordered[np.sort(first)[:limit]]
        rows = saved["test_row"][chosen]

    df = pd.read_csv(metadata or config["csv"])
    images = load_cache(cache or config["cache"])
    if len(images) != len(df) or not np.array_equal(df["target"].iloc[rows], labels[chosen]) or not np.array_equal(
        df["patient_id"].iloc[rows].astype(str), patients[chosen]
    ):
        raise ValueError("metadata or cache row order does not match the saved test rows")

    device = get_device()
    backbone = config["backbone"]
    model = create_model(backbone, pretrained=False).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()
    layer, reshape = _target_layer(model, backbone)
    pixels = np.asarray(images[rows])
    inputs = normalize(torch.from_numpy(pixels).permute(0, 3, 1, 2).to(device))
    with GradCAM(model, [layer], reshape_transform=reshape) as cam:
        maps = cam(input_tensor=inputs, targets=[ClassifierOutputTarget(0) for _ in rows])

    fig, axes = plt.subplots(2, len(rows), squeeze=False, figsize=(3 * len(rows), 5.8))
    for original, overlay, image, heatmap, saved_score in zip(axes[0], axes[1], pixels, maps, scores[chosen]):
        original.imshow(image)
        original.set_title(f"Logit {saved_score:.2f}")
        overlay.imshow(show_cam_on_image(image.astype(np.float32) / 255, heatmap, use_rgb=True))
        for axis in (original, overlay):
            axis.axis("off")
    fig.suptitle(f"{run_dir.name}\n{KINDS[kind][0]} at the patient-calibrated NP threshold ({threshold:.2f})")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run_dir.name}{KINDS[kind][1]}"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_false_negatives(run_dir, out_dir, **kwargs):
    return plot_cases(run_dir, out_dir, kind="fn", **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("outputs/results/figs"))
    parser.add_argument("--kind", choices=sorted(KINDS), default="fn",
                        help="fn: missed melanomas (default); tp: correctly flagged melanomas")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--cache", type=Path, help="override the saved image-cache path")
    parser.add_argument("--metadata", type=Path, help="override the saved metadata path")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("limit must be positive")
    for run in args.runs:
        path = plot_cases(run, args.out, kind=args.kind, limit=args.limit, cache=args.cache, metadata=args.metadata)
        print(path if path else f"{run.name}: no test {KINDS[args.kind][0].split(' (')[0].lower()} at the NP threshold")


if __name__ == "__main__":
    main()
