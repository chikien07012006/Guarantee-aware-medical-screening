"""Select settings on validation, then train the paired Week-2 comparisons."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import yaml

from src.training.train import DEFAULTS, ROOT, train

BACKBONES = ("resnet50", "vit_s16")
BASELINES = {"bce": "balanced", "wbce": "natural", "focal": "balanced"}
CONSTRAINTS = {
    "primal_dual": ("alpha_eff", "quantile_gap"),
    "alpha_eff_none": ("alpha_eff", "none"),
    "nominal": ("alpha", "none"),
    "alpha_eff_cvar": ("alpha_eff", "cvar"),
}
PILOTS = {
    "default": {}, "tau": {"tau": 0.15}, "dual_lr": {"dual_lr": 0.4},
    "margin": {"margin": 0.002}, "beta": {"beta": 0.05},
}


def save_selection(path, chosen):
    partial = path.with_suffix(".json.part")
    partial.write_text(json.dumps(chosen, indent=2) + "\n")
    partial.replace(path)


def run(cfg, *, validation_only):
    run_dir = ROOT / cfg["out_root"] / f"{cfg['name']}-seed{cfg['seed']}"
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["config"] != {**DEFAULTS, **cfg} or manifest["validation_only"] != validation_only:
            raise ValueError(f"conflicting run at {run_dir}; use a different output directory")
        paths = [run_dir / "best.pt", run_dir / "scores.npz"]
        if cfg["loss"] == "primal_dual":
            paths.append(run_dir / "primal_dual.csv")
        if all(path.is_file() for path in paths):
            return manifest
        manifest_path.unlink()
    return json.loads((train(cfg, validation_only=validation_only) / "manifest.json").read_text())


def experiment(out, backbones, stage, seeds, epoch_size):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    selection = out / "selection.json"
    chosen = json.loads(selection.read_text()) if selection.exists() else {}
    for backbone in backbones:
        cfg = yaml.safe_load((ROOT / "configs" / f"{backbone}_bce.yaml").read_text())
        cfg.update(seed=0, epoch_size=epoch_size)
        if stage in {"tune", "all"}:
            trials = []
            for epochs, lr in itertools.product((3, 8), (1e-4, 3e-5, 1e-5)):
                settings = {"epochs": epochs, "lr": lr}
                trial = {**cfg, **settings, "out_root": str(out / "tune"),
                         "name": f"{backbone}-bce-e{epochs}-lr{lr:g}"}
                manifest = run(trial, validation_only=True)
                trials.append({**settings, **manifest["best"]})
            best = max(trials, key=lambda t: t["val_auroc"])
            training = {k: best[k] for k in ("lr", "epochs")}
            previous = chosen.get(backbone, {})
            if previous.get("training") != training or previous.get("epoch_size") != epoch_size:
                previous = {}
            chosen[backbone] = {**previous, "training": training, "epoch_size": epoch_size, "tuning_trials": trials}
            save_selection(selection, chosen)
        if stage == "tune":
            continue
        if backbone not in chosen or chosen[backbone]["epoch_size"] != epoch_size:
            raise ValueError(f"run tuning for {backbone} with this epoch size first")
        choice = chosen[backbone]
        cfg.update(choice["training"])
        if stage in {"pilot", "all"}:
            pilots = []
            for name, settings in PILOTS.items():
                trial = {**cfg, "loss": "primal_dual", "primal_dual": settings,
                         "out_root": str(out / "pilot"), "name": f"{backbone}-{name}"}
                manifest = run(trial, validation_only=True)
                pilots.append({"name": name, "settings": settings, **manifest["best"]})
            best = max(pilots, key=lambda t: t["val_auroc"])
            choice.update(primal_dual=best["settings"], pilot_trials=pilots)
            save_selection(selection, chosen)
        if stage == "pilot":
            continue
        if "primal_dual" not in choice:
            raise ValueError(f"run primal-dual pilots for {backbone} first")

        cfg["out_root"] = str(out / "runs")
        for seed in seeds:
            for loss, sampler in BASELINES.items():
                run({**cfg, "seed": seed, "loss": loss, "sampler": sampler, "name": f"{backbone}_{loss}"},
                    validation_only=False)
            for name, (target, regularizer) in CONSTRAINTS.items():
                run({**cfg, "seed": seed, "loss": "primal_dual", "name": f"{backbone}_{name}",
                     "constraint_target": target, "primal_dual": {**choice["primal_dual"], "regularizer": regularizer}},
                    validation_only=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/week2"))
    parser.add_argument("--stage", choices=("tune", "pilot", "final", "all"), default="all")
    parser.add_argument("--backbones", choices=BACKBONES, nargs="+", default=BACKBONES)
    parser.add_argument("--seeds", type=int, nargs="+", default=(0, 1))
    parser.add_argument("--epoch-size", type=int, help="optional cap on sampled training images per epoch")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed <= np.iinfo(np.uint32).max for seed in args.seeds):
        parser.error("seeds must be distinct unsigned 32-bit integers")
    if args.epoch_size is not None and args.epoch_size < DEFAULTS["batch_size"]:
        parser.error("epoch size must be at least one training batch")
    experiment(args.out, args.backbones, args.stage, args.seeds, args.epoch_size)


if __name__ == "__main__":
    main()
