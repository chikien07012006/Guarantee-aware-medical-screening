"""Train a classifier, then score val/cal/test once with the selected checkpoint.

    python -m src.training.train --config configs/resnet50_bce.yaml [--smoke]

Rules enforced here (see plan.md acceptance criteria):
  * model selection uses the validation split only;
  * full runs score calibration and test exactly once with the validation-selected checkpoint;
  * validation-only runs skip calibration and test scoring;
  * every run writes a manifest (config, seed, split, versions, git commit, alpha_eff).
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import csv
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.calibration.np_umbrella import alpha_eff, min_positives
from src.data.dataset import BatchLoader, augment, load_cache, normalize, split_indices
from src.data.split import SPLITS, check_no_leakage
from src.evaluation.metrics import auroc
from src.models.factory import create_model, get_device
from src.training.losses import make_loss
from src.training.primal_dual import PrimalDualLoss

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = dict(
    backbone="resnet50", loss="bce", sampler="balanced", epochs=8, batch_size=32, lr=1e-4,
    weight_decay=1e-4, warmup_steps=100, seed=0, pretrained=True, focal_gamma=2.0,
    csv="data/isic2020/train-metadata.csv", cache="data/cache/isic224_u8.npy",
    split_dir="data/splits/v1", out_root="outputs/runs", alpha=0.05, delta=0.05,
    max_train_steps=None, max_eval_images=None, epoch_size=None,
    constraint_target="alpha_eff", primal_dual={},
)


def git_info() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}


def versions() -> dict:
    import numpy, pandas, timm, torchvision
    return {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
            "torchvision": torchvision.__version__, "numpy": numpy.__version__, "pandas": pandas.__version__}


def load_split(split_dir: Path) -> dict[str, list]:
    split = {s: pd.read_csv(split_dir / f"{s}_patients.csv")["patient_id"].tolist() for s in SPLITS}
    check_no_leakage(split)
    return split


@torch.no_grad()
def score(model, images, labels, idx, device, batch_size=128):
    """fp32 logits for rows ``idx`` (eval mode, no augmentation)."""
    model.eval()
    out = []
    for x, _, _ in BatchLoader(images, labels, idx, batch_size, "sequential"):
        out.append(model(normalize(x.to(device))).squeeze(1).float().cpu())
    return torch.cat(out).numpy()


def train(cfg: dict, *, validation_only: bool = False) -> Path:
    cfg = {**DEFAULTS, **cfg}
    t0 = time.time()
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = get_device()
    df = pd.read_csv(ROOT / cfg["csv"])
    labels = df["target"].to_numpy()
    images = load_cache(ROOT / cfg["cache"])
    split = load_split(ROOT / cfg["split_dir"])
    idx = {s: split_indices(df, split[s]) for s in SPLITS}
    patients = df["patient_id"].to_numpy()
    cal_rows = idx["cal"][labels[idx["cal"]] == 1]
    n_cal_pos = int(len(np.unique(patients[cal_rows])))
    effective = alpha_eff(n_cal_pos, cfg["alpha"], cfg["delta"])
    eval_splits = ("val",) if validation_only else ("val", "cal", "test")
    if cfg["max_eval_images"]:                     # smoke runs only
        rng = np.random.default_rng(0)
        for s in eval_splits:
            rows = idx[s]
            # Include both classes even in a tiny, imbalanced smoke sample.
            first = np.array([rng.choice(rows[labels[rows] == y]) for y in (0, 1)])
            remaining = rng.permutation(np.setdiff1d(rows, first))
            idx[s] = np.sort(np.r_[first, remaining[:max(0, cfg["max_eval_images"] - 2)]])

    run_dir = ROOT / cfg["out_root"] / f"{cfg['name']}-seed{cfg['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)

    n_pos_train = int(labels[idx["train"]].sum()); n_neg_train = len(idx["train"]) - n_pos_train
    primal_dual = None
    if cfg["loss"] == "primal_dual":
        target_name = cfg["constraint_target"]
        if target_name not in {"alpha", "alpha_eff"}:
            raise ValueError(f"unknown constraint_target: {target_name!r}")
        target = cfg["alpha"] if target_name == "alpha" else effective
        if target is None:
            raise ValueError(f"NP training requires more calibration melanoma patients (got {n_cal_pos})")
        primal_dual = PrimalDualLoss(target, **cfg["primal_dual"])
    else:
        loss_fn = make_loss(cfg["loss"], pos_weight=n_neg_train / max(n_pos_train, 1), gamma=cfg["focal_gamma"])
    model = create_model(cfg["backbone"], cfg["pretrained"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loader = BatchLoader(images, labels, idx["train"], cfg["batch_size"], cfg["sampler"],
                         seed=cfg["seed"], epoch_size=cfg["epoch_size"], drop_last=True)
    steps_per_epoch = len(loader)
    total = cfg["epochs"] * steps_per_epoch
    if cfg["max_train_steps"]:
        total = min(total, cfg["max_train_steps"])
    if total < 1:
        raise ValueError("training configuration yields no batches")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["warmup_steps"]) *
                                              0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    gen = torch.Generator(device=device if device.type != "mps" else "cpu").manual_seed(cfg["seed"])

    print(f"[{cfg['name']}] device={device} train={len(idx['train'])} (pos {n_pos_train}) "
          f"steps/epoch={steps_per_epoch} total={total}", flush=True)
    history, best, step = [], {"val_auroc": -1.0, "epoch": -1}, 0
    dual_history = []
    for epoch in range(cfg["epochs"]):
        loader.set_epoch(epoch)
        model.train()
        run_loss, n_b, te = 0.0, 0, time.time()
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(augment(x, gen if device.type != "mps" else None)).squeeze(1)
            stats = None
            if primal_dual is None:
                loss = loss_fn(logits, y)
            else:
                loss, stats = primal_dual(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            run_loss += loss.item(); n_b += 1; step += 1
            if stats is not None:
                dual_history.append({"step": step, **primal_dual.update_dual(stats)})
            if step % 100 == 0:
                print(f"  step {step}/{total} loss {run_loss / n_b:.4f} "
                      f"({n_b * cfg['batch_size'] / (time.time() - te):.0f} img/s)", flush=True)
            if step >= total:
                break
        v_scores = score(model, images, labels, idx["val"], device)
        v_auc = auroc(labels[idx["val"]], v_scores)
        rec = {"epoch": epoch, "train_loss": run_loss / max(n_b, 1), "val_auroc": v_auc,
               "epoch_seconds": time.time() - te, "lr": sched.get_last_lr()[0]}
        history.append(rec)
        print(f"[{cfg['name']}] epoch {epoch} loss {rec['train_loss']:.4f} val_auroc {v_auc:.4f} "
              f"({rec['epoch_seconds']:.0f}s)", flush=True)
        if v_auc > best["val_auroc"]:
            best = {"val_auroc": v_auc, "epoch": epoch}
            torch.save(model.state_dict(), run_dir / "best.pt")
        if step >= total:
            break

    # Score only the requested splits with the checkpoint selected on validation AUROC.
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    scores = {s: score(model, images, labels, idx[s], device) for s in eval_splits}
    np.savez_compressed(
        run_dir / "scores.npz",
        **{f"{s}_{k}": v for s in scores for k, v in
           (("logit", scores[s]), ("y", labels[idx[s]]), ("row", idx[s]),
            ("patient", patients[idx[s]].astype(str)))})   # str, not object: no pickle needed
    scored_cal = None
    if "cal" in scores:
        scored_positive = idx["cal"][labels[idx["cal"]] == 1]
        scored_cal = {"images": len(scored_positive), "patients": len(np.unique(patients[scored_positive]))}
    manifest = {
        "config": cfg, "seed": cfg["seed"], "device": str(device), "git": git_info(), "versions": versions(),
        "split_meta": json.loads((ROOT / cfg["split_dir"] / "split.json").read_text()),
        "n_cal_pos": n_cal_pos, "n_cal_pos_patients": n_cal_pos, "n_cal_pos_images": len(cal_rows),
        "min_positives": min_positives(cfg["alpha"], cfg["delta"]),
        "alpha": cfg["alpha"], "delta": cfg["delta"],
        "alpha_eff": effective, "scored_calibration_positives": scored_cal,
        "validation_only": validation_only,
        "best": best, "history": history, "train_seconds": time.time() - t0,
        "note": "Scores are fp32 logits (flag when logit > t), saved after selection on validation AUROC.",
    }
    if primal_dual is not None:
        manifest["constraint_target"] = primal_dual.target
        with (run_dir / "primal_dual.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("step", "fnr", "fpr", "threshold", "lambda"))
            writer.writeheader()
            writer.writerows(dual_history)
    manifest_tmp = run_dir / "manifest.json.part"
    manifest_tmp.write_text(json.dumps(manifest, indent=2, default=str))
    manifest_tmp.replace(run_dir / "manifest.json")
    print(f"[{cfg['name']}] best val_auroc {best['val_auroc']:.4f} @ epoch {best['epoch']}; "
          f"wrote {run_dir} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the pipeline")
    ap.add_argument("--validation-only", action="store_true", help="skip calibration and test scoring during tuning")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg.setdefault("name", Path(a.config).stem)
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.smoke:
        cfg.update(name=cfg["name"] + "-smoke", epochs=1, max_train_steps=20, max_eval_images=256,
                   out_root="outputs/smoke")
    train(cfg, validation_only=a.validation_only)


if __name__ == "__main__":
    main()
