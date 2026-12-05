"""Score-distribution and ROC figures from a run's saved scores (no GPU needed)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from src.evaluation.evaluate import thresholds
from src.evaluation.metrics import auroc, fnr, fpr

COLORS = {"np_umbrella": "#0072B2", "np_umbrella_image": "#56B4E9", "naive_rank": "#D55E00", "youden": "#009E73",
          "logit0": "#7f7f7f"}
STYLES = {"np_umbrella": "-", "np_umbrella_image": (0, (1, 1)), "naive_rank": "--", "youden": "-.", "logit0": ":"}


def plot_run(run_dir, out_dir, alpha=0.05, delta=0.05) -> list[Path]:
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(run_dir / "scores.npz")
    cal_y, cal_s, te_y, te_s = z["cal_y"], z["cal_logit"], z["test_y"], z["test_logit"]
    th = thresholds(cal_y, cal_s, alpha, delta, z["cal_patient"])   # np_umbrella: one melanoma per cal patient
    name = run_dir.name
    paths = []

    # 1) score distributions on the test split, thresholds chosen on cal
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(min(te_s.min(), cal_s.min()), max(te_s.max(), cal_s.max()), 70)
    ax.hist(te_s[te_y == 0], bins, density=True, alpha=0.55, color="#56B4E9", label="benign")
    ax.hist(te_s[te_y == 1], bins, density=True, alpha=0.55, color="#CC79A7", label="melanoma")
    for m, info in th.items():
        ax.axvline(info["t"], color=COLORS[m], ls=STYLES[m], lw=1.6,
                   label=f"{m} (sens {1 - fnr(te_y, te_s, info['t']):.3f}, spec {1 - fpr(te_y, te_s, info['t']):.3f})")
    ax.set(xlabel="logit score", ylabel="density", title=f"{name}: test scores, thresholds from calibration")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout(); p = out_dir / f"{name}_scores.png"; fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)

    # 2) ROC on the test split with the operating points
    f, t_, _ = roc_curve(te_y, te_s)
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot(f, t_, color="k", lw=1.5, label=f"AUROC {auroc(te_y, te_s):.3f}")
    ax.axhline(1 - alpha, color="gray", lw=0.7, ls=":")
    for m, info in th.items():
        ax.plot(fpr(te_y, te_s, info["t"]), 1 - fnr(te_y, te_s, info["t"]), "o", color=COLORS[m], label=m)
    ax.set(xlabel="FPR (1 - specificity)", ylabel="sensitivity", title=f"{name}: test ROC")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); p = out_dir / f"{name}_roc.png"; fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    return paths


def plot_training_curves(run_dir, out_dir) -> Path:
    import json
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    h = json.loads((run_dir / "manifest.json").read_text())["history"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot([r["epoch"] for r in h], [r["train_loss"] for r in h], "o-", label="train loss")
    ax.set_xlabel("epoch"); ax.set_ylabel("train loss")
    ax2 = ax.twinx()
    ax2.plot([r["epoch"] for r in h], [r["val_auroc"] for r in h], "s--", color="C1", label="val AUROC")
    ax2.set_ylabel("val AUROC")
    ax.set_title(run_dir.name)
    fig.tight_layout(); p = out_dir / f"{run_dir.name}_curves.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p
