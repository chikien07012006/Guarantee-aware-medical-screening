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
    out_dir.mkdir(parents=True, exist_ok=True)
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


def plot_dual_trajectory(run_dir, out_dir) -> Path:
    """Show how the multiplier and the smoothed rates evolved during training."""
    import json

    run_dir, out_dir = Path(run_dir), Path(out_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    history = np.genfromtxt(run_dir / "primal_dual.csv", delimiter=",", names=True, ndmin=1)
    fig, (dual, rates, threshold) = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
    steps = history["step"]
    dual.plot(steps, history["lambda"], color="C0")
    dual.set(ylabel="Multiplier λ", title=run_dir.name)
    rates.plot(steps, history["fnr"], color="C1", alpha=0.7, label="FNR surrogate")
    rates.plot(steps, history["fpr"], color="C2", alpha=0.7, label="FPR surrogate")
    margin = manifest["config"]["primal_dual"].get("margin", 0.0)
    rates.axhline(manifest["constraint_target"] - margin, color="0.3", ls=":", label="FNR budget")
    rates.set_ylabel("Smoothed rate")
    rates.legend(fontsize=8)
    threshold.plot(steps, history["threshold"], color="C3")
    threshold.set(xlabel="Training step", ylabel="Training threshold\n(logit)")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run_dir.name}_dual.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_sweep(results: list[dict], out_dir, delta: float | None = None) -> Path:
    """Calibration-size sweep (RQ1): specificity and violation rate of the NP threshold vs n.

    ``results`` is the output of ``src.evaluation.sweep`` (one entry per run). Solid lines:
    one melanoma per calibration patient (primary); dashed: all images (assumes independence).
    """
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    delta = delta if delta is not None else results[0]["delta"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for i, r in enumerate(results):
        c = f"C{i}"
        for mode, ls, mk in (("patient", "-", "o"), ("image", "--", "s")):
            rows = [w for w in r["rows"] if w["mode"] == mode and w["n_splits_used"]]
            if not rows:
                continue
            n = [w["n"] for w in rows]
            a1.plot(n, [w["mean_specificity"] for w in rows], color=c, ls=ls, marker=mk, ms=4, lw=1.3,
                    label=r["run"] if mode == "patient" else None)
            a2.plot(n, [w["violation_rate_test_pfnr"] for w in rows], color=c, ls=ls, marker=mk, ms=4, lw=1.3)
    a1.plot([], [], "k-o", ms=4, label="one melanoma / patient")
    a1.plot([], [], "k--s", ms=4, label="all images (assumes indep.)")
    bound = sorted({(w["n"], w["violation_bound"]) for r in results for w in r["rows"]})
    a2.plot([b[0] for b in bound], [b[1] for b in bound], "k:", lw=1.5, label="theory P(Bin(n, α) ≤ k−1)")
    a2.axhline(delta, color="gray", lw=0.8, label=f"δ = {delta}")
    a1.set(xlabel="calibration positives n", ylabel="mean test specificity at NP threshold",
           title="Cost of the guarantee vs n")
    a2.set(xlabel="calibration positives n", ylabel="violation rate (test patient FNR > α)",
           title="Safety vs n")
    a1.legend(fontsize=6, loc="best"); a2.legend(fontsize=7, loc="upper right")
    fig.tight_layout(); p = out_dir / "calibration_size_sweep.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("outputs/results/figs"))
    args = parser.parse_args()
    for run in args.runs:
        manifest = json.loads((run / "manifest.json").read_text())
        if not manifest.get("validation_only", False):
            plot_run(run, args.out, manifest.get("alpha", 0.05), manifest.get("delta", 0.05))
        plot_training_curves(run, args.out)
        if (run / "primal_dual.csv").is_file():
            plot_dual_trajectory(run, args.out)


if __name__ == "__main__":
    main()
