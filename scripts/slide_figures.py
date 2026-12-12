"""Redraw the figures used in the final slides with presentation-size text.

Same data as the evaluation figures (results/week2/...), but larger fonts, shorter labels and
fewer legend entries, so they stay readable when projected. White background is kept on purpose.

    python scripts/slide_figures.py                # writes results/week2/slide_figs/*.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
from src.evaluation.evaluate import thresholds  # noqa: E402

SHORT = {"bce": "BCE", "wbce": "wBCE", "focal": "focal", "nominal": "nominal α",
         "alpha_eff_none": "no reg.", "alpha_eff_cvar": "CVaR", "primal_dual": "proposed"}
ORDER = ["bce", "wbce", "focal", "nominal", "alpha_eff_none", "alpha_eff_cvar", "primal_dual"]
COLOR = {"bce": "#0072B2", "wbce": "#E69F00", "focal": "#009E73", "nominal": "#CC79A7",
         "alpha_eff_none": "#56B4E9", "alpha_eff_cvar": "#8C564B", "primal_dual": "#D62728"}
BACKBONE = {"resnet50": "ResNet-50", "vit_s16": "ViT-S/16"}


def style(size=16):
    plt.rcParams.update({"font.size": size, "axes.titlesize": size + 2, "axes.labelsize": size,
                         "xtick.labelsize": size - 1, "ytick.labelsize": size - 1, "legend.fontsize": size - 2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.2,
                         "lines.linewidth": 2.4, "lines.markersize": 7, "savefig.dpi": 200})


def save(fig, out, name):
    fig.tight_layout()
    path = out / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def calibration_sweep(sweep, out):
    """Slide 4: one melanoma per patient vs all images, mean over all runs (Week 2)."""
    style(17)
    fig, (spec, viol) = plt.subplots(1, 2, figsize=(12, 5.8))
    for mode, color, marker, label in (("patient", "#0072B2", "o", "one melanoma per patient"),
                                       ("image", "#D55E00", "s", "all images (assumes independence)")):
        by_n = {}
        for run in sweep:
            for row in run["rows"]:
                if row["mode"] == mode and row["n_splits_used"]:
                    by_n.setdefault(row["n"], []).append(row)
        ns = sorted(by_n)
        spec.plot(ns, [np.mean([r["mean_specificity"] for r in by_n[n]]) for n in ns], color=color,
                  marker=marker, label=label)
        viol.plot(ns, [100 * np.mean([r["violation_rate_test_pfnr"] for r in by_n[n]]) for n in ns],
                  color=color, marker=marker)
    bound = sorted({(r["n"], r["violation_bound"]) for run in sweep for r in run["rows"]})
    viol.plot([b[0] for b in bound], [100 * b[1] for b in bound], "k:", lw=2, label="binomial bound")
    viol.axhline(100 * sweep[0]["delta"], color="0.5", lw=1.5, label="δ = 5%")
    spec.set(xlabel="calibration melanomas n", ylabel="specificity", title="Cost")
    viol.set(xlabel="calibration melanomas n", ylabel="violations (%)", title="Safety")
    handles, labels = spec.get_legend_handles_labels()
    h2, l2 = viol.get_legend_handles_labels()
    fig.legend(handles + h2, labels + l2, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    path = out / "slide_calibration_sweep.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def dual_trajectory(run_dir, out):
    """Slide 6: multiplier, surrogate rates and training threshold of the proposed loss."""
    style(17)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    h = np.genfromtxt(run_dir / "primal_dual.csv", delimiter=",", names=True, ndmin=1)
    fig, (dual, rates, thr) = plt.subplots(3, 1, figsize=(7.5, 7.5), sharex=True)
    dual.plot(h["step"], h["lambda"], color="#0072B2")
    dual.set(ylabel="λ")
    rates.plot(h["step"], h["fpr"], color="#009E73", alpha=0.8, lw=1.4, label="FPR surrogate")
    rates.plot(h["step"], h["fnr"], color="#E69F00", alpha=0.9, lw=1.4, label="FNR surrogate")
    margin = manifest["config"]["primal_dual"].get("margin", 0.0)
    rates.axhline(manifest["constraint_target"] - margin, color="k", ls=":", lw=2, label="FNR budget")
    rates.set(ylabel="rate")
    rates.legend(loc="upper right", frameon=False, ncol=3, fontsize=15, bbox_to_anchor=(1.02, 1.28), columnspacing=0.8, handlelength=1.2)
    thr.plot(h["step"], h["threshold"], color="#D62728", lw=1.6)
    thr.set(xlabel="training step", ylabel="cutoff τ")
    return save(fig, out, "slide_dual.png")


def score_histogram(run_dir, out, alpha=0.05, delta=0.05):
    """Slide 7: test-score histogram with each rule's threshold chosen on calibration."""
    style(17)
    z = np.load(run_dir / "scores.npz")
    th = thresholds(z["cal_y"], z["cal_logit"], alpha, delta, z["cal_patient"])
    y, s = z["test_y"], z["test_logit"]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bins = np.linspace(s.min(), s.max(), 50)
    ax.hist(s[y == 0], bins, density=True, alpha=0.5, color="#56B4E9", label="benign")
    ax.hist(s[y == 1], bins, density=True, alpha=0.5, color="#CC79A7", label="melanoma")
    rules = (("np_umbrella", "#0072B2", "-", "NP, per patient (ours)"), ("naive_rank", "#D55E00", "--", "naive 95%"),
             ("youden", "#009E73", "-.", "Youden's J"))
    for key, color, ls, label in rules:
        ax.axvline(th[key]["t"], color=color, ls=ls, lw=3, label=label)
    ax.set(xlabel="logit score", ylabel="density")
    ax.legend(loc="upper left", frameon=False, bbox_to_anchor=(1.0, 1.0))
    return save(fig, out, "slide_scores.png")


def sweep_by_method(summary, out):
    """Slide 8: guaranteed specificity and violation rate vs n, per method and backbone."""
    style(19)
    rows = summary["sweep"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True, sharey="row")
    for j, b in enumerate(BACKBONE):
        for m in ORDER:
            r = next((x for x in rows if x["backbone"] == b and x["method"] == m), None)
            if r is None:
                continue
            kw = dict(color=COLOR[m], lw=3.6 if m == "primal_dual" else 2, marker="o", ms=5,
                      zorder=3 if m == "primal_dual" else 2)
            axes[0, j].plot(r["n"], r["mean_specificity"], label=SHORT[m], **kw)
            axes[1, j].plot(r["n"], [100 * v for v in r["violation_rate_test_pfnr"]], **kw)
        first = next(x for x in rows if x["backbone"] == b)
        axes[1, j].plot(first["n"], [100 * v for v in first["bound"]], "k:", lw=2.4, label="binomial bound")
        axes[1, j].axhline(100 * summary["delta"], color="0.5", lw=1.5, label="δ = 5%")
        axes[0, j].set_title(BACKBONE[b])
        axes[1, j].set_xlabel("calibration melanoma patients n")
    axes[0, 0].set_ylabel("NP specificity")
    axes[1, 0].set_ylabel("violations (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles + h2, labels + l2, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path = out / "slide_summary_sweep.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def methods(summary, out):
    """Slide 9: NP specificity per method (bars = mean over re-splits, dots = seeds) and violations."""
    style(19)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), sharey="row", gridspec_kw={"height_ratios": [1.6, 1]})
    for j, b in enumerate(BACKBONE):
        gs = sorted((g for g in summary["groups"] if g["backbone"] == b), key=lambda g: ORDER.index(g["method"]))
        x = np.arange(len(gs))
        for row, key, scale in ((0, "np_spec_resplit", 1), (1, "np_viol_test_pfnr", 100)):
            ax = axes[row, j]
            ax.bar(x, [scale * g[key]["mean"] for g in gs], width=0.65,
                   color=["#D62728" if g["method"] == "primal_dual" else "0.75" for g in gs])
            for i, g in enumerate(gs):
                ax.plot(np.full(len(g[key]["values"]), i), [scale * v for v in g[key]["values"]], "k.", ms=11)
            if row == 1:
                ax.axhline(100 * summary["delta"], color="k", ls=":", lw=2)
                ax.set_xticks(x, [SHORT[g["method"]] for g in gs], rotation=40, ha="right")
            else:
                ax.set_xticks(x, [])
                ax.set_title(BACKBONE[b])
    axes[0, 0].set_ylabel("NP specificity")
    axes[1, 0].set_ylabel("violations (%)")
    axes[1, 1].text(6.4, 100 * summary["delta"] + 0.2, "δ = 5%", ha="right", va="bottom", fontsize=16)
    return save(fig, out, "slide_methods.png")


def dataset_samples(metadata, cache, train_patients, out, per_class=3, seed=0):
    """Slide 3: example training images, one per patient, benign row above melanoma row."""
    import pandas as pd

    style(17)
    df = pd.read_csv(metadata)
    train = set(pd.read_csv(train_patients).iloc[:, -1].astype(str))
    images = np.load(cache, mmap_mode="r")
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, per_class, figsize=(1.8 * per_class + 0.5, 3.75),
                             gridspec_kw={"wspace": 0.05, "hspace": 0.05})
    for row, (target, label) in enumerate(((0, "benign"), (1, "melanoma"))):
        pool = df[(df["target"] == target) & df["patient_id"].astype(str).isin(train)]
        pool = pool.drop_duplicates("patient_id")
        picks = rng.choice(pool.index.to_numpy(), per_class, replace=False)
        for ax, i in zip(axes[row], picks):
            ax.imshow(images[i])
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(label, fontsize=19)
    path = out / "slide_dataset_samples.png"
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results/week2")
    ap.add_argument("--runs", type=Path, default=ROOT / "results/week2/run_artifacts",
                    help="folder with <run>/scores.npz (and primal_dual.csv for the dual figure)")
    ap.add_argument("--out", type=Path, default=ROOT / "results/week2/slide_figs")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sweep = json.loads((a.results / "sweep/sweep.json").read_text())
    summary = json.loads((a.results / "summary/summary.json").read_text())
    run = a.runs / "resnet50_primal_dual-seed0"
    paths = [calibration_sweep(sweep, a.out), score_histogram(run, a.out), sweep_by_method(summary, a.out),
             methods(summary, a.out)]
    if (run / "primal_dual.csv").exists():
        paths.append(dual_trajectory(run, a.out))
    else:
        print(f"skipped the dual figure: no {run / 'primal_dual.csv'}")
    cache = ROOT / "data/cache/isic224_u8.npy"
    if cache.exists():
        paths.append(dataset_samples(ROOT / "data/isic2020/train-metadata.csv", cache,
                                     ROOT / "data/splits/v1/train_patients.csv", a.out))
    else:
        print(f"skipped the dataset samples: no {cache}")
    for p in paths:
        print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
