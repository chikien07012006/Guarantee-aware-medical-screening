"""Final summary across methods and training seeds (RQ1 + RQ2).

Reads the per-run outputs of ``src.evaluation.evaluate`` (``results.json``) and, optionally,
``src.evaluation.sweep`` (``sweep.json``), groups runs named ``{backbone}_{method}-seed{N}``
by (backbone, method) and reports mean ± sd over training seeds.

All runs are evaluated on the same re-split masks (``evaluate`` uses re-split seed 0 for every
run), so differences between methods trained with the same seed are paired: ``paired`` gives
the per-seed difference in re-split mean specificity against a reference method (BCE).
With two training seeds this is descriptive, not a significance test.

Usage:
    python -m src.evaluation.summary results/week2/results.json \
        --sweep results/week2/sweep/sweep.json --out results/week2/summary
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

METHOD_ORDER = ("bce", "wbce", "focal", "nominal", "alpha_eff_none", "alpha_eff_cvar", "primal_dual")
METHOD_LABELS = {
    "bce": "BCE", "wbce": "weighted BCE", "focal": "focal",
    "nominal": "Lagrangian @ α (nominal)", "alpha_eff_none": "Lagrangian @ α_eff, no reg.",
    "alpha_eff_cvar": "Lagrangian @ α_eff + CVaR", "primal_dual": "proposed: α_eff + quantile gap",
}
BACKBONES = ("resnet50", "vit_s16")          # as in src.training.experiments
RUN_RE = re.compile(rf"^(?P<backbone>{'|'.join(BACKBONES)})_(?P<method>.+)-seed(?P<seed>\d+)$")

# per-run quantities: (key in output, getter from one evaluate result)
FIELDS = {
    "val_auroc": lambda r: r["val_auroc"],
    "test_auroc": lambda r: r["test_auroc"],
    "best_epoch": lambda r: r["best_epoch"],
    "np_spec_resplit": lambda r: r["resplits"]["methods"]["np_umbrella"]["mean_specificity"],
    "np_viol_test_pfnr": lambda r: r["resplits"]["methods"]["np_umbrella"]["violation_rate_test_pfnr"],
    "np_viol_test_fnr": lambda r: r["resplits"]["methods"]["np_umbrella"]["violation_rate_test_fnr"],
    "np_viol_pool_pfnr": lambda r: r["resplits"]["methods"]["np_umbrella"]["violation_rate_pool_pfnr"],
    "np_spec_single": lambda r: r["thresholds"]["np_umbrella"]["specificity"],
    "np_sens_single": lambda r: r["thresholds"]["np_umbrella"]["sensitivity"],
    "np_biopsies_single": lambda r: r["thresholds"]["np_umbrella"]["biopsies_per_1000"],
    "naive_viol_test_pfnr": lambda r: r["resplits"]["methods"]["naive_rank"]["violation_rate_test_pfnr"],
    "naive_spec_resplit": lambda r: r["resplits"]["methods"]["naive_rank"]["mean_specificity"],
}


def parse_run(name: str) -> tuple[str, str, int]:
    m = RUN_RE.match(name)
    if not m:
        raise ValueError(f"run name {name!r} is not '{{backbone}}_{{method}}-seed{{N}}'")
    return m["backbone"], m["method"], int(m["seed"])


def _order(method: str) -> tuple[int, str]:
    return (METHOD_ORDER.index(method) if method in METHOD_ORDER else len(METHOD_ORDER), method)


def per_run(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        backbone, method, seed = parse_run(r["run"])
        rows.append({"run": r["run"], "backbone": backbone, "method": method, "seed": seed,
                     **{k: float(f(r)) for k, f in FIELDS.items()}})
    names = [w["run"] for w in rows]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise ValueError(f"duplicate runs: {sorted(dup)}")
    return rows


def group(rows: list[dict]) -> list[dict]:
    """Mean, sd (ddof=1, 0 for one seed) and max over seeds per (backbone, method)."""
    keys = sorted({(w["backbone"], w["method"]) for w in rows}, key=lambda k: (k[0], _order(k[1])))
    out = []
    for b, m in keys:
        ws = sorted((w for w in rows if w["backbone"] == b and w["method"] == m), key=lambda w: w["seed"])
        g = {"backbone": b, "method": m, "label": METHOD_LABELS.get(m, m),
             "seeds": [w["seed"] for w in ws], "n_seeds": len(ws)}
        for k in FIELDS:
            v = np.array([w[k] for w in ws])
            g[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                    "max": float(v.max()), "values": v.tolist()}
        out.append(g)
    return out


def paired(rows: list[dict], reference: str = "bce", key: str = "np_spec_resplit") -> list[dict]:
    """Per-seed difference ``method - reference`` within each backbone (same seeds only)."""
    ref = {(w["backbone"], w["seed"]): w[key] for w in rows if w["method"] == reference}
    out = []
    keys = sorted({(w["backbone"], w["method"]) for w in rows if w["method"] != reference},
                  key=lambda k: (k[0], _order(k[1])))
    for b, m in keys:
        d = {w["seed"]: w[key] - ref[(b, w["seed"])] for w in rows
             if w["backbone"] == b and w["method"] == m and (b, w["seed"]) in ref}
        if not d:
            continue
        v = np.array(list(d.values()))
        out.append({"backbone": b, "method": m, "label": METHOD_LABELS.get(m, m), "reference": reference,
                    "key": key, "per_seed": {str(s): float(x) for s, x in sorted(d.items())},
                    "mean_diff": float(v.mean()), "n_positive": int((v > 0).sum()), "n_seeds": len(v)})
    return out


def sweep_by_method(sweeps: list[dict], mode: str = "patient") -> list[dict]:
    """Mean over seeds of the sweep's specificity and violation rate at each n."""
    acc: dict = {}
    for s in sweeps:
        b, m, _ = parse_run(s["run"])
        for w in s["rows"]:
            if w["mode"] != mode or not w["n_splits_used"]:
                continue
            a = acc.setdefault((b, m), {}).setdefault(w["n"], {"spec": [], "viol": [], "k": w["k"],
                                                               "bound": w["violation_bound"]})
            a["spec"].append(w["mean_specificity"]); a["viol"].append(w["violation_rate_test_pfnr"])
    out = []
    for (b, m), by_n in sorted(acc.items(), key=lambda kv: (kv[0][0], _order(kv[0][1]))):
        out.append({"backbone": b, "method": m, "label": METHOD_LABELS.get(m, m), "mode": mode,
                    "n": sorted(by_n), "k": [by_n[n]["k"] for n in sorted(by_n)],
                    "bound": [by_n[n]["bound"] for n in sorted(by_n)],
                    "mean_specificity": [float(np.mean(by_n[n]["spec"])) for n in sorted(by_n)],
                    "violation_rate_test_pfnr": [float(np.mean(by_n[n]["viol"])) for n in sorted(by_n)],
                    "n_seeds": [len(by_n[n]["spec"]) for n in sorted(by_n)]})
    return out


def _ms(g, k, digits=3, pct=False):
    x = g[k]
    f = (lambda v: f"{100 * v:.1f}%") if pct else (lambda v: f"{v:.{digits}f}")
    return f(x["mean"]) if g["n_seeds"] == 1 else f"{f(x['mean'])} ± {f(x['sd'])}"


def markdown(groups, pairs, sweep_rows, meta) -> str:
    L = [f"<!-- {meta} -->", "",
         "## RQ2: specificity at the guaranteed threshold (NP, one melanoma per calibration patient)", "",
         "Mean ± sd over training seeds. Re-split columns: mean over the re-splits of each run; "
         "violation = share of re-splits with test patient FNR > α (target ≤ δ).", "",
         "| backbone | method | seeds | val AUROC | test AUROC | NP spec. (re-splits) | NP violation (test patient FNR) | "
         "worst seed | NP violation (pool) | NP spec. (split v1) | biopsies/1k (split v1) | naive-rank violation |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in groups:
        L.append(f"| {g['backbone']} | {g['label']} | {g['n_seeds']} | {_ms(g, 'val_auroc')} | {_ms(g, 'test_auroc')} | "
                 f"{_ms(g, 'np_spec_resplit')} | {_ms(g, 'np_viol_test_pfnr', pct=True)} | "
                 f"{100 * g['np_viol_test_pfnr']['max']:.1f}% | {_ms(g, 'np_viol_pool_pfnr', pct=True)} | "
                 f"{_ms(g, 'np_spec_single')} | {g['np_biopsies_single']['mean']:.0f} | "
                 f"{_ms(g, 'naive_viol_test_pfnr', pct=True)} |")
    if pairs:
        L += ["", f"## Paired difference in NP specificity vs {METHOD_LABELS.get(pairs[0]['reference'], pairs[0]['reference'])} "
              "(same training seed, same re-splits)", "",
              "| backbone | method | mean Δ spec. | per seed | seeds with Δ > 0 |", "|---|---|---|---|---|"]
        for p in pairs:
            per = ", ".join(f"s{s}: {v:+.3f}" for s, v in p["per_seed"].items())
            L.append(f"| {p['backbone']} | {p['label']} | {p['mean_diff']:+.3f} | {per} | {p['n_positive']}/{p['n_seeds']} |")
    if sweep_rows:
        ns = sorted({n for s in sweep_rows for n in s["n"]})
        L += ["", "## RQ1: NP specificity vs number of calibration melanoma patients n (mean over seeds)", "",
              "| backbone | method | " + " | ".join(f"n = {n}" for n in ns) + " |",
              "|---|---|" + "---|" * len(ns)]
        for s in sweep_rows:
            v = dict(zip(s["n"], s["mean_specificity"]))
            L.append(f"| {s['backbone']} | {s['label']} | " + " | ".join(f"{v[n]:.3f}" if n in v else "–" for n in ns) + " |")
    return "\n".join(L) + "\n"


def plot_summary(rows, groups, delta, out_dir) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    backbones = sorted({g["backbone"] for g in groups})
    fig, axes = plt.subplots(2, len(backbones), figsize=(5.5 * len(backbones), 6.5), squeeze=False, sharey="row")
    for j, b in enumerate(backbones):
        gs = [g for g in groups if g["backbone"] == b]
        x = np.arange(len(gs))
        for row, key, ylabel in ((0, "np_spec_resplit", "NP specificity (mean over re-splits)"),
                                 (1, "np_viol_test_pfnr", "violation rate (test patient FNR > α)")):
            ax = axes[row, j]
            ax.bar(x, [g[key]["mean"] for g in gs], color=["C3" if g["method"] == "primal_dual" else "0.7" for g in gs],
                   width=0.6)
            for i, g in enumerate(gs):
                ax.plot(np.full(len(g[key]["values"]), i), g[key]["values"], "k.", ms=6)
            if row == 1:
                ax.axhline(delta, color="k", ls=":", lw=1, label=f"δ = {delta}")
                ax.legend(fontsize=8)
                ax.set_xticks(x, [g["label"] for g in gs], rotation=35, ha="right", fontsize=8)
            else:
                ax.set_xticks(x, [])
                ax.set_title(b)
            if j == 0:
                ax.set_ylabel(ylabel)
    fig.tight_layout()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    p = out / "summary_methods.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


def plot_sweep_by_method(sweep_rows, delta, out_dir) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    backbones = sorted({s["backbone"] for s in sweep_rows})
    fig, axes = plt.subplots(2, len(backbones), figsize=(5.5 * len(backbones), 6.5), squeeze=False, sharex=True)
    for j, b in enumerate(backbones):
        for i, s in enumerate(x for x in sweep_rows if x["backbone"] == b):
            style = dict(color="C3", lw=2.2) if s["method"] == "primal_dual" else dict(color=f"C{i % 10}", lw=1.2, alpha=0.8)
            axes[0, j].plot(s["n"], s["mean_specificity"], marker="o", ms=3, label=s["label"], **style)
            axes[1, j].plot(s["n"], s["violation_rate_test_pfnr"], marker="o", ms=3, **style)
        first = next(s for s in sweep_rows if s["backbone"] == b)
        axes[1, j].plot(first["n"], first["bound"], "k:", lw=1.5, label="theory P(Bin(n, α) ≤ k−1)")
        axes[1, j].axhline(delta, color="gray", lw=0.8, label=f"δ = {delta}")
        axes[0, j].set(title=b, ylabel="NP specificity (mean over re-splits)" if j == 0 else None)
        axes[1, j].set(xlabel="calibration melanoma patients n",
                       ylabel="violation rate (test patient FNR > α)" if j == 0 else None)
        axes[0, j].legend(fontsize=7); axes[1, j].legend(fontsize=7)
    fig.tight_layout()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    p = out / "summary_sweep.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


def summarize(results: list[dict], sweeps: list[dict] | None = None, reference: str = "bce") -> dict:
    rows = per_run(results)
    sw = sweep_by_method(sweeps) if sweeps else []
    return {"runs": rows, "groups": group(rows), "paired": paired(rows, reference), "sweep": sw,
            "n_splits": sorted({r["resplits"]["n_splits"] for r in results}),
            "alpha": results[0]["resplits"]["alpha"], "delta": results[0]["resplits"]["delta"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, nargs="+", help="results.json files written by src.evaluation.evaluate")
    ap.add_argument("--sweep", type=Path, nargs="*", default=[], help="sweep.json files from src.evaluation.sweep")
    ap.add_argument("--reference", default="bce")
    ap.add_argument("--out", type=Path, default=Path("outputs/results/summary"))
    a = ap.parse_args()
    results = [r for p in a.results for r in json.loads(p.read_text())]
    sweeps = [s for p in a.sweep for s in json.loads(p.read_text())]
    s = summarize(results, sweeps, a.reference)
    scale = "FINAL-SCALE" if min(s["n_splits"]) >= 500 else "EXPLORATORY / debug-scale"
    meta = f"{len(results)} runs; re-splits {s['n_splits']} ({scale}); alpha = {s['alpha']}, delta = {s['delta']}"
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(s, indent=2))
    md = markdown(s["groups"], s["paired"], s["sweep"], meta)
    (a.out / "summary.md").write_text(md)
    plot_summary(s["runs"], s["groups"], s["delta"], a.out)
    if s["sweep"]:
        plot_sweep_by_method(s["sweep"], s["delta"], a.out)
    print(md)


if __name__ == "__main__":
    main()
