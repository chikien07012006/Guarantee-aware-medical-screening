"""Offline evaluation from saved scores: threshold comparison and repeated re-splits.

Everything here uses only ``scores.npz`` written by training, so the model is fixed
before any calibration happens and no GPU is needed.

Threshold methods (all flag a lesion when score > t, all calibrated on cal data only):
  np_umbrella  largest valid rank k (guarantee-bearing; needs n_pos >= 59)
  naive_rank   k = round(alpha * n_pos): "95% sensitivity on paper" (proposal Fig. 4)
  youden       maximises TPR - FPR on the calibration set
  logit0       fixed probability 0.5

Repeated re-splits pool the cal and test patients, then repeatedly re-split them by
patient (stratified, 50/50) into new cal/test sets. Two violation estimates are reported:
  test_fnr   : the new test set's FNR > alpha. Noisy (a few dozen to ~100 positives), so
               even a perfect threshold exceeds alpha often; this overstates violations.
  pool_fnr   : FNR of t on ALL pooled positives, treating the pool as the population.
               The pool is finite and the cal set is half of it, so this understates
               violations (finite-population effect). Truth lies between; report both.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.calibration.np_umbrella import np_threshold
from src.evaluation.metrics import auroc, fnr, fpr, screening_report

METHODS = ("np_umbrella", "naive_rank", "youden", "logit0")


def thresholds(cal_y, cal_s, alpha=0.05, delta=0.05) -> dict[str, dict]:
    """Return {method: {"t": threshold, ...info}} computed from calibration data only."""
    cal_y, cal_s = np.asarray(cal_y), np.asarray(cal_s, float)
    pos = np.sort(cal_s[cal_y == 1])
    n = len(pos)
    out = {}
    r = np_threshold(pos, alpha, delta)
    out["np_umbrella"] = {"t": r.threshold, "k": r.k, "valid": r.valid, "alpha_eff": r.alpha_eff,
                          "violation_bound": r.violation_bound, "tied": r.tied_at_threshold}
    k = max(1, round(alpha * n))
    out["naive_rank"] = {"t": float(pos[k - 1]), "k": k, "valid": False}
    cand = np.unique(cal_s)
    neg = np.sort(cal_s[cal_y == 0])
    miss = np.searchsorted(pos, cand, side="right") / len(pos)        # FNR at each candidate (flag if > t)
    fa = 1.0 - np.searchsorted(neg, cand, side="right") / len(neg)    # FPR at each candidate
    out["youden"] = {"t": float(cand[int(np.argmax((1 - miss) - fa))]), "valid": False}
    out["logit0"] = {"t": 0.0, "valid": False}
    return out


def resplit_masks(patients, y, rng, frac_cal=0.5):
    """Patient-level, positive-stratified random cal/test partition of pooled rows.

    Returns a boolean mask over rows: True = calibration. Patients with >=1 positive
    and positive-free patients are split separately so both sides get positives.
    """
    uniq, inv = np.unique(patients, return_inverse=True)
    has_pos = np.zeros(len(uniq), bool)
    np.logical_or.at(has_pos, inv, np.asarray(y) == 1)
    is_cal = np.zeros(len(uniq), bool)
    for stratum in (True, False):
        ids = np.flatnonzero(has_pos == stratum)
        rng.shuffle(ids)
        is_cal[ids[: int(round(frac_cal * len(ids)))]] = True
    return is_cal[inv]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def repeated_resplits(patients, y, s, n_splits=500, alpha=0.05, delta=0.05, seed=0, frac_cal=0.5) -> dict:
    """Violation rates and utility over ``n_splits`` random patient-level cal/test re-splits."""
    y, s = np.asarray(y), np.asarray(s, float)
    rng = np.random.default_rng(seed)
    acc = {m: {"viol_test": 0, "viol_pool": 0, "valid": 0, "spec": [], "fpr": [], "tfnr": [], "pfnr": [], "n": 0}
           for m in METHODS}
    pool_pos = s[y == 1]
    n_cal_pos = []
    for _ in range(n_splits):
        cal = resplit_masks(patients, y, rng, frac_cal)
        test = ~cal
        n_cal_pos.append(int(y[cal].sum()))
        if y[cal].sum() == 0 or y[test].sum() == 0:
            continue
        for m, info in thresholds(y[cal], s[cal], alpha, delta).items():
            t, a = info["t"], acc[m]
            tf, pf = fnr(y[test], s[test], t), float(np.mean(pool_pos <= t))
            a["n"] += 1
            a["viol_test"] += tf > alpha
            a["viol_pool"] += pf > alpha
            a["valid"] += bool(info.get("valid", False))
            a["tfnr"].append(tf); a["pfnr"].append(pf)
            a["fpr"].append(fpr(y[test], s[test], t)); a["spec"].append(1 - a["fpr"][-1])
    res = {"n_splits": n_splits, "alpha": alpha, "delta": delta, "frac_cal": frac_cal,
           "cal_pos_min_med_max": [int(np.min(n_cal_pos)), int(np.median(n_cal_pos)), int(np.max(n_cal_pos))],
           "methods": {}}
    for m, a in acc.items():
        n = a["n"]
        res["methods"][m] = {
            "n": n,
            "violation_rate_test_fnr": a["viol_test"] / n, "ci_test_fnr": wilson(a["viol_test"], n),
            "violation_rate_pool_fnr": a["viol_pool"] / n, "ci_pool_fnr": wilson(a["viol_pool"], n),
            "mean_test_fnr": float(np.mean(a["tfnr"])), "mean_pool_fnr": float(np.mean(a["pfnr"])),
            "mean_specificity": float(np.mean(a["spec"])), "sd_specificity": float(np.std(a["spec"])),
            "valid_fraction": a["valid"] / n,
        }
    return res


def evaluate_run(run_dir, alpha=0.05, delta=0.05, n_splits=500, prevalence=584 / 33126, seed=0) -> dict:
    run_dir = Path(run_dir)
    z = np.load(run_dir / "scores.npz")
    man = json.loads((run_dir / "manifest.json").read_text())
    cal_y, cal_s = z["cal_y"], z["cal_logit"]
    te_y, te_s = z["test_y"], z["test_logit"]
    out = {"run": run_dir.name, "backbone": man["config"]["backbone"], "loss": man["config"]["loss"],
           "val_auroc": man["best"]["val_auroc"], "best_epoch": man["best"]["epoch"],
           "test_auroc": auroc(te_y, te_s), "n_cal_pos": int(cal_y.sum()), "n_test_pos": int(te_y.sum()),
           "alpha_eff": man["alpha_eff"], "thresholds": {}}
    for m, info in thresholds(cal_y, cal_s, alpha, delta).items():
        rep = screening_report(te_y, te_s, info["t"], prevalence=prevalence)
        out["thresholds"][m] = {**info, "cal_fnr": fnr(cal_y, cal_s, info["t"]),
                                **{k: rep[k] for k in ("fnr", "sensitivity", "fpr", "specificity", "biopsies_per_1000")}}
    pooled_p = np.concatenate([z["cal_patient"], z["test_patient"]])
    pooled_y, pooled_s = np.concatenate([cal_y, te_y]), np.concatenate([cal_s, te_s])
    out["resplits"] = repeated_resplits(pooled_p, pooled_y, pooled_s, n_splits, alpha, delta, seed)
    return out


def markdown_table(results: list[dict]) -> str:
    L = ["| run | val AUROC | test AUROC | method | k | cal FNR | test sens. | test spec. | biopsies/1k | viol. (test FNR) | viol. (pool FNR) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for m in METHODS:
            t, rs = r["thresholds"][m], r["resplits"]["methods"][m]
            L.append(f"| {r['run']} | {r['val_auroc']:.3f} | {r['test_auroc']:.3f} | {m}{'' if t.get('valid') or m != 'np_umbrella' else ' (INVALID: n<59)'} | "
                     f"{t.get('k', '-')} | {t['cal_fnr']:.3f} | {t['sensitivity']:.3f} | {t['specificity']:.3f} | "
                     f"{t['biopsies_per_1000']:.0f} | {rs['violation_rate_test_fnr']:.2f} | {rs['violation_rate_pool_fnr']:.2f} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--splits", type=int, default=100, help="re-splits (500 for the final estimate)")
    ap.add_argument("--out", default="outputs/results")
    a = ap.parse_args()
    res = [evaluate_run(r, n_splits=a.splits) for r in a.runs]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    md = (f"<!-- {a.splits} re-splits; {'FINAL-SCALE' if a.splits >= 500 else 'EXPLORATORY / debug-scale'} -->\n"
          + markdown_table(res))
    (out / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
