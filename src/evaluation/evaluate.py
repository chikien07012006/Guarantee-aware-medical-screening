"""Offline evaluation from saved scores: threshold comparison and repeated re-splits.

Everything here uses only ``scores.npz`` written by training, so the model is fixed
before any calibration happens and no GPU is needed.

Calibration positives are counted per PATIENT (team decision, 5 Dec 2026): images of one
patient score alike, so they are not independent draws. The guarantee-bearing threshold uses
one randomly chosen melanoma image per calibration patient (``one_positive_per_patient``).

Threshold methods (all flag a lesion when score > t, all calibrated on cal data only):
  np_umbrella        largest valid rank k on ONE melanoma per cal patient (primary;
                     guarantee-bearing, needs >= 59 melanoma patients)
  np_umbrella_image  same rule on ALL cal melanoma images (secondary analysis; assumes the
                     images are independent, which they are not)
  naive_rank         k = round(alpha * n) on the same per-patient subset as np_umbrella:
                     "95% sensitivity on paper" (proposal Fig. 4)
  youden             maximises TPR - FPR on the calibration set (all images)
  logit0             fixed probability 0.5

What the primary guarantee says: for a new patient and one of their melanomas chosen at
random, P(missed) <= alpha, with probability >= 1 - delta over the calibration draw. Its
matching test estimand is the PATIENT-WEIGHTED FNR (``patient_fnr``): each melanoma patient
weighs 1, averaged over their own melanomas.

Repeated re-splits pool the cal and test patients, then repeatedly re-split them by
patient (stratified, 50/50) into new cal/test sets. Three violation estimates are reported:
  test_pfnr  : (primary) the new test set's patient-weighted FNR > alpha. Noisy (a few dozen
               positive patients), so even a perfect threshold exceeds alpha often; this
               overstates violations.
  test_fnr   : the new test set's image-level FNR > alpha (comparable with Week-1 tables).
  pool_pfnr  : patient-weighted FNR of t on ALL pooled positives, treating the pool as the
               population. The pool is finite and the cal set is half of it, so this
               understates violations (finite-population effect). Truth lies between.
The per-patient image choice uses its own random stream (``seed`` + 1 stream), so the
re-split masks are identical to the image-level protocol's for the same ``seed``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.calibration.np_umbrella import np_threshold
from src.evaluation.metrics import auroc, fnr, fpr, screening_report

METHODS = ("np_umbrella", "np_umbrella_image", "naive_rank", "youden", "logit0")
SINGLE_SPLIT_SEED = 0   # seed of the per-patient choice on the fixed cal split


def one_positive_per_patient(patients, y, rng) -> np.ndarray:
    """Row indices of one uniformly chosen positive image per positive patient (sorted).

    Deterministic given ``rng``'s state. Only rows with ``y == 1`` can be chosen, so the
    result is a subset of whatever rows (e.g. the calibration split) were passed in.
    """
    patients, y = np.asarray(patients), np.asarray(y)
    pos = np.flatnonzero(y == 1)
    shuffled = pos[rng.permutation(len(pos))]
    _, first = np.unique(patients[shuffled], return_index=True)   # first row of each patient after the shuffle
    return np.sort(shuffled[first])


def patient_fnr(y, s, patients, t) -> float:
    """Patient-weighted FNR of 'flag if score > t': mean over positive patients of the
    fraction of their melanomas missed (score <= t). Matches the per-patient guarantee."""
    y, s, patients = np.asarray(y), np.asarray(s, float), np.asarray(patients)
    m = y == 1
    if not m.any():
        return float("nan")
    _, inv = np.unique(patients[m], return_inverse=True)
    miss = np.bincount(inv, weights=(s[m] <= t).astype(float))
    return float(np.mean(miss / np.bincount(inv)))


def thresholds(cal_y, cal_s, alpha=0.05, delta=0.05, cal_patients=None, rng=None) -> dict[str, dict]:
    """Return {method: {"t": threshold, ...info}} computed from calibration data only.

    ``cal_patients`` gives each row's patient id; the guarantee-bearing ``np_umbrella`` uses
    one random melanoma per patient (``rng``, default seed ``SINGLE_SPLIT_SEED``). Without
    ``cal_patients`` every image is treated as its own patient (image-level calibration).
    """
    cal_y, cal_s = np.asarray(cal_y), np.asarray(cal_s, float)
    if cal_patients is None:
        cal_patients = np.arange(len(cal_y))
    if rng is None:
        rng = np.random.default_rng(SINGLE_SPLIT_SEED)
    pos_img = np.sort(cal_s[cal_y == 1])
    pos = np.sort(cal_s[one_positive_per_patient(cal_patients, cal_y, rng)])
    out = {}
    for name, p in (("np_umbrella", pos), ("np_umbrella_image", pos_img)):
        r = np_threshold(p, alpha, delta)
        out[name] = {"t": r.threshold, "k": r.k, "n": r.n_pos, "valid": r.valid, "alpha_eff": r.alpha_eff,
                     "violation_bound": r.violation_bound, "tied": r.tied_at_threshold}
    k = max(1, round(alpha * len(pos)))
    out["naive_rank"] = {"t": float(pos[k - 1]), "k": k, "n": len(pos), "valid": False}
    cand = np.unique(cal_s)
    neg = np.sort(cal_s[cal_y == 0])
    miss = np.searchsorted(pos_img, cand, side="right") / len(pos_img)   # FNR at each candidate (flag if > t)
    fa = 1.0 - np.searchsorted(neg, cand, side="right") / len(neg)       # FPR at each candidate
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


def _n_pos_patients(patients, y) -> int:
    return len(np.unique(np.asarray(patients)[np.asarray(y) == 1]))


def repeated_resplits(patients, y, s, n_splits=500, alpha=0.05, delta=0.05, seed=0, frac_cal=0.5) -> dict:
    """Violation rates and utility over ``n_splits`` random patient-level cal/test re-splits."""
    patients, y, s = np.asarray(patients), np.asarray(y), np.asarray(s, float)
    rng = np.random.default_rng(seed)
    pick_rng = np.random.default_rng([seed, 1])     # separate stream: masks match the image-level protocol
    keys = ("viol_test_pfnr", "viol_test_fnr", "viol_pool_pfnr")
    acc = {m: {**{k: 0 for k in keys}, "valid": 0, "spec": [], "tpfnr": [], "tfnr": [], "ppfnr": [], "n": 0}
           for m in METHODS}
    pool = y == 1
    n_img, n_pat = [], []
    for _ in range(n_splits):
        cal = resplit_masks(patients, y, rng, frac_cal)
        test = ~cal
        n_img.append(int(y[cal].sum())); n_pat.append(_n_pos_patients(patients[cal], y[cal]))
        if y[cal].sum() == 0 or y[test].sum() == 0:
            continue
        for m, info in thresholds(y[cal], s[cal], alpha, delta, patients[cal], pick_rng).items():
            t, a = info["t"], acc[m]
            tp = patient_fnr(y[test], s[test], patients[test], t)
            tf = fnr(y[test], s[test], t)
            pp = patient_fnr(y[pool], s[pool], patients[pool], t)
            a["n"] += 1
            a["viol_test_pfnr"] += tp > alpha
            a["viol_test_fnr"] += tf > alpha
            a["viol_pool_pfnr"] += pp > alpha
            a["valid"] += bool(info.get("valid", False))
            a["tpfnr"].append(tp); a["tfnr"].append(tf); a["ppfnr"].append(pp)
            a["spec"].append(1 - fpr(y[test], s[test], t))
    mmm = lambda v: [int(np.min(v)), int(np.median(v)), int(np.max(v))]
    res = {"n_splits": n_splits, "alpha": alpha, "delta": delta, "frac_cal": frac_cal, "seed": seed,
           "cal_pos_images_min_med_max": mmm(n_img), "cal_pos_patients_min_med_max": mmm(n_pat),
           "methods": {}}
    for m, a in acc.items():
        n = a["n"]
        res["methods"][m] = {
            "n": n,
            "violation_rate_test_pfnr": a["viol_test_pfnr"] / n, "ci_test_pfnr": wilson(a["viol_test_pfnr"], n),
            "violation_rate_test_fnr": a["viol_test_fnr"] / n, "ci_test_fnr": wilson(a["viol_test_fnr"], n),
            "violation_rate_pool_pfnr": a["viol_pool_pfnr"] / n, "ci_pool_pfnr": wilson(a["viol_pool_pfnr"], n),
            "mean_test_pfnr": float(np.mean(a["tpfnr"])), "mean_test_fnr": float(np.mean(a["tfnr"])),
            "mean_pool_pfnr": float(np.mean(a["ppfnr"])),
            "mean_specificity": float(np.mean(a["spec"])), "sd_specificity": float(np.std(a["spec"])),
            "valid_fraction": a["valid"] / n,
        }
    return res


def evaluate_run(run_dir, alpha=0.05, delta=0.05, n_splits=500, prevalence=584 / 33126, seed=0) -> dict:
    run_dir = Path(run_dir)
    z = np.load(run_dir / "scores.npz")
    man = json.loads((run_dir / "manifest.json").read_text())
    cal_y, cal_s, cal_p = z["cal_y"], z["cal_logit"], z["cal_patient"]
    te_y, te_s, te_p = z["test_y"], z["test_logit"], z["test_patient"]
    th = thresholds(cal_y, cal_s, alpha, delta, cal_p)
    out = {"run": run_dir.name, "backbone": man["config"]["backbone"], "loss": man["config"]["loss"],
           "val_auroc": man["best"]["val_auroc"], "best_epoch": man["best"]["epoch"],
           "test_auroc": auroc(te_y, te_s),
           "n_cal_pos_images": int(cal_y.sum()), "n_cal_pos_patients": _n_pos_patients(cal_p, cal_y),
           "n_test_pos_images": int(te_y.sum()), "n_test_pos_patients": _n_pos_patients(te_p, te_y),
           "alpha_eff": th["np_umbrella"]["alpha_eff"], "alpha_eff_image": th["np_umbrella_image"]["alpha_eff"],
           "thresholds": {}}
    for m, info in th.items():
        rep = screening_report(te_y, te_s, info["t"], prevalence=prevalence)
        out["thresholds"][m] = {**info, "cal_fnr": fnr(cal_y, cal_s, info["t"]),
                                "test_patient_fnr": patient_fnr(te_y, te_s, te_p, info["t"]),
                                **{k: rep[k] for k in ("fnr", "sensitivity", "fpr", "specificity", "biopsies_per_1000")}}
    pooled_p = np.concatenate([z["cal_patient"], z["test_patient"]])
    pooled_y, pooled_s = np.concatenate([cal_y, te_y]), np.concatenate([cal_s, te_s])
    out["resplits"] = repeated_resplits(pooled_p, pooled_y, pooled_s, n_splits, alpha, delta, seed)
    return out


def markdown_table(results: list[dict]) -> str:
    L = ["| run | val AUROC | test AUROC | method | n | k | test sens. | test spec. | biopsies/1k | "
         "viol. (test patient FNR) | viol. (test image FNR) | viol. (pool patient FNR) | mean spec. (re-splits) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for m in METHODS:
            t, rs = r["thresholds"][m], r["resplits"]["methods"][m]
            flag = " (INVALID: n<59)" if m.startswith("np_umbrella") and not t.get("valid") else ""
            L.append(f"| {r['run']} | {r['val_auroc']:.3f} | {r['test_auroc']:.3f} | {m}{flag} | {t.get('n', '-')} | "
                     f"{t.get('k', '-')} | {t['sensitivity']:.3f} | {t['specificity']:.3f} | "
                     f"{t['biopsies_per_1000']:.0f} | {rs['violation_rate_test_pfnr']:.3f} | "
                     f"{rs['violation_rate_test_fnr']:.3f} | {rs['violation_rate_pool_pfnr']:.3f} | "
                     f"{rs['mean_specificity']:.3f} ± {rs['sd_specificity']:.3f} |")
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
    md = (f"<!-- {a.splits} re-splits; {'FINAL-SCALE' if a.splits >= 500 else 'EXPLORATORY / debug-scale'}; "
          f"np_umbrella = one melanoma per cal patient (primary), np_umbrella_image = all images (secondary) -->\n"
          + markdown_table(res))
    (out / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
