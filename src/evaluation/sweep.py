"""Calibration-size sweep (RQ1): how the guarantee's cost and safety change with n.

For each patient-level cal/test re-split (same masks as ``evaluate.repeated_resplits``
with the same seed), the calibration positives are subsampled to n and the NP umbrella
threshold is recomputed with the rank k for that n:

  patient  one random melanoma per calibration patient (primary protocol), then n of those
           patients at random. n is capped by the melanoma patients in a re-split (86).
  image    n of all calibration melanoma images at random (secondary; assumes independent
           images). Extends the curve past the patient count, e.g. to n = 93 where k jumps
           from 1 to 2.

Subsets are nested within a re-split (the first n of one random order), so differences
between n values are not blurred by independent subsampling noise.

The theoretical violation probability for each n is P(Bin(n, alpha) <= k - 1); within a
fixed k a larger n lowers the threshold (more chances of a low score), so specificity
falls with n until k steps up.

Usage:
    python -m src.evaluation.sweep results/week1/run_artifacts/* --splits 500 \
        --out results/week1_patient/sweep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.calibration.np_umbrella import largest_valid_rank, violation_probability
from src.evaluation.evaluate import (one_positive_per_patient, patient_fnr, resplit_masks, wilson)
from src.evaluation.metrics import fnr, fpr

PATIENT_NS = (59, 65, 70, 75, 80, 85)
IMAGE_NS = (59, 70, 85, 92, 93, 98)


def _ranks(ns, alpha, delta) -> dict[int, int]:
    ks = {n: largest_valid_rank(n, alpha, delta) for n in ns}
    bad = [n for n, k in ks.items() if k is None]
    if bad:
        raise ValueError(f"n = {bad} too small for any valid rank at alpha={alpha}, delta={delta}")
    return ks


def sweep_resplits(patients, y, s, patient_ns=PATIENT_NS, image_ns=IMAGE_NS, n_splits=500,
                   alpha=0.05, delta=0.05, seed=0, frac_cal=0.5) -> dict:
    """Violation rates and specificity of the NP threshold as a function of n."""
    patients, y, s = np.asarray(patients), np.asarray(y), np.asarray(s, float)
    rng = np.random.default_rng(seed)               # same masks as repeated_resplits(seed)
    pick_rng = np.random.default_rng([seed, 1])     # one melanoma per patient, as in evaluate
    sub_rng = np.random.default_rng([seed, 2])      # order in which positives are subsampled
    modes = {"patient": tuple(patient_ns), "image": tuple(image_ns)}
    ks = {m: _ranks(ns, alpha, delta) for m, ns in modes.items()}
    acc = {m: {n: {"viol_test_pfnr": 0, "viol_test_fnr": 0, "viol_pool_pfnr": 0, "spec": [], "skipped": 0}
               for n in ns} for m, ns in modes.items()}
    pool = y == 1
    for _ in range(n_splits):
        cal = resplit_masks(patients, y, rng, frac_cal)
        test = ~cal
        cy, cs, cp = y[cal], s[cal], patients[cal]
        per_patient = cs[one_positive_per_patient(cp, cy, pick_rng)]
        ordered = {"patient": per_patient[sub_rng.permutation(len(per_patient))],
                   "image": (lambda v: v[sub_rng.permutation(len(v))])(cs[cy == 1])}
        ty, ts, tp = y[test], s[test], patients[test]
        for m, ns in modes.items():
            for n in ns:
                a = acc[m][n]
                if n > len(ordered[m]):
                    a["skipped"] += 1
                    continue
                t = float(np.sort(ordered[m][:n])[ks[m][n] - 1])
                a["viol_test_pfnr"] += patient_fnr(ty, ts, tp, t) > alpha
                a["viol_test_fnr"] += fnr(ty, ts, t) > alpha
                a["viol_pool_pfnr"] += patient_fnr(y[pool], s[pool], patients[pool], t) > alpha
                a["spec"].append(1 - fpr(ty, ts, t))
    rows = []
    for m, ns in modes.items():
        for n in ns:
            a, k = acc[m][n], ks[m][n]
            used = len(a["spec"])
            row = {"mode": m, "n": n, "k": k, "alpha_eff": k / n,
                   "violation_bound": violation_probability(n, k, alpha), "n_splits_used": used,
                   "n_splits_skipped": a["skipped"]}
            if used:
                row.update({
                    "violation_rate_test_pfnr": a["viol_test_pfnr"] / used,
                    "ci_test_pfnr": wilson(a["viol_test_pfnr"], used),
                    "violation_rate_test_fnr": a["viol_test_fnr"] / used,
                    "violation_rate_pool_pfnr": a["viol_pool_pfnr"] / used,
                    "mean_specificity": float(np.mean(a["spec"])), "sd_specificity": float(np.std(a["spec"])),
                })
            rows.append(row)
    return {"n_splits": n_splits, "alpha": alpha, "delta": delta, "seed": seed, "frac_cal": frac_cal, "rows": rows}


def sweep_run(run_dir, **kw) -> dict:
    run_dir = Path(run_dir)
    z = np.load(run_dir / "scores.npz")
    P = np.concatenate([z["cal_patient"], z["test_patient"]])
    Y = np.concatenate([z["cal_y"], z["test_y"]])
    S = np.concatenate([z["cal_logit"], z["test_logit"]])
    return {"run": run_dir.name, **sweep_resplits(P, Y, S, **kw)}


def markdown_table(results: list[dict]) -> str:
    L = ["| run | calibration | n | k | bound P(viol.) | viol. (test patient FNR) | viol. (test image FNR) | "
         "viol. (pool patient FNR) | mean spec. ± sd | re-splits |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for w in r["rows"]:
            if not w["n_splits_used"]:
                L.append(f"| {r['run']} | {w['mode']} | {w['n']} | {w['k']} | {w['violation_bound']:.3f} | "
                         f"– | – | – | – | 0 (n too large) |")
                continue
            L.append(f"| {r['run']} | {w['mode']} | {w['n']} | {w['k']} | {w['violation_bound']:.3f} | "
                     f"{w['violation_rate_test_pfnr']:.3f} | {w['violation_rate_test_fnr']:.3f} | "
                     f"{w['violation_rate_pool_pfnr']:.3f} | {w['mean_specificity']:.3f} ± {w['sd_specificity']:.3f} | "
                     f"{w['n_splits_used']} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--splits", type=int, default=100, help="re-splits (500 for the final estimate)")
    ap.add_argument("--patient-n", type=int, nargs="+", default=list(PATIENT_NS))
    ap.add_argument("--image-n", type=int, nargs="+", default=list(IMAGE_NS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/results/sweep")
    a = ap.parse_args()
    res = [sweep_run(r, patient_ns=a.patient_n, image_ns=a.image_n, n_splits=a.splits, seed=a.seed) for r in a.runs]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.json").write_text(json.dumps(res, indent=2, default=float))
    md = (f"<!-- calibration-size sweep; {a.splits} re-splits, seed {a.seed}; "
          f"{'FINAL-SCALE' if a.splits >= 500 else 'EXPLORATORY / debug-scale'}; "
          f"patient = one melanoma per cal patient (primary), image = all images (assumes independence) -->\n"
          + markdown_table(res))
    (out / "sweep.md").write_text(md)
    from src.visualization.plots import plot_sweep
    plot_sweep(res, out)
    print(md)


if __name__ == "__main__":
    main()
