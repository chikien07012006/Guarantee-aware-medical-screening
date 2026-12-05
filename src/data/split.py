"""Patient-level train / val / calibration / test split.

All images of a patient go to the same split. Patients are stratified by
whether they have at least one positive image, so every split receives
positives. Splits are deterministic given the seed.

Usage:
    python -m src.data.split --csv data/isic2020/train-metadata.csv \
        --seed 0 --out data/splits/v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibration.np_umbrella import min_positives

SPLITS = ("train", "val", "cal", "test")
DEFAULT_FRACTIONS = {"train": 0.5, "val": 0.1, "cal": 0.2, "test": 0.2}


def _cut_points(n: int, fractions: dict[str, float]) -> list[int]:
    cum = np.cumsum([fractions[s] for s in SPLITS])
    return [int(round(c * n)) for c in cum[:-1]]


def patient_split(
    df: pd.DataFrame,
    seed: int,
    fractions: dict[str, float] | None = None,
    patient_col: str = "patient_id",
    label_col: str = "target",
) -> dict[str, list]:
    """Return {split_name: sorted list of patient ids}."""
    fractions = fractions or DEFAULT_FRACTIONS
    if set(fractions) != set(SPLITS) or abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError(f"fractions must cover {SPLITS} and sum to 1")

    has_pos = df.groupby(patient_col)[label_col].max().astype(bool)
    rng = np.random.default_rng(seed)
    out: dict[str, list] = {s: [] for s in SPLITS}
    for stratum in (True, False):
        # sort first so the result does not depend on row order, then shuffle
        ids = np.array(sorted(has_pos.index[has_pos == stratum]))
        rng.shuffle(ids)
        bounds = [0, *_cut_points(len(ids), fractions), len(ids)]
        for name, lo, hi in zip(SPLITS, bounds[:-1], bounds[1:]):
            out[name].extend(ids[lo:hi].tolist())
    return {s: sorted(v) for s, v in out.items()}


def check_no_leakage(split: dict[str, list]) -> None:
    """Raise if any patient appears in more than one split."""
    seen: dict = {}
    for name, ids in split.items():
        if len(set(ids)) != len(ids):
            raise AssertionError(f"duplicate patient ids inside split '{name}'")
        for pid in ids:
            if pid in seen:
                raise AssertionError(f"patient {pid} in both '{seen[pid]}' and '{name}'")
            seen[pid] = name


def split_counts(df, split, patient_col="patient_id", label_col="target") -> dict:
    counts = {}
    for name, ids in split.items():
        sub = df[df[patient_col].isin(set(ids))]
        counts[name] = {
            "patients": len(ids),
            "images": int(len(sub)),
            "positives": int(sub[label_col].sum()),
            "positive_patients": int(sub.loc[sub[label_col] == 1, patient_col].nunique()),
        }
    return counts


def make_split(df, seed, alpha=0.05, delta=0.05, **kw):
    """Split, verify, and require enough calibration positives for the guarantee.

    Positives are counted per patient (one melanoma per calibration patient is used by
    NP calibration), so the minimum applies to calibration patients with a melanoma.
    """
    split = patient_split(df, seed, **kw)
    check_no_leakage(split)
    all_ids = set(df["patient_id"])
    if set().union(*map(set, split.values())) != all_ids:
        raise AssertionError("split does not cover every patient")
    counts = split_counts(df, split)
    need = min_positives(alpha, delta)
    if counts["cal"]["positive_patients"] < need:
        raise ValueError(
            f"seed {seed}: only {counts['cal']['positive_patients']} calibration patients with a positive "
            f"({counts['cal']['positives']} images), need >= {need} for alpha={alpha}, delta={delta}"
        )
    return split, counts


def save_split(split, counts, seed, out_dir, extra=None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, ids in split.items():
        pd.Series(ids, name="patient_id").to_csv(out / f"{name}_patients.csv", index=False)
    meta = {"seed": seed, "counts": counts, **(extra or {})}
    (out / "split.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=0.05)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    split, counts = make_split(df, a.seed, a.alpha, a.delta)
    save_split(split, counts, a.seed, a.out, {"alpha": a.alpha, "delta": a.delta, "csv": a.csv})
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
