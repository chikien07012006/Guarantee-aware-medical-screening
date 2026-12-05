"""Screening metrics. Convention: label 1 = melanoma, flagged when score > threshold."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def _arrays(y_true, scores):
    y = np.asarray(y_true).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError(f"shape mismatch: {y.shape} vs {s.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must be binary 0/1")
    return y.astype(bool), s


def fnr(y_true, scores, threshold: float) -> float:
    """Fraction of positives NOT flagged (score <= threshold). NaN if no positives."""
    y, s = _arrays(y_true, scores)
    pos = s[y]
    return float("nan") if pos.size == 0 else float(np.mean(pos <= threshold))


def fpr(y_true, scores, threshold: float) -> float:
    """Fraction of negatives flagged (score > threshold). NaN if no negatives."""
    y, s = _arrays(y_true, scores)
    neg = s[~y]
    return float("nan") if neg.size == 0 else float(np.mean(neg > threshold))


def sensitivity(y_true, scores, threshold: float) -> float:
    return 1.0 - fnr(y_true, scores, threshold)


def specificity(y_true, scores, threshold: float) -> float:
    return 1.0 - fpr(y_true, scores, threshold)


def auroc(y_true, scores) -> float:
    """Rank-based AUROC with average ranks for ties (Mann-Whitney U)."""
    y, s = _arrays(y_true, scores)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)  # average ranks
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def unnecessary_biopsies_per_1000(fpr_value: float, prevalence: float) -> float:
    """Expected benign lesions flagged per 1,000 screened patients.

    = FPR * (1 - prevalence) * 1000. ``prevalence`` is the melanoma rate of the
    screened population; ISIC 2020's 1.8% is a dataset property, so report the
    prevalence assumed alongside the number.
    """
    if not 0.0 <= prevalence <= 1.0:
        raise ValueError("prevalence must be in [0, 1]")
    return float(fpr_value * (1.0 - prevalence) * 1000.0)


def screening_report(y_true, scores, threshold: float, prevalence: float | None = None) -> dict:
    """Utility + safety metrics at a fixed threshold, on one evaluation split."""
    y, _ = _arrays(y_true, scores)
    prev = float(y.mean()) if prevalence is None else prevalence
    f_neg, f_pos = fnr(y_true, scores, threshold), fpr(y_true, scores, threshold)
    return {
        "threshold": float(threshold),
        "n": int(y.size),
        "n_pos": int(y.sum()),
        "fnr": f_neg,
        "sensitivity": 1.0 - f_neg,
        "fpr": f_pos,
        "specificity": 1.0 - f_pos,
        "auroc": auroc(y_true, scores),
        "prevalence": prev,
        "biopsies_per_1000": unnecessary_biopsies_per_1000(f_pos, prev),
    }
