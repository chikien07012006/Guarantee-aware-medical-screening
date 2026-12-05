import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import (
    auroc, fnr, fpr, screening_report, sensitivity, specificity, unnecessary_biopsies_per_1000,
)

Y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
S = np.array([0.9, 0.8, 0.4, 0.2, 0.7, 0.3, 0.2, 0.1, 0.05, 0.0])


def test_rates_at_threshold():
    assert fnr(Y, S, 0.3) == 0.25 and sensitivity(Y, S, 0.3) == 0.75   # 0.2 missed
    assert fpr(Y, S, 0.3) == pytest.approx(1 / 6) and specificity(Y, S, 0.3) == pytest.approx(5 / 6)


def test_threshold_is_strict():
    # flag iff score > t: a positive with score == t is a miss; a negative with score == t is not flagged
    assert fnr(Y, S, 0.2) == 0.25 and fnr(Y, S, 0.19) == 0.0
    assert fpr(Y, S, 0.2) == pytest.approx(2 / 6)


def test_extreme_thresholds():
    assert fnr(Y, S, -1) == 0 and fpr(Y, S, -1) == 1
    assert fnr(Y, S, 2) == 1 and fpr(Y, S, 2) == 0


def test_auroc_matches_sklearn_including_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = rng.integers(0, 20, 500) / 20 + 0.3 * y        # many ties
    assert auroc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert auroc(Y, S) == pytest.approx(roc_auc_score(Y, S))


def test_degenerate_cases_are_nan():
    assert np.isnan(auroc([1, 1], [0.1, 0.2])) and np.isnan(fnr([0, 0], [0.1, 0.2], 0.5))
    assert np.isnan(fpr([1, 1], [0.1, 0.2], 0.5))


def test_validation():
    with pytest.raises(ValueError):
        fnr([0, 2], [0.1, 0.2], 0.5)
    with pytest.raises(ValueError):
        fnr([0, 1], [0.1], 0.5)


def test_biopsies_per_1000():
    assert unnecessary_biopsies_per_1000(0.3, 0.02) == pytest.approx(294.0)
    with pytest.raises(ValueError):
        unnecessary_biopsies_per_1000(0.3, 1.5)


def test_report_consistency():
    r = screening_report(Y, S, 0.3, prevalence=0.02)
    assert r["n"] == 10 and r["n_pos"] == 4
    assert r["fnr"] + r["sensitivity"] == pytest.approx(1)
    assert r["biopsies_per_1000"] == pytest.approx(r["fpr"] * 0.98 * 1000)
