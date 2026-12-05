import numpy as np
import pytest

from src.evaluation.evaluate import repeated_resplits, resplit_masks, thresholds, wilson


def synth(n_patients=700, seed=0, pos_rate=0.12):
    """Pooled scores: ~12% positive patients; positives ~ N(1.5,1), negatives ~ N(-1,1)."""
    rng = np.random.default_rng(seed)
    P, Y, S = [], [], []
    for p in range(n_patients):
        k = int(rng.integers(2, 12))
        pos_p = rng.random() < pos_rate
        y = (rng.random(k) < 0.5).astype(int) if pos_p else np.zeros(k, int)
        P += [p] * k; Y += y.tolist()
        S += rng.normal(np.where(y == 1, 1.5, -1.0), 1.0).tolist()
    return np.array(P), np.array(Y), np.array(S)


def test_resplit_is_patient_level_and_stratified():
    P, Y, S = synth()
    rng = np.random.default_rng(0)
    for _ in range(20):
        cal = resplit_masks(P, Y, rng)
        assert not set(P[cal]) & set(P[~cal])                       # no patient on both sides
        assert Y[cal].sum() > 0 and Y[~cal].sum() > 0
        assert abs(Y[cal].sum() - Y[~cal].sum()) < 0.4 * Y.sum()    # roughly balanced positives


def test_thresholds_use_expected_ranks_and_flags():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(117, int), np.zeros(2000, int)]
    s = np.r_[rng.normal(1, 1, 117), rng.normal(-1, 1, 2000)]
    th = thresholds(y, s)
    pos = np.sort(s[y == 1])
    assert th["np_umbrella"]["k"] == 2 and th["np_umbrella"]["t"] == pos[1] and th["np_umbrella"]["valid"]
    assert th["naive_rank"]["k"] == 6 and th["naive_rank"]["t"] == pos[5] and not th["naive_rank"]["valid"]
    assert th["np_umbrella"]["t"] < th["naive_rank"]["t"]            # guarantee costs sensitivity
    assert th["logit0"]["t"] == 0.0


def test_wilson_interval():
    lo, hi = wilson(5, 100)
    assert lo < 0.05 < hi and 0 <= lo and hi <= 1
    assert wilson(0, 100)[0] == 0.0


def test_np_beats_naive_on_violations_in_resplits():
    P, Y, S = synth(n_patients=1400, seed=1)          # ~240 cal positives per split
    r = repeated_resplits(P, Y, S, n_splits=300, seed=0)["methods"]
    assert r["np_umbrella"]["valid_fraction"] == 1.0
    assert r["np_umbrella"]["violation_rate_pool_fnr"] <= 0.05 + 0.02
    assert r["naive_rank"]["violation_rate_pool_fnr"] > r["np_umbrella"]["violation_rate_pool_fnr"]
    assert r["np_umbrella"]["mean_specificity"] <= r["naive_rank"]["mean_specificity"] + 1e-9   # safety costs specificity
    # the noisy test-FNR criterion reports >= violations than the pooled one
    assert r["np_umbrella"]["violation_rate_test_fnr"] >= r["np_umbrella"]["violation_rate_pool_fnr"]


def test_invalid_when_too_few_positives():
    P, Y, S = synth(n_patients=250, seed=2)           # ~40 cal positives
    r = repeated_resplits(P, Y, S, n_splits=20, seed=0)["methods"]
    assert r["np_umbrella"]["valid_fraction"] == 0.0


def test_youden_matches_bruteforce():
    from src.evaluation.metrics import fnr, fpr
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(60, int), np.zeros(300, int)]
    s = np.round(np.r_[rng.normal(1, 1, 60), rng.normal(-1, 1, 300)], 1)      # rounding creates ties
    cand = np.unique(s)
    j = [(1 - fnr(y, s, c)) - fpr(y, s, c) for c in cand]
    assert thresholds(y, s)["youden"]["t"] == cand[int(np.argmax(j))]
