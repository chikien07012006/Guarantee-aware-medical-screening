from pathlib import Path

import numpy as np
import pytest

from src.calibration.np_umbrella import alpha_eff
from src.evaluation.evaluate import (one_positive_per_patient, patient_fnr, repeated_resplits, resplit_masks,
                                     thresholds, wilson)

WEEK1 = Path(__file__).resolve().parents[1] / "results/week1/run_artifacts"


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
    assert r["np_umbrella"]["violation_rate_pool_pfnr"] <= 0.05 + 0.02
    assert r["naive_rank"]["violation_rate_pool_pfnr"] > r["np_umbrella"]["violation_rate_pool_pfnr"]
    assert r["np_umbrella"]["mean_specificity"] <= r["naive_rank"]["mean_specificity"] + 1e-9   # safety costs specificity
    # the noisy test-FNR criterion reports >= violations than the pooled one
    assert r["np_umbrella"]["violation_rate_test_pfnr"] >= r["np_umbrella"]["violation_rate_pool_pfnr"]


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


# ---------------- per-patient calibration (decision 5 Dec 2026, plan.md Step 2b)

def test_one_positive_per_patient_picks_exactly_one_positive_per_patient():
    P, Y, S = synth(seed=4)
    idx = one_positive_per_patient(P, Y, np.random.default_rng(0))
    assert np.all(Y[idx] == 1)
    assert len(idx) == len(set(P[idx])) == len(set(P[Y == 1]))      # one per positive patient, none missing
    assert np.all(np.diff(idx) > 0)


def test_one_positive_per_patient_only_uses_rows_passed_in():
    P, Y, S = synth(seed=5)
    cal = resplit_masks(P, Y, np.random.default_rng(0))
    rows = np.flatnonzero(cal)[one_positive_per_patient(P[cal], Y[cal], np.random.default_rng(1))]
    assert cal[rows].all() and set(P[rows]) == set(P[cal & (Y == 1)])


def test_one_positive_per_patient_is_seeded_and_uniform():
    P = np.array([0, 0, 0, 1, 1, 2]); Y = np.array([1, 1, 1, 1, 0, 0])
    a = one_positive_per_patient(P, Y, np.random.default_rng(7))
    assert np.array_equal(a, one_positive_per_patient(P, Y, np.random.default_rng(7)))
    picks = np.array([one_positive_per_patient(P, Y, np.random.default_rng(i))[0] for i in range(3000)])
    assert set(picks) == {0, 1, 2}
    assert np.allclose(np.bincount(picks) / len(picks), 1 / 3, atol=0.03)
    assert all(3 in one_positive_per_patient(P, Y, np.random.default_rng(i)) for i in range(20))


def test_patient_fnr_weights_patients_equally():
    # patient a: 4 melanomas, 2 missed; patient b: 1 melanoma, caught; negatives are ignored
    P = np.array(["a"] * 4 + ["b", "c"]); Y = np.array([1, 1, 1, 1, 1, 0]); S = np.array([0, 0, 5, 5, 5, -9.0])
    assert patient_fnr(Y, S, P, t=1.0) == pytest.approx((2 / 4 + 0) / 2)
    assert np.mean(S[Y == 1] <= 1.0) == pytest.approx(2 / 5)          # image-level FNR differs


def test_thresholds_count_positives_per_patient():
    rng = np.random.default_rng(0)
    P = np.r_[np.repeat(np.arange(59), 2)[:117], np.arange(1000, 3000)]   # 117 melanoma images, 59 patients
    n_pat = 59
    Y = np.r_[np.ones(117, int), np.zeros(2000, int)]
    S = np.r_[rng.normal(1, 1, 117), rng.normal(-1, 1, 2000)]
    th = thresholds(Y, S, cal_patients=P)
    assert th["np_umbrella"]["n"] == n_pat and th["np_umbrella"]["k"] == 1 and th["np_umbrella"]["valid"]
    assert th["np_umbrella_image"]["n"] == 117 and th["np_umbrella_image"]["k"] == 2
    assert th["naive_rank"]["n"] == n_pat
    assert th == thresholds(Y, S, cal_patients=P)                     # default seed: deterministic
    # without patient ids every image is its own patient: both NP variants agree
    th_img = thresholds(Y, S)
    assert th_img["np_umbrella"]["t"] == th_img["np_umbrella_image"]["t"]


def clustered(n_patients=1400, seed=0, pos_rate=0.12, within_sd=0.4):
    """Like ``synth`` but a patient's melanomas share a patient effect (correlated images)."""
    rng = np.random.default_rng(seed)
    P, Y, S = [], [], []
    for p in range(n_patients):
        k = int(rng.integers(2, 12))
        y = (rng.random(k) < 0.5).astype(int) if rng.random() < pos_rate else np.zeros(k, int)
        eff = rng.normal(1.5, 1.0)
        P += [p] * k; Y += y.tolist()
        S += np.where(y == 1, eff + rng.normal(0, within_sd, k), rng.normal(-1, 1, k)).tolist()
    return np.array(P), np.array(Y), np.array(S)


def test_per_patient_calibration_holds_guarantee_with_correlated_images():
    P, Y, S = clustered()
    r = repeated_resplits(P, Y, S, n_splits=300, seed=0)
    m = r["methods"]
    assert r["cal_pos_patients_min_med_max"][1] < r["cal_pos_images_min_med_max"][1]
    assert m["np_umbrella"]["valid_fraction"] == 1.0
    assert m["np_umbrella"]["violation_rate_pool_pfnr"] <= 0.05 + 0.02
    # per-patient calibration is the more conservative of the two
    assert m["np_umbrella"]["mean_specificity"] <= m["np_umbrella_image"]["mean_specificity"] + 1e-9


def test_resplit_masks_do_not_depend_on_per_patient_choice():
    """The per-patient pick uses its own stream, so image-level results match the old protocol."""
    P, Y, S = synth(seed=6)
    a = repeated_resplits(P, Y, S, n_splits=30, seed=3)["cal_pos_images_min_med_max"]
    rng = np.random.default_rng(3)
    n = [int(Y[resplit_masks(P, Y, rng)].sum()) for _ in range(30)]
    assert a == [min(n), int(np.median(n)), max(n)]


@pytest.mark.skipif(not (WEEK1 / "vit_s16_bce-seed0/scores.npz").exists(), reason="Week-1 scores not present")
def test_split_v1_has_85_melanoma_patients_in_calibration():
    z = np.load(WEEK1 / "vit_s16_bce-seed0/scores.npz")
    th = thresholds(z["cal_y"], z["cal_logit"], cal_patients=z["cal_patient"])
    assert int(z["cal_y"].sum()) == 117
    assert th["np_umbrella"]["n"] == 85 and th["np_umbrella"]["k"] == 1 and th["np_umbrella"]["valid"]
    assert th["np_umbrella"]["alpha_eff"] == pytest.approx(1 / 85) == alpha_eff(85, 0.05, 0.05)
    assert th["np_umbrella_image"]["n"] == 117 and th["np_umbrella_image"]["k"] == 2
