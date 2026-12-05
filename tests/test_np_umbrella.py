import math

import numpy as np
import pytest
from scipy.stats import norm

from src.calibration.np_umbrella import (
    alpha_eff, largest_valid_rank, min_positives, np_threshold, violation_probability,
)


def test_min_positives_matches_readme():
    assert min_positives(0.05, 0.05) == 59
    assert (1 - 0.05) ** 59 <= 0.05 < (1 - 0.05) ** 58


@pytest.mark.parametrize("alpha,delta", [(0.1, 0.1), (0.05, 0.01), (0.01, 0.05), (0.2, 0.05)])
def test_min_positives_is_smallest_valid_n(alpha, delta):
    n = min_positives(alpha, delta)
    assert (1 - alpha) ** n <= delta
    assert (1 - alpha) ** (n - 1) > delta
    assert largest_valid_rank(n, alpha, delta) == 1
    assert largest_valid_rank(n - 1, alpha, delta) is None


# Numbers quoted in Proposal.pdf for ISIC 2020 (n = 117 calibration melanomas)
def test_proposal_numbers_isic():
    assert largest_valid_rank(117, 0.05, 0.05) == 2          # "2nd lowest"
    assert violation_probability(117, 6, 0.05) == pytest.approx(0.47, abs=0.01)  # "usual practice"
    assert alpha_eff(117, 0.05, 0.05) == pytest.approx(0.017, abs=0.0005)        # alpha_eff ~ 1.7%


def test_proposal_numbers_chestxray():
    assert alpha_eff(1060, 0.05, 0.05) == pytest.approx(0.040, abs=0.001)         # alpha_eff ~ 4.0%


def test_rank_is_largest_valid_and_monotone():
    n, a, d = 200, 0.05, 0.05
    k = largest_valid_rank(n, a, d)
    assert violation_probability(n, k, a) <= d
    assert violation_probability(n, k + 1, a) > d
    probs = [violation_probability(n, j, a) for j in range(1, n + 1)]
    assert probs == sorted(probs)


def test_threshold_is_kth_lowest_positive_score():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=117)
    r = np_threshold(scores)
    assert r.valid and r.k == 2 and r.n_pos == 117
    assert r.threshold == np.sort(scores)[1]
    assert r.violation_bound <= 0.05
    assert r.alpha_eff == pytest.approx(2 / 117)
    # the calibration set misses exactly k positives under "flag if score > t"
    assert np.sum(scores <= r.threshold) == r.k


def test_input_order_does_not_matter():
    s = np.random.default_rng(1).normal(size=80)
    assert np_threshold(s).threshold == np_threshold(s[::-1]).threshold


def test_too_few_positives_is_flagged_not_claimed():
    s = np.linspace(0, 1, 58)
    r = np_threshold(s)
    assert not r.valid and r.min_positives == 59
    assert r.k == 1 and r.threshold == s.min()          # most conservative fallback
    assert np_threshold(np.linspace(0, 1, 59)).valid


def test_ties_at_threshold_are_reported():
    s = np.concatenate([[0.0, 0.5, 0.5], np.linspace(1, 2, 114)])
    r = np_threshold(s)
    assert r.k == 2 and r.tied_at_threshold
    assert not np_threshold(np.linspace(0, 1, 117)).tied_at_threshold


@pytest.mark.parametrize("bad", [[], [np.nan, 1.0]])
def test_bad_inputs(bad):
    with pytest.raises(ValueError):
        np_threshold(bad)


@pytest.mark.parametrize("a,d", [(0.0, 0.05), (0.05, 1.0)])
def test_bad_levels(a, d):
    with pytest.raises(ValueError):
        np_threshold(np.arange(100.0), a, d)


@pytest.mark.parametrize("n", [59, 117, 300])
def test_guarantee_holds_monte_carlo(n):
    """Positives ~ N(1,1): true FNR(t) = Phi(t - 1). Violations must be <= delta."""
    alpha = delta = 0.05
    rng = np.random.default_rng(123)
    trials = 20000
    viol = 0
    for _ in range(trials):
        r = np_threshold(rng.normal(1.0, 1.0, size=n), alpha, delta)
        viol += norm.cdf(r.threshold - 1.0) > alpha
    rate = viol / trials
    se = math.sqrt(delta * (1 - delta) / trials)
    assert rate <= delta + 4 * se, rate
    # and the bound is not vacuous: the rank is the largest valid, so rate is close to the bound
    r0 = np_threshold(rng.normal(size=n), alpha, delta)
    assert rate == pytest.approx(r0.violation_bound, abs=4 * se + 0.005)


def test_naive_nominal_threshold_violates_guarantee():
    """Proposal Fig. 4: tuning for 95% sensitivity on the calibration set misses too often."""
    n, alpha, trials = 117, 0.05, 20000
    rng = np.random.default_rng(7)
    k_naive = round(alpha * n)                                   # 6th lowest
    viol = sum(norm.cdf(np.sort(rng.normal(1, 1, n))[k_naive - 1] - 1) > alpha for _ in range(trials))
    assert viol / trials == pytest.approx(0.47, abs=0.03)
