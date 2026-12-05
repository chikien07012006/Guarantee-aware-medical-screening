"""Neyman-Pearson umbrella threshold selection for a sensitivity guarantee.

Setting (Tong, Feng & Li, 2018, with the roles of the classes swapped so the
constrained error is the false-negative rate): a score s(x) is higher for
melanoma. A lesion is flagged when ``s(x) > t``. The miss rate (FNR) of a
fixed threshold t is ``F(t) = P(s(X) <= t | Y = 1)``.

Given n calibration positive scores with order statistics
``s_(1) <= ... <= s_(n)``, take ``t = s_(k)``. If the scores are continuous,
``F(s_(k)) ~ Beta(k, n - k + 1)``, hence

    P(FNR(t) > alpha) = P(Binomial(n, alpha) <= k - 1).

We pick the LARGEST k whose violation probability is <= delta (the largest k
gives the highest valid threshold and so the fewest false positives). k = 1
is valid only if ``(1 - alpha) ** n <= delta``, i.e. n >= 59 for
alpha = delta = 0.05.

The calibration set misses exactly k of its n positives, so the effective
miss rate the model has to be trained for is ``alpha_eff = k / n``.

Assumptions: scores of calibration positives are i.i.d. draws from the same
distribution as deployment positives, the model is fixed before calibration,
and the calibration set is used once. Ties in the positive scores at the
threshold break the continuity argument; they are reported in the result.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import binom


@dataclass(frozen=True)
class NPResult:
    threshold: float          # t_hat; flag a lesion when score > threshold
    k: int                    # rank of the order statistic used (1-indexed, ascending)
    n_pos: int                # number of calibration positives
    alpha: float
    delta: float
    violation_bound: float    # P(FNR(t_hat) > alpha) = P(Bin(n, alpha) <= k - 1)
    alpha_eff: float          # k / n
    valid: bool               # False if n < min_positives (guarantee NOT claimed)
    min_positives: int
    tied_at_threshold: bool   # s_(k) == s_(k+1): continuity assumption is violated

    def as_dict(self) -> dict:
        return asdict(self)


def violation_probability(n: int, k: int, alpha: float) -> float:
    """P(FNR(s_(k)) > alpha) = P(Binomial(n, alpha) <= k - 1) for continuous scores."""
    if not 1 <= k <= n:
        raise ValueError(f"k must satisfy 1 <= k <= n, got k={k}, n={n}")
    return float(binom.cdf(k - 1, n, alpha))


def min_positives(alpha: float, delta: float) -> int:
    """Smallest n for which any valid rank exists, i.e. (1 - alpha) ** n <= delta."""
    _check_levels(alpha, delta)
    n = max(1, math.floor(math.log(delta) / math.log1p(-alpha)))
    while (1.0 - alpha) ** n > delta:
        n += 1
    while n > 1 and (1.0 - alpha) ** (n - 1) <= delta:
        n -= 1
    return n


def largest_valid_rank(n: int, alpha: float, delta: float) -> int | None:
    """Largest k in 1..n with violation_probability(n, k, alpha) <= delta, or None."""
    _check_levels(alpha, delta)
    if n < 1:
        return None
    # cdf(k - 1) is non-decreasing in k, so valid ranks form a prefix 1..k*.
    ks = np.arange(1, n + 1)
    ok = binom.cdf(ks - 1, n, alpha) <= delta
    if not ok[0]:
        return None
    return int(ks[ok][-1])


def alpha_eff(n: int, alpha: float, delta: float) -> float | None:
    """Effective miss rate k*/n the guarantee forces on the calibration set.

    Known before training once the number of calibration positives n is known.
    Returns None when n is too small for any valid rank.
    """
    k = largest_valid_rank(n, alpha, delta)
    return None if k is None else k / n


def np_threshold(pos_scores, alpha: float = 0.05, delta: float = 0.05) -> NPResult:
    """Select the NP umbrella threshold from calibration-positive scores only.

    Pass the model scores of the calibration POSITIVES; negatives must not be
    used. If there are too few positives the result has ``valid=False`` and
    falls back to the most conservative threshold (k = 1, the lowest positive
    score); the guarantee must then not be claimed.
    """
    _check_levels(alpha, delta)
    s = np.sort(np.asarray(pos_scores, dtype=float).ravel())
    n = int(s.size)
    if n == 0:
        raise ValueError("need at least one calibration positive")
    if not np.all(np.isfinite(s)):
        raise ValueError("calibration scores must be finite")

    n_min = min_positives(alpha, delta)
    k = largest_valid_rank(n, alpha, delta)
    valid = k is not None
    if k is None:
        k = 1
    tied = bool(k < n and s[k - 1] == s[k])
    return NPResult(
        threshold=float(s[k - 1]),
        k=k,
        n_pos=n,
        alpha=alpha,
        delta=delta,
        violation_bound=violation_probability(n, k, alpha),
        alpha_eff=k / n,
        valid=valid,
        min_positives=n_min,
        tied_at_threshold=tied,
    )


def _check_levels(alpha: float, delta: float) -> None:
    if not (0.0 < alpha < 1.0 and 0.0 < delta < 1.0):
        raise ValueError(f"alpha and delta must be in (0, 1), got {alpha}, {delta}")
