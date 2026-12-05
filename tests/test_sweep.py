import numpy as np
import pytest

from src.calibration.np_umbrella import largest_valid_rank
from src.evaluation.evaluate import repeated_resplits
from src.evaluation.sweep import sweep_resplits
from src.visualization.plots import plot_sweep
from tests.test_evaluate import clustered


@pytest.fixture(scope="module")
def data():
    return clustered(n_patients=1400, seed=0)       # ~85 melanoma patients per cal half


@pytest.fixture(scope="module")
def sweep(data):
    return sweep_resplits(*data, patient_ns=(59, 70, 80), image_ns=(59, 93, 10_000), n_splits=150, seed=0)


def rows(sw, mode):
    return {w["n"]: w for w in sw["rows"] if w["mode"] == mode}


def test_ranks_and_bounds_follow_np_rule(sweep):
    for w in sweep["rows"]:
        assert w["k"] == largest_valid_rank(w["n"], 0.05, 0.05)
        assert w["violation_bound"] <= 0.05 and w["alpha_eff"] == pytest.approx(w["k"] / w["n"])
    assert rows(sweep, "image")[93]["k"] == 2 and rows(sweep, "patient")[80]["k"] == 1


def test_n_larger_than_available_is_skipped(sweep):
    w = rows(sweep, "image")[10_000]
    assert w["n_splits_used"] == 0 and w["n_splits_skipped"] == 150 and "mean_specificity" not in w


def test_per_patient_guarantee_holds_at_every_n_and_image_level_does_not(sweep):
    """Images of one patient are correlated here: only per-patient calibration keeps delta."""
    for w in rows(sweep, "patient").values():
        assert w["violation_rate_pool_pfnr"] <= 0.05 + 0.03
    assert rows(sweep, "image")[59]["violation_rate_pool_pfnr"] > rows(sweep, "patient")[59]["violation_rate_pool_pfnr"]
    assert rows(sweep, "image")[59]["violation_rate_pool_pfnr"] > 0.05


def test_within_fixed_k_more_positives_lower_specificity(sweep):
    p = rows(sweep, "patient")
    assert p[59]["mean_specificity"] >= p[70]["mean_specificity"] >= p[80]["mean_specificity"]


def test_full_size_matches_repeated_resplits(data):
    """With n = all positives, the sweep's image mode is the image-level NP rule on the same masks."""
    P, Y, S = data
    full = repeated_resplits(P, Y, S, n_splits=20, seed=2)
    lo = full["cal_pos_images_min_med_max"][0]
    sw = sweep_resplits(P, Y, S, patient_ns=(59,), image_ns=(lo,), n_splits=20, seed=2)
    w = rows(sw, "image")[lo]
    assert w["n_splits_used"] == 20
    if full["cal_pos_images_min_med_max"][2] == lo:     # every re-split has exactly lo positives
        assert w["mean_specificity"] == pytest.approx(full["methods"]["np_umbrella_image"]["mean_specificity"])


def test_deterministic(data):
    a = sweep_resplits(*data, patient_ns=(59,), image_ns=(59,), n_splits=10, seed=1)
    b = sweep_resplits(*data, patient_ns=(59,), image_ns=(59,), n_splits=10, seed=1)
    assert a == b


def test_sweep_plot_is_written(sweep, tmp_path):
    p = plot_sweep([{"run": "toy", **sweep}], tmp_path)
    assert p.exists() and p.stat().st_size > 5000
