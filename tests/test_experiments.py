"""Pilot selection: prefer primal-dual variants whose dual variable converged."""

import csv

import pytest

from src.training.experiments import dual_diagnostics, select_pilot

TARGET = 1 / 85


def write_log(path, fnr, lam):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "fnr", "fpr", "threshold", "lambda"])
        for step, (f, l) in enumerate(zip(fnr, lam), 1):
            writer.writerow([step, f, 0.3, -1.0, l])
    return path


def test_settled_feasible_run_converges(tmp_path):
    n = 400
    log = write_log(tmp_path / "a.csv", [TARGET * 0.9] * n, [2.0] * n)
    d = dual_diagnostics(log, TARGET)
    assert d["feasible"] and d["converged"]
    assert d["violation"] == pytest.approx(-0.1 * TARGET)
    assert d["lambda_drift"] == pytest.approx(0.0)


def test_growing_multiplier_is_not_converged(tmp_path):
    n = 400
    log = write_log(tmp_path / "b.csv", [0.3] * n, [0.1 * i for i in range(n)])
    d = dual_diagnostics(log, TARGET)
    assert not d["feasible"] and not d["converged"]
    assert d["lambda_drift"] > 0.1


def test_feasible_but_drifting_is_not_converged(tmp_path):
    n = 400
    log = write_log(tmp_path / "c.csv", [TARGET] * n, [1.0] * 300 + [2.0] * 100)
    d = dual_diagnostics(log, TARGET)
    assert d["feasible"] and not d["converged"]


def test_inactive_constraint_with_zero_multiplier_converges(tmp_path):
    n = 400
    log = write_log(tmp_path / "d.csv", [0.0] * n, [0.0] * n)
    assert dual_diagnostics(log, TARGET)["converged"]


def test_margin_tightens_the_budget(tmp_path):
    n = 400
    log = write_log(tmp_path / "e.csv", [1.9 * TARGET] * n, [1.0] * n)
    assert dual_diagnostics(log, TARGET, margin=0.0)["feasible"]
    assert not dual_diagnostics(log, TARGET, margin=0.2 * TARGET)["feasible"]


def test_too_short_log_raises(tmp_path):
    log = write_log(tmp_path / "f.csv", [0.0] * 5, [0.0] * 5)
    with pytest.raises(ValueError):
        dual_diagnostics(log, TARGET)


def test_select_prefers_converged_then_falls_back():
    pilots = [
        {"name": "a", "val_auroc": 0.90, "dual": {"converged": False}},
        {"name": "b", "val_auroc": 0.85, "dual": {"converged": True}},
        {"name": "c", "val_auroc": 0.87, "dual": {"converged": True}},
    ]
    best, fallback = select_pilot(pilots)
    assert best["name"] == "c" and not fallback
    for p in pilots:
        p["dual"]["converged"] = False
    best, fallback = select_pilot(pilots)
    assert best["name"] == "a" and fallback
