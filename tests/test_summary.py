import json

import numpy as np
import pytest

from src.evaluation.summary import group, main, paired, parse_run, per_run, summarize, sweep_by_method


def fake_result(name, spec, viol, val=0.9):
    m = lambda sp, v: {"mean_specificity": sp, "violation_rate_test_pfnr": v, "violation_rate_test_fnr": v,
                       "violation_rate_pool_pfnr": v / 2}
    th = {"specificity": spec, "sensitivity": 0.97, "biopsies_per_1000": 1000 * (1 - spec)}
    return {"run": name, "val_auroc": val, "test_auroc": val - 0.01, "best_epoch": 2,
            "thresholds": {"np_umbrella": th},
            "resplits": {"n_splits": 500, "alpha": 0.05, "delta": 0.05,
                         "methods": {"np_umbrella": m(spec, viol), "naive_rank": m(spec + 0.1, 0.4)}}}


@pytest.fixture
def results():
    return [fake_result("resnet50_bce-seed0", 0.30, 0.02), fake_result("resnet50_bce-seed1", 0.34, 0.03),
            fake_result("resnet50_primal_dual-seed0", 0.40, 0.03), fake_result("resnet50_primal_dual-seed1", 0.38, 0.01),
            fake_result("vit_s16_alpha_eff_none-seed0", 0.25, 0.02), fake_result("vit_s16_bce-seed0", 0.27, 0.02)]


def test_parse_run_names_from_experiments():
    assert parse_run("resnet50_alpha_eff_cvar-seed1") == ("resnet50", "alpha_eff_cvar", 1)
    assert parse_run("vit_s16_bce-seed0") == ("vit_s16", "bce", 0)
    assert parse_run("vit_s16_primal_dual-seed12") == ("vit_s16", "primal_dual", 12)
    with pytest.raises(ValueError):
        parse_run("resnet50-bce-e3-lr0.0001-seed0")         # tuning runs are not part of the summary


def test_group_mean_sd_over_seeds_and_method_order(results):
    g = group(per_run(results))
    assert [(x["backbone"], x["method"]) for x in g] == [
        ("resnet50", "bce"), ("resnet50", "primal_dual"), ("vit_s16", "bce"), ("vit_s16", "alpha_eff_none")]
    bce = g[0]["np_spec_resplit"]
    assert bce["mean"] == pytest.approx(0.32) and bce["sd"] == pytest.approx(np.std([0.30, 0.34], ddof=1))
    assert g[0]["np_viol_test_pfnr"]["max"] == pytest.approx(0.03)
    assert g[2]["n_seeds"] == 1 and g[2]["np_spec_resplit"]["sd"] == 0.0


def test_paired_difference_uses_same_seed(results):
    p = {(x["backbone"], x["method"]): x for x in paired(per_run(results))}
    pd = p[("resnet50", "primal_dual")]
    assert pd["per_seed"] == {"0": pytest.approx(0.10), "1": pytest.approx(0.04)}
    assert pd["mean_diff"] == pytest.approx(0.07) and pd["n_positive"] == 2
    assert p[("vit_s16", "alpha_eff_none")]["per_seed"] == {"0": pytest.approx(-0.02)}


def test_duplicate_runs_are_rejected(results):
    with pytest.raises(ValueError, match="duplicate"):
        per_run(results + [results[0]])


def test_sweep_by_method_averages_seeds():
    row = lambda n, sp: {"mode": "patient", "n": n, "k": 1, "violation_bound": 0.04, "n_splits_used": 10,
                         "mean_specificity": sp, "violation_rate_test_pfnr": 0.02}
    sw = [{"run": "resnet50_bce-seed0", "rows": [row(59, 0.4), row(85, 0.3)]},
          {"run": "resnet50_bce-seed1", "rows": [row(59, 0.5), row(85, 0.2), {**row(93, 0.9), "n_splits_used": 0}]}]
    (s,) = sweep_by_method(sw)
    assert s["n"] == [59, 85] and s["mean_specificity"] == pytest.approx([0.45, 0.25]) and s["n_seeds"] == [2, 2]


def test_cli_writes_table_and_figures(results, tmp_path, monkeypatch):
    rp = tmp_path / "results.json"; rp.write_text(json.dumps(results))
    monkeypatch.setattr("sys.argv", ["summary", str(rp), "--out", str(tmp_path / "out")])
    main()
    md = (tmp_path / "out/summary.md").read_text()
    assert "FINAL-SCALE" in md and "proposed: α_eff + quantile gap" in md and "+0.070" in md
    assert (tmp_path / "out/summary_methods.png").stat().st_size > 5000
    assert json.loads((tmp_path / "out/summary.json").read_text())["groups"]


@pytest.mark.parametrize("week", ["week1_patient"])
def test_runs_on_committed_week1_results(week):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "results" / week
    s = summarize(json.loads((root / "results.json").read_text()),
                  json.loads((root / "sweep/sweep.json").read_text()))
    assert len(s["groups"]) == 4 and {p["method"] for p in s["paired"]} == {"wbce", "focal"}
    assert s["sweep"][0]["n"] == [59, 65, 70, 75, 80, 85]
