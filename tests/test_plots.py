import json

import numpy as np

from src.visualization.plots import plot_run, plot_training_curves


def test_plots_are_written(tmp_path):
    rng = np.random.default_rng(0)
    def part(n_pos, n_neg):
        y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
        return y, np.r_[rng.normal(1, 1, n_pos), rng.normal(-1, 1, n_neg)]
    (cy, cs), (ty, ts) = part(117, 2000), part(110, 2000)
    run = tmp_path / "toy-seed0"; run.mkdir()
    cp = np.array([f"IP_{i // 2}" for i in range(len(cy))])        # two images per patient
    np.savez(run / "scores.npz", cal_y=cy, cal_logit=cs, cal_patient=cp, test_y=ty, test_logit=ts)
    (run / "manifest.json").write_text(json.dumps({"history": [{"epoch": 0, "train_loss": .6, "val_auroc": .7},
                                                                {"epoch": 1, "train_loss": .5, "val_auroc": .8}]}))
    paths = plot_run(run, tmp_path / "figs") + [plot_training_curves(run, tmp_path)]
    assert all(p.exists() and p.stat().st_size > 5000 for p in paths)
