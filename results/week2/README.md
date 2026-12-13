# Week-2 results: handoff bundle

The 28 Week-2 runs (7 methods × 2 backbones × 2 training seeds) on ISIC 2020 (224 px), split v1 (seed 0), plus the
tuning and pilot records that chose their settings. Interpretation: [docs/week2_results.md](../../docs/week2_results.md).
What to do next: [docs/HANDOFF_final.md](../../docs/HANDOFF_final.md).

Everything here is committed except the model weights, which are distributed separately (see below). Paths inside
manifests and logs are relative to the repository root.

## Contents

| Path | What |
| --- | --- |
| `run_artifacts/<run>/manifest.json` | Config, seed, device, git commit (`dirty: false`), package versions, split counts, `n_cal_pos` (patients), `alpha_eff`, per-epoch history |
| `run_artifacts/<run>/scores.npz` | fp32 logits, labels, row index and patient id for val / cal / test, scored once after model selection |
| `run_artifacts/<run>/primal_dual.csv` | Constrained runs only: per-step λ, surrogate FNR / FPR, training cutoff |
| `selection/selection.json` | Chosen schedule and primal-dual settings per backbone, with every tuning and pilot trial and its convergence diagnostics |
| `selection/tune/<trial>/manifest.json` | 12 schedule trials (BCE, validation only) |
| `selection/pilot/<trial>/` | 10 primal-dual pilots (validation only): manifest + `primal_dual.csv` |
| `training_logs/*.log` | Console logs of the tuning, pilot and final stages |
| `exploratory_100/` | The exploratory 100-re-split evaluation (`summary.md`, `results.md`). Superseded by the 500-split run above |
| `weights_SHA256SUMS` | Checksums of the 28 checkpoints |
| `results.md` / `results.json` | **Final evaluation (500 re-splits)**: every run × threshold method, violations with Wilson CIs |
| `sweep/` | Calibration-size sweep (`sweep.md`, `sweep.json`, figure): specificity and violations vs n |
| `figs/` | Per run: test score distributions with thresholds, ROC, training curves; λ trajectories for constrained runs |
| `summary/` | `summary.md`: mean ± sd over seeds, paired Δ vs BCE, RQ1 sweep table; `summary_methods.png`, `summary_sweep.png` |
| `figs/*_gradcam.png`, `figs/*_gradcam_tp.png` | Grad-CAM on test false negatives and on the most confident true positives (BCE and proposed, seed 0) |
| `slide_figs/` | The figures used in the final slides, redrawn with large text (`python scripts/slide_figures.py`) |

Run names: `{resnet50,vit_s16}_{bce,wbce,focal,primal_dual,alpha_eff_none,alpha_eff_cvar,nominal}-seed{0,1}`.

| Backbone | Schedule | Primal-dual settings |
| --- | --- | --- |
| ResNet-50 | lr 1e-4, 3 epochs | default (τ 0.25, η 0.1, ξ 0, β 0.01) |
| ViT-S/16 | lr 1e-5, 8 epochs | default |

## Weights (not in git)

`<run>.pt`, 28 files, ~2.4 GB: a PyTorch `state_dict` for `src.models.factory.create_model(backbone)`, with the
backbone given in the manifest. Released as the GitHub Release `week2-models`. `scripts/setup.sh` downloads them, checks them against
`weights_SHA256SUMS` and puts each at `run_artifacts/<run>/best.pt`. See the README, Level 2.

You only need the weights for Grad-CAM, or to re-score images. All calibration and evaluation runs from
`scores.npz` alone:

```bash
RUNS=results/week2/run_artifacts scripts/final_eval.sh --skip-gradcam
```
