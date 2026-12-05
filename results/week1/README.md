# Week-1 results — handoff bundle

Four baselines trained on ISIC 2020 (224 px), split v1 (seed 0), evaluated with 100 patient-level
calibration/test re-splits (exploratory scale). Interpretation: [docs/week1_results.md](../../docs/week1_results.md).
Everything here except the weights is committed; the weights travel separately (see below).

## Contents

| Path | What | Size |
| --- | --- | --- |
| `results.md` | Full table: every run × threshold method (NP umbrella, naive rank, Youden, logit 0) | 3 KB |
| `results.json` | Same, plus re-split statistics (violation rates, Wilson CIs, mean/sd specificity) | 30 KB |
| `run_artifacts/<run>/manifest.json` | Config, seed, device, git commit, package versions, split counts, `n_cal_pos`, `alpha_eff`, per-epoch history | 3 KB each |
| `run_artifacts/<run>/scores.npz` | fp32 logits + labels + row index + patient id for val / cal / test, scored once after model selection | ~160 KB each |
| `figs/<run>_scores.png` | Test score histograms with the four thresholds | |
| `figs/<run>_roc.png` | Test ROC with operating points | |
| `figs/<run>_curves.png` | Train loss and val AUROC per epoch | |
| `split_v1/` | Patient ids per split + `split.json` (seed, counts). Regenerable: `python -m src.data.split ... --seed 0` | 36 KB |
| `weights_SHA256SUMS` | Checksums of the four checkpoints | |

Runs: `resnet50_bce-seed0`, `resnet50_wbce-seed0`, `resnet50_focal-seed0`, `vit_s16_bce-seed0`.

## Weights (not in git)

`best.pt` per run, ~83–90 MB each, ~353 MB total — PyTorch `state_dict` for
`src.models.factory.create_model(backbone)` (backbone in the manifest). Published as the GitHub
Release [`week1-baselines`](https://github.com/chikien07012006/Guarantee-aware-medical-screening/releases/tag/week1-baselines) (public; CC BY-NC 4.0, non-commercial use only, as the ISIC 2020 data):

```bash
gh release download week1-baselines -R chikien07012006/Guarantee-aware-medical-screening -D outputs/handoff_weights
cd outputs/handoff_weights && shasum -a 256 -c SHA256SUMS
```

Place each as `outputs/runs/<run>/best.pt`.

You only need the weights to re-score images or run Grad-CAM. All calibration and evaluation
work runs from `scores.npz` alone:

```bash
python -m src.evaluation.evaluate results/week1/run_artifacts/* --splits 500 --out outputs/results_500
```

(Re-running with `--splits 100` reproduces `results.json` exactly — checked 5 Dec 2026.)

## Provenance caveats

- Manifests record `git.commit = f0e6f3f` with `dirty: true`: the code was uncommitted when the runs were made.
  The training code is the version committed with this bundle, except two later changes that do not affect
  these results: patient ids in `scores.npz` are now saved as `str` (the four files were converted in place),
  and the Youden threshold search was vectorised (tested equal to the brute-force version).
- One training seed per configuration; the re-splits share one pool of cal ∪ test patients.
- Patient ids are the pseudonymous ISIC 2020 ids (public dataset, CC BY-NC 4.0).
