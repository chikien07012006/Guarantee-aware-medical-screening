# Guarantee-Aware Medical Screening

Deep-learning project for melanoma screening with a finite-sample sensitivity guarantee. The project trains an image classifier and calibrates its deployment threshold with the Neyman–Pearson (NP) umbrella algorithm so that the false-negative rate (FNR) is controlled at the required confidence level.

## Objective

For a melanoma score `s(x)` and threshold `t`, minimize the false-positive rate (FPR) while targeting a sensitivity of at least 95%:

```text
minimize    FPR(theta, t)
subject to  FNR(theta, t) <= alpha = 0.05
```

The final threshold is selected on an independent calibration split to target the finite-sample guarantee `P(FNR(theta, t_hat) > alpha) <= delta`, with `delta = 0.05`.

## Method overview

1. Split ISIC 2020 data at patient level into training (50%), validation (10%), calibration (20%), and test (20%) sets (see [Proposal.pdf](Proposal.pdf)).
2. Fine-tune ImageNet-pretrained ResNet-50 and ViT-S/16 classifiers using class-balanced sampling and image augmentation.
3. Compare BCE, weighted BCE/focal loss, partial-AUC, nominal-level Lagrangian, and conformal risk-training baselines.
4. Train the proposed model with a primal-dual objective at an effective FNR level `alpha_eff = k/n`, where `k` is the NP rank the guarantee will select for `n` calibration positives (about 1.7% for ISIC 2020).
5. Select the deployment threshold only from calibration positives with NP umbrella calibration: flag a lesion when `score > t`, with `t` the `k`-th lowest calibration-positive score and `k` the largest rank with `P(Bin(n, alpha) <= k-1) <= delta`.
6. Evaluate specificity, empirical guarantee violations, AUROC, guarantee cost, and unnecessary biopsies per 1,000 screened patients over repeated splits.

The calibration split must have at least 59 positive examples for `alpha = delta = 0.05`. With the patient-level split on ISIC 2020 the calibration set has about 103–133 positives (200 seeds checked; seed 0 gives 117).

## Repository layout

Status: data (split, image cache, loader, augmentation), models (ResNet-50 / ViT-S/16), baseline losses (BCE, weighted BCE, focal), the training script, NP calibration, metrics, offline evaluation and plots are implemented and tested. Not yet implemented: partial-AUC / Lagrangian / conformal baselines, the primal-dual loss, Grad-CAM. Live progress: [plan.md](plan.md); data details: [docs/DATA.md](docs/DATA.md).

```text
.
├── data/                 # Local datasets; never commit raw data
├── notebooks/            # Exploration and visual analysis
├── src/
│   ├── data/             # Patient-level split (done); dataset, transforms (planned)
│   ├── models/           # ResNet-50 and ViT model wrappers
│   ├── training/         # Baselines and primal-dual training loop
│   ├── calibration/      # NP umbrella threshold selection (done)
│   ├── evaluation/       # Metrics (done); repeated-split experiments (planned)
│   └── visualization/    # Score plots and Grad-CAM
├── configs/              # Reproducible experiment configurations
├── tests/                # Unit tests for split, calibration, and metrics (done)
├── outputs/              # Local runs, checkpoints, figures
├── docs/                 # Data documentation
├── plan.md               # Plan and live progress tracker
└── requirements.txt
```

## Environment setup

Python 3.12 is pinned (see `.python-version`); `requirements.txt` is pinned to versions verified together on 3.12 (`pip check` clean, MPS available on Apple Silicon). Python 3.15 is not used.

```bash
python3.12 -m venv ~/.venv
source ~/.venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

Verify the active interpreter before running experiments:

```bash
python --version
python -c "import torch, timm; print(torch.__version__, timm.__version__)"
```

If using Jupyter, install and register a kernel after activating the environment:

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name=medical-screening --display-name "Python (Medical Screening)"
```

Select **Python (Medical Screening)** in the notebook UI.

## Data and reproducibility

- Use ISIC 2020 as the primary dataset; MedMNIST v2 can be used for rapid debugging. [Proposal.pdf](Proposal.pdf) names NIH ChestX-ray14 (pneumothorax) as an optional secondary dataset; it is not set up yet.
- ISIC 2020 is the Kaggle dataset [`nischaydnk/isic-2020-jpg-224x224-resized`](https://www.kaggle.com/datasets/nischaydnk/isic-2020-jpg-224x224-resized), a third-party 224×224 resize of the SIIM-ISIC training set (33,126 images, 2,056 patients, 584 melanomas; only `isic_id`, `patient_id`, `target`). The original data is CC BY-NC 4.0; cite ISIC 2020 / SIIM-ISIC, not the upload. Download: save a Kaggle API token to `~/.kaggle/access_token`, then `kaggle datasets download -d nischaydnk/isic-2020-jpg-224x224-resized -p data/isic2020 --unzip`. Verified: all files readable, 433 byte-identical duplicate groups, none across patients.
- Create the split with `python -m src.data.split --csv data/isic2020/train-metadata.csv --seed 0 --out data/splits/v1`.
- Preserve patient-level isolation across train, calibration, and test splits.
- Never use the test split for model selection or threshold selection.
- Save split patient IDs, random seed, package versions, configuration, and git commit with each run.
- Treat the statistical guarantee as conditional on a fixed trained model and i.i.d. calibration and deployment examples; distribution shift can invalidate it.

## Planned experiments

- Backbones: ResNet-50 and ViT-S/16.
- Main comparison: conventional training versus guarantee-aware primal-dual training.
- Ablations: `alpha` versus `alpha_eff`, quantile-gap versus CVaR/no regularizer, backbone, and calibration-set size.
- Qualitative analysis: score distributions, Lagrange-multiplier trajectory, and Grad-CAM for false negatives.

See [plan.md](plan.md) for owners, deliverables, and the two-week schedule.
