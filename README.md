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

1. Split ISIC 2020 by patient into development (60%), calibration (20%), and test (20%). Development is divided into training (50% of all patients) and validation (10%).
2. Fine-tune ImageNet-pretrained ResNet-50 and ViT-S/16 classifiers using class-balanced sampling and image augmentation.
3. Compare BCE, weighted BCE/focal loss, partial-AUC, nominal-level Lagrangian, and conformal risk-training baselines.
4. Train the proposed model with a primal-dual objective at an effective FNR level `alpha_eff`.
5. Select the deployment threshold only from calibration positives with NP umbrella calibration.
6. Evaluate specificity, empirical guarantee violations, AUROC, guarantee cost, and unnecessary biopsies per 1,000 screened patients over repeated splits.

The calibration split must have at least 59 positive examples for `alpha = delta = 0.05`.

## Repository layout

```text
.
├── data/                 # Local datasets; never commit raw data
├── notebooks/            # Exploration and visual analysis
├── src/
│   ├── data/             # Dataset, patient-level split, transforms
│   ├── models/           # ResNet-50 and ViT model wrappers
│   ├── training/         # Baselines and primal-dual training loop
│   ├── calibration/      # NP umbrella threshold selection
│   ├── evaluation/       # Metrics, repeated-split experiments
│   └── visualization/    # Score plots and Grad-CAM
├── configs/              # Reproducible experiment configurations
├── tests/                # Unit tests for split, calibration, and metrics
├── outputs/              # Local runs, checkpoints, figures
├── plan.md               # Two-week execution plan
└── requirements.txt
```

## Environment setup

Use Python 3.10 or newer and install the project dependencies in a virtual environment.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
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

## ISIC 2020 data

Use the labeled challenge training release as the source for all four project splits. Download its JPEG archive, training ground truth v2, and duplicate list. The archive is about 23 GiB and needs additional disk space for extraction. The dataset is licensed under CC BY-NC 4.0. Cite the dataset and descriptor when using it. [Official downloads and attribution](https://challenge.isic-archive.com/data/) · [Dataset DOI](https://doi.org/10.34970/2020-ds01) · [Rotemberg et al.](https://doi.org/10.1038/s41597-021-00815-z)

From the repository root, with the project environment active:

```bash
mkdir -p data/isic2020
base=https://isic-archive.s3.amazonaws.com/challenges/2020
curl -fL --retry 3 "$base/ISIC_2020_Training_GroundTruth_v2.csv" -o data/isic2020/ISIC_2020_Training_GroundTruth_v2.csv
curl -fL --retry 3 "$base/ISIC_2020_Training_Duplicates.csv" -o data/isic2020/ISIC_2020_Training_Duplicates.csv
curl -fL -C - "$base/ISIC_2020_Training_JPEG.zip" -o data/isic2020/ISIC_2020_Training_JPEG.zip.part
mv data/isic2020/ISIC_2020_Training_JPEG.zip.part data/isic2020/ISIC_2020_Training_JPEG.zip
unzip data/isic2020/ISIC_2020_Training_JPEG.zip -d data/isic2020

python -m src.data freeze --workers 8
python -m src.data verify --require-images
```

The JPEG directory is `data/isic2020/train/`. The manifest CSV records `image_id`, `patient_id`, `lesion_id`, `label` (`1` melanoma, `0` benign), `image_path` relative to the JPEG directory, `split` and the original JPEG's SHA-256. Use the original `target` column as the label. Missing demographics are counted in the audit and the images remain eligible. The JPEG audit decodes each file and detects byte-identical copies. It also uses the official duplicate pairs and retains the first readable image by image ID in each duplicate group. The audit records replacements and any excluded images. Missing or corrupt images stop the freeze by default. To build a cohort with those files excluded, use `freeze --exclude-invalid` and retain the exclusion report. Conflicting labels or patient IDs among duplicate images require correction before freezing.

The split uses seed 42 and stratifies patients by whether they have any melanoma image. The requested proportions apply to patients, so image counts can vary. All images from a patient go to one split, and lesion IDs and duplicate file hashes are checked. Only training and validation are used for model fitting and selection. Save the frozen `data/isic2020/splits/v1/` directory alongside the dataset on shared storage to reuse the exact assignments. Generated datasets and patient IDs are ignored by Git. A change to the cohort or split settings requires a new manifest version in the config.

The freeze writes `manifest.csv`, `patients.json`, `audit.json` and `calibration_sweep.json`. `verify` checks the frozen artifact hashes, input CSV hashes, disjoint patient IDs, class counts and the assignments implied by the seed. `freeze --metadata-only` creates `v1-metadata` for inspecting the official CSVs before the JPEGs are available. Data loaders and experiment runs require a JPEG-verified version.

For v1, the audit decoded all 33,126 source JPEGs and excluded 433 duplicate images. All source files were readable. The resulting splits share no patient IDs.

| Split | Patients | Images | Melanoma patients | Melanoma images |
| --- | ---: | ---: | ---: | ---: |
| Train | 1,028 | 16,005 | 214 | 296 |
| Validation | 206 | 3,471 | 43 | 56 |
| Calibration | 412 | 6,161 | 86 | 118 |
| Test | 410 | 7,056 | 85 | 111 |

## Data loaders and experiment runs

`src.data.loaders.make_loaders(config)` returns loaders keyed by `train`, `val`, `calibration`, and `test`. A batch contains `image` (RGB float tensor normalized with ImageNet statistics), `label` (float binary target), `image_id`, and `patient_id`. The loader checks each JPEG against its frozen hash and resizes it to 224 × 224. Training uses seeded flips, rotation and brightness/contrast jitter, and by default samples with replacement with one half of the sampling weight on each class. Set `loader.sampler: shuffle` when the training method needs the original sampling distribution. Validation, calibration and test use deterministic transforms and sequential sampling.

The default calibration-size sweep uses nested patient subsets at 25%, 50%, 75%, and 100% of the original calibration split. Pass `calibration_fraction=0.25` to `make_loaders` for the first subset. The sweep manifest reports positive counts by image and by patient. At `alpha = delta = 0.05`, the minimum for the NP rank rule is 59 independent positives. Multiple images from one patient can be correlated, so the image count alone cannot establish that requirement. [ISIC patient and lesion metadata](https://challenge.isic-archive.com/data/)

```bash
python -m unittest discover -s tests -v
python -m src.reproducibility run --run-dir outputs/isic-loader-smoke -- \
  python -m src.data.smoke
python -m src.reproducibility verify outputs/isic-loader-smoke
```

`configs/isic2020.yaml` provides initial ResNet-50/BCE settings for the training integration. The same run command can wrap a training or evaluation entry point once it is available. Read the frozen YAML from `SCREENING_CONFIG`, initialize `seed_everything` before constructing the model and loaders, and save outputs under `SCREENING_RUN_DIR`. When calibration runs, emit `calibration_result.json` with `calibration_positives`, `alpha_eff`, and `threshold` to record the actual values in the run manifest.

Each local run records the command, saved config, patient lists, split version and checksums, package versions, Git commit and working-tree status, console output, wall time, child CPU time, peak RSS, and output file hashes. Keep the run directory with its frozen dataset manifest to verify the recorded inputs and output artifacts. If the dataset moved, pass `--manifest-dir` to `verify` with the new location. Commit code changes before reporting experimental results so collaborators can check out the recorded version.

## Planned experiments

- Backbones: ResNet-50 and ViT-S/16.
- Main comparison: conventional training versus guarantee-aware primal-dual training.
- Ablations: `alpha` versus `alpha_eff`, quantile-gap versus CVaR/no regularizer, backbone, and calibration-set size.
- Qualitative analysis: score distributions, Lagrange-multiplier trajectory, and Grad-CAM for false negatives.

See [plan.md](plan.md) for owners, deliverables, and the two-week schedule.
