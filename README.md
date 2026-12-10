# Guarantee-Aware Medical Screening

Deep-learning project for melanoma screening with a finite-sample sensitivity guarantee. The project trains an image classifier and calibrates its deployment threshold with the Neyman–Pearson (NP) umbrella algorithm so that the false-negative rate (FNR) is controlled at the required confidence level.

## Quick start (new member / fresh clone)

Prerequisites: Python 3.12 (`python3.12` on PATH), ~10 GB free disk, and a Kaggle API token
saved to `~/.kaggle/access_token` (Kaggle → Settings → API → *Create New Token*; then `chmod 600 ~/.kaggle/access_token`).

```bash
git clone https://github.com/chikien07012006/Guarantee-aware-medical-screening.git
cd Guarantee-aware-medical-screening
scripts/setup.sh
source .venv/bin/activate
```

`scripts/setup.sh` is safe to re-run; every step skips work that is already done and verified:

| Step | What it does | Size / time |
| --- | --- | --- |
| 1 | Creates `.venv` (Python 3.12) and installs the pinned `requirements.txt` | ~2 GB, a few minutes |
| 2 | Downloads ISIC 2020 (224 px) from Kaggle into `data/isic2020/` and checks 33,126 images / 584 melanomas / 2,056 patients | ~0.5 GB |
| 3 | Builds split v1 (seed 0) and checks it is identical to `results/week1/split_v1/` | seconds |
| 4 | Builds the image cache `data/cache/isic224_u8.npy` | 5 GB, ~15 s |
| 5 | Downloads the Week-1 weights from the [`week1-baselines` release](https://github.com/chikien07012006/Guarantee-aware-medical-screening/releases/tag/week1-baselines), verifies SHA-256, and assembles `outputs/runs/<run>/` | ~370 MB |
| 6 | Runs the test suite | ~10 s |

Options: `--skip-data` (no Kaggle token needed), `--skip-weights`, `--skip-tests`; `VENV=~/.venv scripts/setup.sh` to use another environment.
Then read [plan.md → Handoff: next steps](plan.md#handoff-next-steps). Week-1 results: [docs/week1_results.md](docs/week1_results.md).

Download only the weights (public, no login needed):

```bash
gh release download week1-baselines -R chikien07012006/Guarantee-aware-medical-screening -D outputs/handoff_weights
cd outputs/handoff_weights && shasum -a 256 -c SHA256SUMS
```

## Objective

For a melanoma score `s(x)` and threshold `t`, minimize the false-positive rate (FPR) while targeting a sensitivity of at least 95%:

```text
minimize    FPR(theta, t)
subject to  FNR(theta, t) <= alpha = 0.05
```

The final threshold is selected on an independent calibration split to target the finite-sample guarantee `P(FNR(theta, t_hat) > alpha) <= delta`, with `delta = 0.05`.

## Method overview

1. Split ISIC 2020 by patient into development (60%), calibration (20%), and test (20%). Development is divided into training (50% of all patients) and validation (10%). See [Proposal.pdf](Proposal.pdf).
2. Fine-tune ImageNet-pretrained ResNet-50 and ViT-S/16 classifiers using class-balanced sampling and image augmentation.
3. Compare BCE, weighted BCE, focal loss, and the nominal-level Lagrangian baseline. Partial-AUC and conformal risk training are optional extensions.
4. Train the proposed model with a primal-dual objective at an effective FNR level `alpha_eff = k/n`, where `k` is the NP rank the guarantee will select for `n` calibration positives (1/85 ≈ 1.2% for ISIC 2020 split v1, counting one melanoma per calibration patient).
5. Select the deployment threshold only from calibration positives with NP umbrella calibration: flag a lesion when `score > t`, using **one randomly chosen melanoma image per calibration patient** (images from one patient are correlated, so only patients count as independent positives), with `t` the `k`-th lowest of those scores and `k` the largest rank with `P(Bin(n, alpha) <= k-1) <= delta`.
6. Evaluate specificity, empirical guarantee violations, AUROC, guarantee cost, and unnecessary biopsies per 1,000 screened patients over repeated splits.

The calibration split must have at least 59 independent positives for `alpha = delta = 0.05`. Positives are counted per patient: split v1 has 85 calibration patients with melanoma (117 melanoma images), so `k = 1`. Every split seed gives 85, because the split is stratified by patient.

## Repository layout

The training pipeline includes BCE, weighted BCE, focal loss and primal-dual training with nominal or effective FNR targets. Evaluation uses per-patient NP calibration and includes the calibration-size sweep, dual trajectories and Grad-CAM. The four completed Week-1 models are summarized in [results/week1_patient/](results/week1_patient/README.md). See [plan.md](plan.md) for the remaining Week-2 runs and [docs/DATA.md](docs/DATA.md) for the data audit.

```text
.
├── scripts/setup.sh      # One-command setup for a fresh clone
├── data/                 # Local datasets and cache (gitignored)
├── notebooks/            # Exploration and visual analysis
├── src/
│   ├── data/             # Patient-level split, image cache, batching, augmentation
│   ├── models/           # ResNet-50 and ViT-S/16 (timm)
│   ├── training/         # Baselines, primal-dual loss and experiment runner
│   ├── calibration/      # NP umbrella threshold selection
│   ├── evaluation/       # Metrics, threshold comparison, repeated re-splits
│   ├── visualization/    # Score, ROC, training, dual and Grad-CAM plots
│   └── reproducibility.py# Run recorder (part A)
├── configs/              # Experiment configurations
├── tests/                # Unit tests
├── results/week1/        # Committed Week-1 results, scores, figures, split ids
├── outputs/              # Local runs, checkpoints, figures (gitignored)
├── docs/                 # Data documentation and Week-1 results write-up
├── plan.md               # Plan, live progress tracker, handoff next steps
└── requirements.txt
```

## Environment setup

Python 3.12 is pinned (see `.python-version`); `requirements.txt` is pinned to versions verified together on 3.12 (`pip check` clean, MPS available on Apple Silicon). `scripts/setup.sh` does all of this; the manual equivalent is:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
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

## ISIC 2020 data

**Team decision (5 Dec 2026): the Week-1 pipeline below is the project's data pipeline** for all experiments,
including the final results. `scripts/setup.sh` sets it up. Details and audit: [docs/DATA.md](docs/DATA.md).

- Use ISIC 2020 as the primary dataset; MedMNIST v2 can be used for rapid debugging. [Proposal.pdf](Proposal.pdf) names NIH ChestX-ray14 (pneumothorax) as an optional secondary dataset; it is not set up yet.
- ISIC 2020 is the Kaggle dataset [`nischaydnk/isic-2020-jpg-224x224-resized`](https://www.kaggle.com/datasets/nischaydnk/isic-2020-jpg-224x224-resized), a third-party 224×224 resize of the SIIM-ISIC training set (33,126 images, 2,056 patients, 584 melanomas; only `isic_id`, `patient_id`, `target`). The original data is CC BY-NC 4.0; cite ISIC 2020 / SIIM-ISIC, not the upload. Download: save a Kaggle API token to `~/.kaggle/access_token`, then `kaggle datasets download -d nischaydnk/isic-2020-jpg-224x224-resized -p data/isic2020 --unzip`. Verified: all files readable, 433 byte-identical duplicate groups, none across patients.
- Create the split with `python -m src.data.split --csv data/isic2020/train-metadata.csv --seed 0 --out data/splits/v1`.
- Preserve patient-level isolation across train, calibration, and test splits.
- Never use the test split for model selection or threshold selection.
- Save split patient IDs, random seed, package versions, configuration, and git commit with each run.
- Treat the statistical guarantee as conditional on a fixed trained model and i.i.d. calibration and deployment examples; distribution shift can invalidate it.
- **Calibration positives are counted per patient** (decision 5 Dec 2026): the NP threshold uses one randomly chosen melanoma image per calibration patient. Split v1 has 117 calibration melanoma images (all distinct) from 85 patients, so n = 85, k = 1, `alpha_eff` ≈ 1.2%. Image-level calibration is reported only as a secondary analysis; on the Week-1 models it violated δ = 5% for 3 of 4 models. See [plan.md](plan.md) Step 2b.

## Alternative: official ISIC pipeline (part A, not used)

Kept for reference; **not used for project results** (team decision, 5 Dec 2026). It uses the official full-resolution
JPEGs with duplicates removed and seed 42. Its modules (`src/data/{config,isic,manifest,splits,loaders,smoke}.py`,
`src/data/__main__.py`) were never committed (an unanchored `data/` rule in `.gitignore` excluded them; fixed in `947afd2`),
so `src/reproducibility.py`, `tests/test_isic_data.py` and the commands below do not run from this repository.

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

### Part A: data loaders and experiment runs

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

## Week-2 experiments

The queue selects learning rates, epoch budgets and primal-dual settings using validation AUROC. Tuning and pilots score only validation. The main comparison evaluates BCE, weighted BCE, focal loss, the proposed quantile gap, CVaR and the unregularized constraints at `alpha_eff` and `alpha`. It runs each for ResNet-50 and ViT-S/16 with seeds 0 and 1 by default. Use `--stage tune`, `--stage pilot` and `--stage final` to run the stages separately. `--epoch-size` caps training samples per epoch and must match across stages.

```bash
python -m src.training.experiments
python -m src.evaluation.evaluate outputs/week2/runs/* --splits 500 --out results/week2
python -m src.evaluation.sweep outputs/week2/runs/* --splits 500 --out results/week2/sweep
python -m src.visualization.plots outputs/week2/runs/* --out results/week2/figs
python -m src.visualization.grad_cam outputs/week2/runs/*_primal_dual-seed0 outputs/week2/runs/*_bce-seed0 --out results/week2/figs
python -m src.evaluation.summary results/week2/results.json --sweep results/week2/sweep/sweep.json --out results/week2/summary
```

`scripts/final_eval.sh` runs all five steps on every finished run (`SPLITS=100` for a quick pass, `--skip-gradcam` without the image cache). `results/week2/summary/summary.md` is the final RQ1/RQ2 table: mean ± sd over training seeds per backbone and method, paired per-seed differences against BCE, and specificity vs n.

The rolling training threshold is the `ceil(target × bank_size)`-th smallest score in the current bank of up to 512 melanoma logits. The training cutoff is detached. The quantile-gap penalty uses the difference between the median and the training quantile, with gradients through current samples weighted by their distance to each cutoff. The CVaR ablation penalizes the mean shortfall below the quantile, scaled by the target quantile level. The deployment threshold is fitted separately using one melanoma per calibration patient with the same NP rule for all models.
