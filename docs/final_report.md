# Guarantee-aware melanoma screening: final results narrative

CSE36501 Deep Learning, final presentation (due 13 Dec 2026). This is the narrative the slides and the video are
built from. It follows the course's five steps. Every number comes from committed, reproducible results:
[`results/week2/summary/summary.md`](../results/week2/summary/summary.md) (500 re-splits) and
[`docs/week2_results.md`](week2_results.md), which has the detail and the checks.

## Step 1. Problem

**Screening must not miss melanoma.** A melanoma classifier is used as a triage step: every lesion it flags is
biopsied, every lesion it clears is not. A missed melanoma (false negative) can be fatal; an unnecessary biopsy costs
time and money. Clinicians therefore want a **sensitivity floor**, not a good average.

**A threshold tuned to "95% sensitivity" on held-out data does not give 95% on new patients.** It is fitted to a
finite sample, so on new patients it falls below target in about a third of cases (33–41% in our experiments).

**Research questions.**

- **RQ1 (validity and cost).** With a finite-sample Neyman–Pearson (NP) umbrella threshold, does the guarantee
  `P(FNR > α) ≤ δ` (α = δ = 5%) hold on held-out patients? What does it cost in specificity, and how does that cost
  depend on the number of calibration melanomas?
- **RQ2 (guarantee-aware training).** Does training the network for the guaranteed operating point (a primal-dual
  constrained loss) raise the specificity achieved at the guaranteed threshold, compared with standard losses?

**Why deep learning.** Dermoscopy classification from raw images needs learned visual features; pretrained CNNs and
vision transformers are the standard. The guarantee is model-agnostic: it wraps any network's scores.

## Step 2. Dataset

**ISIC 2020** (SIIM-ISIC Melanoma Classification), the Kaggle 224 × 224 JPEG resize
(`nischaydnk/isic-2020-jpg-224x224-resized`):

- **Size.** 33,126 dermoscopy images from 2,056 patients; 584 melanomas (1.8%).
- **Audit.** 0 corrupt files; 433 duplicate groups, all within one patient.
- **Patient-level split** (seed 0, frozen as tag `data-v1`), stratified by whether the patient has a melanoma. No
  patient appears in two sets.

| Split | Patients | Images | Melanoma images (patients) | Use |
| --- | --- | --- | --- | --- |
| Train | 1,028 | 16,470 | 299 | fit the network |
| Validation | 206 | 3,075 | 60 | model selection, hyper-parameters |
| Calibration | 410 | 7,097 | 117 (85) | fit the NP threshold only |
| Test | 412 | 6,484 | 108 (86) | report |

**Why this dataset.** It is public and large. Its low prevalence and many images per patient match real screening.
Both properties matter for the guarantee.

## Step 3. Methods

### Models

- **Networks.** ImageNet-pretrained **ResNet-50** (CNN) and **ViT-S/16** (vision transformer), via `timm`, each with a
  single-logit head.
- **Baselines.** BCE with a class-balanced sampler; weighted BCE (natural sampling, positive weight = n_neg/n_pos);
  focal loss (γ = 2).

### The guarantee: NP umbrella threshold

- **Rule.** Flag a lesion if its logit is above `t`. Here `t` is the k-th lowest calibration-melanoma score, and `k`
  is the largest rank with `P(Binomial(n, α) ≤ k − 1) ≤ δ`. This needs n ≥ 59 calibration melanomas.
- **What it guarantees.** It holds for any model, in finite samples. The only assumption is exchangeability between
  calibration and new patients.
- **Our protocol change: count patients, not images.** The 117 calibration melanoma images come from only 85
  patients, and one patient's lesions score alike, so the images are not independent. We use **one random melanoma
  per calibration patient**: n = 85, k = 1, so the threshold is the lowest of the 85 scores and the effective level is
  `α_eff` = 1/85 ≈ 1.2%.
- **Why it matters.** Counting images (k = 2) broke the guarantee: 4.6–7.4% violations on the Week-1 models and up
  to 12% on the Week-2 models.

### Proposed: guarantee-aware primal-dual training

The training objective is

`L = FPR_τ + λ · (FNR_τ − α_eff + ξ) + β · R_QG`

- **Smooth rates.** `FPR_τ` and `FNR_τ` are sigmoid surrogates (temperature τ). They are measured at a training
  cutoff: the α_eff-quantile of a rolling bank of 512 recent melanoma logits.
- **Dual ascent.** λ is updated by dual ascent: it grows while the FNR budget is violated.
- **Regulariser.** `R_QG` (quantile gap) pulls the lower tail of the melanoma scores up toward the median, which is
  where the NP threshold sits.
- **Ablations.** CVaR instead of quantile gap; no regulariser; nominal target α = 5% instead of `α_eff`.
- **Same deployment rule.** Every method gets its deployment threshold from the same per-patient NP rule after
  training.

### Training protocol

- **Setup.** PyTorch 2.15 and timm 1.0.31 on an Apple M4 Pro GPU (MPS), fp32, batch size 32, AdamW with cosine decay.
- **Selection.** Models are selected on validation AUROC. Calibration and test images are scored once, after
  selection.
- **Schedule sweep (validation only).** It fixed Week 1's fast overfitting. ResNet-50 uses lr 1e-4 for 3 epochs;
  ViT-S/16 uses lr 1e-5 for 8 epochs.
- **Primal-dual pilots.** Five settings per backbone; we kept the best validation AUROC among those whose λ
  converged. λ settles above 0 (the constraint stays active) on both backbones.
- **Runs.** 7 methods × 2 backbones × 2 seeds = **28 runs**. Each was recorded from committed code, and the weights
  are in release `week2-models`.
- **Evaluation.** 500 random patient-level re-splits of the calibration + test patients (50/50), using the same splits
  for every method so comparisons are paired. A violation is a re-split whose test FNR exceeds 5%. We report it two
  ways: the patient-weighted test FNR is noisy and overstates; the pooled-population FNR is optimistic. The true rate
  lies between them.

## Step 4. Results

### RQ1: the guarantee holds; conventional thresholds do not

| Threshold rule | Violation rate (target ≤ 5%) | Specificity |
| --- | --- | --- |
| **NP, one melanoma per patient (ours)** | **1.4–4.6%** per run (pooled 0.0–0.8%) | 0.18–0.39 |
| NP, all images (ignores patient dependence) | 3.0–12.0% | 0.26–0.53 |
| Naive "95% of calibration melanomas" | 33–41% | 0.48–0.60 |
| Youden's J (ROC-optimal) | 95–100% | 0.64–0.83 |

Ranges are over all 28 runs. The specificity ranges for the NP and naive rows are means over the two seeds.

- **Validity is a property of the calibration rule, not the loss.** All 14 methods × backbones stay within δ. The
  naive rule fails about 1 time in 3 for every method.
- **The price is high.** Specificity at the guaranteed threshold is 0.18–0.39, about **600–800 unnecessary biopsies
  per 1,000 screened** (at 1.8% prevalence). The invalid naive threshold would give 0.48–0.60.
- **It is also unstable.** With k = 1 the threshold is a single calibration score, so specificity varies by 0.04–0.20
  (sd) across re-splits of the same model.
- **Cost vs calibration size** (sawtooth, `summary_sweep.png`).
  - While k = 1, more calibration patients lower specificity: n = 59 → 85 costs 0.02–0.08.
  - k = 2 would add 0.05–0.21, but it needs ≥ 93 independent melanoma patients. Reaching it by counting images
    violates in 8.7–16.8% of re-splits.

### RQ2: guarantee-aware training gives no consistent gain

NP specificity is the mean over seeds; Δ is paired against BCE, seed 0 / seed 1.

| Method | ResNet-50: NP spec. | Δ vs BCE | ViT-S/16: NP spec. | Δ vs BCE |
| --- | --- | --- | --- | --- |
| BCE | **0.390** | — | 0.223 | — |
| weighted BCE | 0.257 | −0.13 (−0.22 / −0.05) | 0.374 | +0.15 (+0.21 / +0.09) |
| focal | 0.372 | −0.02 (−0.09 / +0.05) | 0.331 | +0.11 (+0.18 / +0.03) |
| **proposed (α_eff + quantile gap)** | 0.332 | **−0.06 (−0.15 / +0.04)** | 0.266 | **+0.04 (+0.05 / +0.04)** |
| α_eff + CVaR | 0.309 | −0.08 (−0.08 / −0.09) | 0.183 | −0.04 (−0.02 / −0.06) |
| α_eff, no regulariser | 0.293 | −0.10 (−0.16 / −0.03) | **0.378** | +0.16 (+0.11 / +0.20) |
| nominal (α = 5%) | 0.267 | −0.12 (−0.19 / −0.05) | 0.332 | +0.11 (+0.16 / +0.06) |

1. **No consistent gain.** The proposed method is −0.06 vs BCE on ResNet-50 (the seeds disagree) and +0.04 on
   ViT-S/16 (both seeds, but small). On ViT, three simpler options gain 2.5–3.5× as much.
2. **Nothing beats BCE on ResNet-50.** On ViT almost everything does, because ViT BCE has an unusually low
   guaranteed specificity.
3. **The regulariser ranking flips between backbones.** ResNet: quantile gap > CVaR > none > nominal. ViT: none >
   nominal > quantile gap > CVaR. Each ranking holds at every calibration size.
4. **Seed variance is as large as the effects.** Up to ±0.15 over 2 seeds. Only 5 differences vs BCE keep their sign
   and exceed 0.05 on both seeds, and the proposed method is not one of them.
5. **AUROC does not predict the guarantee's cost.** ViT BCE has the best validation AUROC (0.921) and the worst
   baseline guaranteed specificity (0.223). The Spearman correlation between AUROC and NP specificity is 0.89 on
   ResNet, −0.21 on ViT and 0.04 overall. The cost is set by the lower tail of the melanoma scores, which AUROC does
   not measure.

### Qualitative: which melanomas are missed (Grad-CAM, split v1)

- **Different lesions, similar counts.** ResNet BCE misses 5 of 108 test melanomas at seed 0 and the proposed model
  misses 4; only 1 is shared. The constraint changes *which* lesions fall below the threshold, not how many.
- **Failure modes.**
  - BCE misses low-contrast, regular-looking light-brown lesions.
  - The proposed model misses hair-occluded, faint or small dark lesions.
- **One lesion splits the two families.** A hair-occluded melanoma is missed by 11 of 16 constrained runs but only 1
  of 12 baseline runs.
- **The heatmaps say little.** On missed lesions they are mostly flat or sit on the image border: the model finds
  little evidence for melanoma anywhere. Read them as "low evidence", not as attention to the border.
- **One outlier can set the threshold.** For ViT proposed seed 1, a single calibration melanoma with logit −31 sets
  the threshold.

## Step 5. Conclusions

**Insights**

1. **A finite-sample guarantee on sensitivity is achievable and verifiable** with a few lines of calibration code, on
   any network. The usual operating points (naive 95%, Youden) violate it in 33–100% of re-splits.
2. **Calibration positives must be counted per patient.** Treating correlated images as independent breaks the
   guarantee (up to 12% violations). That correction alone moves the threshold from k = 2 to k = 1.
3. **The guarantee is expensive at this sample size.** With 85 calibration melanoma patients, k = 1 costs about
   600–800 unnecessary biopsies per 1,000. More calibration patients is the most direct lever.
4. **Training for the guaranteed operating point did not help reliably** (negative result for RQ2). The constrained
   loss converges and reshapes the lower tail of the scores, but its gain over standard losses is within seed noise.

**Limitations**

- 2 training seeds per configuration, so differences are not statistically established.
- A single dataset at 224 px, without patient metadata (age, site). AUROC 0.84–0.92 is below the state of the art.
- Schedules were tuned with BCE only; weighted BCE may be under-trained on ResNet-50.
- Primal-dual settings were selected on validation AUROC, not on the guaranteed specificity.
- The re-splits reuse one finite pool of calibration and test patients.
- The guarantee assumes deployment patients resemble calibration patients; no distribution shift was tested.

**Future work**

- More calibration melanoma patients (≥ 93 gives k = 2), possibly pooled across sites.
- Patient-level guarantees that use all of a patient's lesions.
- Select constrained models on validation NP specificity instead of AUROC.
- More seeds, higher resolution and metadata.
- Conformal risk control and partial-AUC baselines.
- Shift-robust calibration (another hospital or dataset).

## Slide plan

**In-class version: up to 5 minutes.** Use slides 1, 2, 4, 6, 7, 8, 11 and 12, about 35 seconds each.

**Video: up to 15 minutes.** Use all 13 slides, about 1 minute each, with 2 minutes on slides 7–9. The submission
bullet in the brief mentions a 5-minute video; a recording of up to 5 minutes meets both limits.

| # | Slide | Content | Figure |
| --- | --- | --- | --- |
| 1 | Title | Guarantee-aware melanoma screening; team; course | — |
| 2 | Problem | Triage, false-negative cost, "95% on paper ≠ 95% on patients"; RQ1, RQ2 | — |
| 3 | Dataset | ISIC 2020 numbers, prevalence 1.8%, patient-level split table | — |
| 4 | NP umbrella threshold | Rule, n ≥ 59, k, `α_eff`; per-patient counting (85 patients → k = 1) | `results/week1_patient/sweep/calibration_size_sweep.png` |
| 5 | Models and baselines | ResNet-50, ViT-S/16; BCE, weighted BCE, focal; training setup and schedule sweep | — |
| 6 | Proposed loss | Primal-dual equation, memory bank, quantile gap; ablations | `results/week2/figs/resnet50_primal_dual-seed0_dual.png` |
| 7 | RQ1: validity | Threshold-rule table (ours vs image-level vs naive vs Youden) | `results/week2/figs/resnet50_primal_dual-seed0_scores.png` |
| 8 | RQ1: cost | 600–800 biopsies/1,000; sawtooth vs n; k = 2 needs 93 patients | `results/week2/summary/summary_sweep.png` |
| 9 | RQ2: comparison | RQ2 table; no consistent gain | `results/week2/summary/summary_methods.png` |
| 10 | Ablation and AUROC | Ranking flips between backbones; AUROC ≠ guaranteed specificity | — |
| 11 | Failure cases | Grad-CAM pair; different lesions missed; hair-occluded lesion | `results/week2/figs/resnet50_bce-seed0_gradcam.png`, `results/week2/figs/resnet50_primal_dual-seed0_gradcam.png` |
| 12 | Conclusions | Four insights | — |
| 13 | Limitations and future work | As above; code link | — |

## Reproducibility

- **Code.** <https://github.com/chikien07012006/Guarantee-aware-medical-screening> (`main`). Use `scripts/setup.sh`
  for setup.
- **Releases.** Weights are in `week1-baselines` and `week2-models`; the split is tagged `data-v1`.
- **Reproduce every table above from the committed scores** (CPU, about 2 minutes; the output matches the committed
  results exactly):

  ```bash
  RUNS=results/week2/run_artifacts scripts/final_eval.sh --skip-gradcam
  ```
