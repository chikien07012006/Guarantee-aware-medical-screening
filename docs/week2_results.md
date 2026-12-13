# Week-2 results

Status on **11 Dec 2026** (final; unchanged at submission on 13 Dec). Week 2 changed the calibration protocol, answered RQ1 on the Week-1 models, and
implemented and **ran** the proposed method, its ablations and the baselines on both backbones (28 runs, 2 seeds).
**RQ2 has its final answer** (500 re-splits, §5): the guarantee holds for every method, and the proposed method
gives **no consistent gain** in guaranteed specificity.

| Part | Status | Where |
| --- | --- | --- |
| Per-patient NP calibration (protocol change) | Done | [`results/week1_patient/`](../results/week1_patient/README.md) |
| RQ1: guarantee validity, 500 re-splits | Done on the Week-1 models (§2) and on all 28 Week-2 runs (§5) | §2, §5 |
| RQ1: cost vs calibration size | Done on the Week-1 models (§3) and the Week-2 runs (§5.3) | §3, §5.3 |
| Overfitting fix (validation-only schedule sweep) | Done on both backbones | §4 |
| Primal-dual pilots | Done: ResNet 5/5 converged, ViT 2/5 | §4 |
| Main comparison: 7 methods × 2 backbones × 2 seeds | Done (28 runs) | §4 |
| RQ2: specificity at the guaranteed threshold | **Done, 500 re-splits** (checked: §5.6) | §5 |
| Grad-CAM on false negatives | Done on the final runs (ResNet BCE vs proposed; ViT proposed) | §5.5 |

§2–3 use α = δ = 0.05, split v1 (seed 0) and 500 patient-level calibration/test re-splits (seed 0).
They come from the Week-1 checkpoints with **one training seed per model**, so they show resampling variability
only, not training variability.

## 1. Protocol change: one melanoma per calibration patient

The NP threshold is now fitted on **one randomly chosen melanoma image per calibration patient** (team decision,
5 Dec). Split v1's 117 calibration melanoma images come from 85 patients, and a patient's melanomas score alike,
so counting images overstates the number of independent positives the guarantee relies on. With n = 85 the NP
rank is k = 1 (the threshold is the lowest calibration melanoma score) and `alpha_eff` = 1/85 ≈ 1.2%; image-level
calibration had n = 117, k = 2, `alpha_eff` ≈ 1.7%.

The guarantee now reads: for a new patient from the same population and one of their melanomas chosen at random,
the probability it is missed is at most 5%, with 95% confidence over the calibration draw. The primary violation
estimate therefore uses the **patient-weighted** test FNR (each test melanoma patient weighs 1).

Image-level calibration is kept as a secondary method (`np_umbrella_image`) to show what the shortcut would claim.

## 2. RQ1: does the guarantee hold, and what do the usual thresholds do?

Violation = share of the 500 re-splits whose threshold, fitted on that re-split's calibration set, has
test FNR > 5%. Target: ≤ 5%.

| Model | NP, per patient (primary) | NP, all images (secondary) | Naive rank ("95% on paper") | Youden / probability 0.5 |
| --- | --- | --- | --- | --- |
| ResNet-50 BCE | **2.6%** | 7.4% | 34.8% | 99.6% / 100% |
| ResNet-50 weighted BCE | **2.6%** | 6.4% | 40.8% | 100% / 100% |
| ResNet-50 focal | **1.6%** | 4.6% | 36.8% | 100% / 100% |
| ViT-S/16 BCE | **2.2%** | 6.2% | 38.6% | 99.8% / 100% |

Violations judged by patient-weighted test FNR. Specificity at each threshold (mean ± sd over re-splits):

| Model | Test AUROC | NP, per patient | NP, all images | Naive rank |
| --- | --- | --- | --- | --- |
| ResNet-50 BCE | 0.874 | 0.207 ± 0.158 | 0.368 ± 0.109 | 0.549 ± 0.049 |
| ResNet-50 weighted BCE | 0.861 | 0.405 ± 0.047 | 0.439 ± 0.047 | 0.514 ± 0.033 |
| ResNet-50 focal | 0.874 | 0.361 ± 0.065 | 0.439 ± 0.045 | 0.519 ± 0.036 |
| ViT-S/16 BCE | 0.899 | 0.274 ± 0.149 | 0.411 ± 0.105 | 0.572 ± 0.045 |

Findings:

1. **The per-patient guarantee holds** for all four models (1.6–2.6% violations, target ≤ 5%).
2. **The usual practice fails.** Tuning the threshold to 95% sensitivity on the calibration set (naive rank)
   misses the target in 35–41% of re-splits; Youden's J and probability 0.5 essentially always do.
3. **Image-level calibration is not safe here.** It exceeds 5% for 3 of 4 models, consistent with correlated
   images from one patient making k = 2 too aggressive.
4. **The guarantee is expensive and unstable.** At the valid per-patient threshold, specificity is 0.21–0.41,
   i.e. roughly 585–780 unnecessary biopsies per 1,000 screened at ISIC's 1.8% prevalence. For ResNet-50 BCE and
   ViT the sd over re-splits is ≈ 0.15, because the threshold is a single score: the lowest calibration melanoma.
5. **AUROC does not predict the guaranteed cost.** ViT has the best AUROC (0.899) but the second-lowest guaranteed
   specificity; weighted BCE has the lowest AUROC (0.861) but the highest. What matters is the lower tail of the
   melanoma scores, which is what the proposed method targets.

Full table (all methods, Wilson CIs, image- and pool-based estimates):
[`results/week1_patient/results.md`](../results/week1_patient/results.md).

## 3. RQ1: how does the cost change with calibration size?

Calibration positives subsampled (nested) to n, NP rank recomputed for each n, same 500 re-splits.
Mean specificity at the NP threshold:

| Model | per patient, n = 59 (k = 1) | n = 70 (k = 1) | n = 85 (k = 1) | all images, n = 92 (k = 1) | all images, n = 93 (k = 2) |
| --- | --- | --- | --- | --- | --- |
| ResNet-50 BCE | 0.284 | 0.253 | 0.211 | 0.221 | 0.404 (violation 12.0%) |
| ResNet-50 weighted BCE | 0.424 | 0.416 | 0.405 | 0.388 | 0.454 (violation 11.2%) |
| ResNet-50 focal | 0.392 | 0.376 | 0.361 | 0.376 | 0.453 (violation 7.2%) |
| ViT-S/16 BCE | 0.340 | 0.309 | 0.275 | 0.276 | 0.442 (violation 9.4%) |

Findings:

1. **Sawtooth, not a smooth curve.** While k stays 1 (n = 59–92), more calibration positives make specificity
   *worse*: the threshold is the minimum of more scores. Going from 59 to 85 patients costs 0.02–0.07. At n = 93
   the rank steps to k = 2 and specificity jumps by 0.07–0.18. Split v1's 85 patients sit at the expensive end
   of the k = 1 segment, and per-patient calibration never reaches k = 2 on this dataset.
2. **Safety tracks the theoretical bound.** Per-patient violations fall with n roughly as P(Bin(n, α) ≤ k−1)
   (bound 4.8% at n = 59, 1.3% at n = 85). The test-FNR estimate runs 0–3 points above the bound
   (at n = 59: 5.0–7.8% vs bound 4.8%) because a finite test set overstates violations; the pooled-population
   estimate runs below it (2.6–3.2% at n = 59). The truth lies between.
3. **The k = 2 jump is unsafe with correlated images.** Image-level calibration at n = 93–98 violates in
   6.4–12% of re-splits (bound 4–5%).

Open question (not decided): n = 85 is more conservative than δ requires (bound 1.3%). Fixing a smaller n
before looking at any scores would raise specificity while keeping the bound ≤ 5%, at the cost of discarding
calibration patients. It must not be chosen by looking at test results.

Data: [`sweep.md`](../results/week1_patient/sweep/sweep.md);
figure: [`calibration_size_sweep.png`](../results/week1_patient/sweep/calibration_size_sweep.png).

## 4. Week-2 training: what was run

All runs: MPS on an M4 Pro, fp32, split v1, model selection on validation AUROC; calibration and test are scored
once after training. Manifests record `dirty: false`. Run directories: `outputs/week2/` (not committed).

**Overfitting fix** (`src/training/experiments.py --stage tune`; BCE; seed 0; validation only). Learning rate
{1e-4, 3e-5, 1e-5} × epochs {3, 8}, chosen by best validation AUROC:

| Backbone | Selected | Val AUROC (best epoch) | Runner-up | Run time |
| --- | --- | --- | --- | --- |
| ResNet-50 | lr 1e-4, 3 epochs | 0.880 (1) | 0.875 (lr 1e-4, 8 epochs) | ~8 min |
| ViT-S/16 | lr 1e-5, 8 epochs | 0.922 (4) | 0.919 (lr 3e-5, 3 epochs) | ~19 min |

No ResNet trial peaks at epoch 0 (Week 1: epochs 0–3). Longer ResNet training lowers train loss without raising
validation AUROC. The ViT choice wins by 0.003, which is within noise for 60 validation melanomas.

**Proposed method** (`src/training/primal_dual.py`, `loss: primal_dual`):

```text
L = FPR_τ(θ, t) + λ · (FNR_τ(θ, t) − α_eff + ξ) + β · R(θ)
```

- Smooth rates: sigmoid surrogates with temperature τ (default 0.25).
- Training threshold `t`: the ⌈α_eff · m⌉-th lowest score in a rolling bank of the last m ≤ 512 melanoma logits; detached.
- Dual ascent: λ ← max(0, λ + η · (FNR_τ − α_eff + ξ)).
- `α_eff` = 1/85 from the per-patient calibration count, known before training.
- R: quantile gap (bank median minus training cutoff; default), CVaR of the lower tail, or none.
- The deployment threshold is fitted afterwards with the same per-patient NP rule as every baseline.

**Pilots** (`--stage pilot`; five settings: default, τ = 0.15, η = 0.4, ξ = 0.002, β = 0.05; validation only).
Selection keeps the best validation AUROC among variants whose dual converged: the mean surrogate FNR over the last
quarter of steps is within one target of its budget, and mean λ changes by ≤ 10% between the last two quarters.

| Backbone | Converged | Selected | Val AUROC (vs BCE) | Final λ | Notes |
| --- | --- | --- | --- | --- | --- |
| ResNet-50 | 5 / 5 | default | 0.863 (−0.017) | 4.0 | surrogate FNR within 0.008 of budget in every variant |
| ViT-S/16 | 2 / 5 | default | 0.889 (−0.033) | 3.8 | η = 0.4 diverged (λ 34); ξ and β drifted 11–12% |

λ settles at a positive value, so the constraint stays active. The constrained models rank slightly worse
overall (lower validation AUROC); the question is whether they do better at the guaranteed threshold.

**Main comparison** (`--stage final`, seeds 0 and 1, both backbones; 28 runs):

| Group | Runs |
| --- | --- |
| Baselines | BCE (balanced sampler), weighted BCE (natural sampling), focal |
| Proposed | primal-dual at `α_eff` + quantile gap |
| Ablations | `α_eff` + CVaR; `α_eff` without regulariser; nominal-level Lagrangian (target α = 5%, no regulariser) |

## 5. RQ2: does the proposed method raise guaranteed specificity? (final, 500 re-splits)

500 patient-level calibration/test re-splits (seed 0, the same masks for every run, so methods are paired), 2 training
seeds per configuration, α = δ = 0.05, per-patient NP threshold (n = 85, k = 1). Source:
[`results/week2/summary/summary.md`](../results/week2/summary/summary.md) (per-run detail:
[`results/week2/results.md`](../results/week2/results.md)).

| Backbone | Method | Test AUROC | NP specificity | Unnecessary biopsies / 1,000 | Δ vs BCE (seed 0 / seed 1) | NP violation (worst seed) | Naive-rank violation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-50 | BCE | 0.870 | 0.390 ± 0.086 | 599 | — | 2.8% (3.0%) | 36.7% |
| ResNet-50 | weighted BCE | 0.835 | 0.257 ± 0.037 | 730 | −0.134 (−0.22 / −0.05) | 2.3% (2.6%) | 39.0% |
| ResNet-50 | focal | 0.865 | 0.372 ± 0.014 | 616 | −0.018 (−0.09 / +0.05) | 2.9% (3.6%) | 35.0% |
| ResNet-50 | **proposed: α_eff + quantile gap** | 0.848 | 0.332 ± 0.046 | 656 | **−0.058 (−0.15 / +0.04)** | 3.2% (4.2%) | 37.7% |
| ResNet-50 | α_eff + CVaR | 0.858 | 0.309 ± 0.094 | 679 | −0.081 (−0.08 / −0.09) | 2.7% (3.2%) | 37.8% |
| ResNet-50 | α_eff, no regulariser | 0.853 | 0.293 ± 0.003 | 694 | −0.097 (−0.16 / −0.03) | 1.9% (2.0%) | 36.7% |
| ResNet-50 | nominal (α) | 0.843 | 0.267 ± 0.015 | 720 | −0.123 (−0.19 / −0.05) | 2.4% (2.6%) | 38.8% |
| ViT-S/16 | BCE | 0.914 | 0.223 ± 0.086 | 763 | — | 2.8% (3.2%) | 37.2% |
| ViT-S/16 | weighted BCE | 0.910 | 0.374 ± 0.001 | 615 | +0.151 (+0.21 / +0.09) | 2.7% (3.0%) | 34.0% |
| ViT-S/16 | focal | 0.915 | 0.331 ± 0.019 | 658 | +0.107 (+0.18 / +0.03) | 3.2% (4.0%) | 40.9% |
| ViT-S/16 | **proposed: α_eff + quantile gap** | 0.888 | 0.266 ± 0.082 | 721 | **+0.043 (+0.05 / +0.04)** | 2.8% (3.2%) | 37.3% |
| ViT-S/16 | α_eff + CVaR | 0.894 | 0.183 ± 0.057 | 803 | −0.041 (−0.02 / −0.06) | 3.2% (3.4%) | 38.9% |
| ViT-S/16 | α_eff, no regulariser | 0.888 | 0.378 ± 0.154 | 611 | +0.155 (+0.11 / +0.20) | 4.0% (4.6%) | 35.5% |
| ViT-S/16 | nominal (α) | 0.905 | 0.332 ± 0.014 | 656 | +0.108 (+0.16 / +0.06) | 2.4% (3.4%) | 37.5% |

NP specificity: mean over re-splits at the per-patient NP threshold, then mean ± sd over the 2 training seeds.
Unnecessary biopsies: benign lesions flagged per 1,000 screened at ISIC's 1.8% prevalence, from that specificity.
NP violation: share of re-splits with patient-weighted test FNR > 5% (target ≤ 5%). Δ: paired, same seed and
re-splits.

### 5.1 Guarantee validity (RQ1 on the Week-2 models)

- **The per-patient NP threshold holds for all 28 runs.** Violations are 1.4–4.6% per run (patient-weighted test
  FNR) and 0.0–0.8% on the pooled population; the true rate lies between, and both are below δ = 5%.
- **The usual threshold fails.** "95% of calibration melanomas" (naive rank) violates in 33–41% of re-splits,
  for every method. The guarantee is a property of the calibration rule, not of the training loss.

### 5.2 Guarantee cost

- At the guaranteed threshold, specificity is **0.18–0.39**, i.e. **about 600–800 unnecessary biopsies per 1,000**
  screened. The naive (invalid) threshold would give 0.48–0.60. The price of a valid guarantee is 0.13–0.40
  specificity, largest for ViT BCE (0.34) and ViT CVaR (0.40).
- The cost is unstable: within one run the sd over re-splits is 0.04–0.20, because with k = 1 the threshold is
  the single lowest calibration melanoma score. On split v1 alone the seed-averaged values range from 0.13 to 0.50
  specificity; single-split numbers should not be quoted without the re-split mean.

### 5.3 Cost vs calibration size

Same sawtooth as in Week 1 (§3), now on all 28 runs ([`summary_sweep.png`](../results/week2/summary/summary_sweep.png),
[`sweep.md`](../results/week2/sweep/sweep.md)):

- While k = 1, more calibration patients lower specificity: n = 59 → 85 costs 0.02–0.08 for every method.
- What k = 2 would buy: at n = 93 (image-level, the only way to reach it here) specificity rises by 0.05–0.21 over
  n = 92, but those image-level thresholds violate in **8.7–16.8%** of re-splits, so the gain is not available
  safely on this dataset. Reaching k = 2 safely needs ≥ 93 independent melanoma patients in calibration.
- Per-patient violations at n = 59 are 6.1–7.8% on the (noisy, overstating) test estimate vs a 4.8% bound; at
  n = 85, 1.9–4.0% vs 1.3%. The pooled-population estimate (optimistic) is 1.6–3.6% at n = 59 and 0.0–0.6% at
  n = 85, both below the bound. The true rate lies between the two estimates, so this is not evidence of a broken
  guarantee: a finite test set (86 melanoma patients) makes a re-split's FNR exceed 5% by chance even when the
  population FNR does not.

### 5.4 RQ2 verdict and ablation

1. **No consistent gain from the proposed method.** ResNet-50: −0.058 vs BCE, seeds disagree (−0.15 / +0.04).
   ViT-S/16: +0.043, both seeds positive but small. On ViT three simpler options gain 2.5–3.5× as much (weighted BCE
   +0.151, constraint without regulariser +0.155, focal +0.107). This is a negative result for RQ2.
2. **Nothing beats BCE on ResNet-50.** Every alternative has lower mean NP specificity; only focal and the proposed
   method win on one of two seeds. On ViT, every alternative except CVaR beats BCE on both seeds — ViT BCE has an
   unusually low guaranteed specificity (0.223), so the ViT gains say more about BCE's lower tail than about the
   alternatives.
3. **The regulariser ranking does not replicate across backbones.** ResNet-50: quantile gap > CVaR > none >
   nominal. ViT-S/16: none > nominal > quantile gap > CVaR. Each ranking holds at every calibration size
   n = 59–85, so it is not a sweep artefact; it differs between backbones.
4. **α vs α_eff.** Training at the effective level instead of the nominal 5% helps on ResNet (+0.026) and on ViT
   without a regulariser (+0.046) — but on ResNet neither reaches BCE.
5. **Seed variance is as large as most effects.** The sd over 2 seeds reaches 0.08–0.15 for several methods. Only
   five differences vs BCE have the same sign and |Δ| > 0.05 on both seeds: gains for ViT weighted BCE, ViT α_eff
   without regulariser and ViT nominal; losses for ResNet CVaR and ResNet nominal. The proposed method is not among
   them. Nothing is established with 2 seeds; a third was not run (deadline).
6. **AUROC predicts guaranteed specificity on ResNet but not on ViT.** Spearman correlation of test AUROC with NP
   specificity over the 7 methods: ResNet-50 0.89, ViT-S/16 −0.21, both backbones together 0.04. ViT BCE has the
   highest validation AUROC (0.921) and the lowest baseline NP specificity (0.223). What sets the cost is the lower
   tail of the melanoma scores, which AUROC does not measure.

### 5.5 Failure cases (Grad-CAM, final runs)

Test melanomas below each run's per-patient NP threshold on split v1 (seed-0 calibration draw), with Grad-CAM for
the logit. Figures: [`resnet50_bce-seed0_gradcam.png`](../results/week2/figs/resnet50_bce-seed0_gradcam.png),
[`resnet50_primal_dual-seed0_gradcam.png`](../results/week2/figs/resnet50_primal_dual-seed0_gradcam.png),
[`vit_s16_primal_dual-seed0_gradcam.png`](../results/week2/figs/vit_s16_primal_dual-seed0_gradcam.png)
(at most 4 misses per figure, one per patient).

| Run | NP threshold (logit) | Test melanomas missed (of 108) |
| --- | --- | --- |
| ResNet-50 BCE, seed 0 / 1 | −2.68 / −4.54 | 5 / 0 |
| ResNet-50 proposed, seed 0 / 1 | −0.06 / −0.44 | 4 / 3 |
| ViT-S/16 BCE, seed 0 / 1 | −9.95 / −7.42 | 0 / 0 |
| ViT-S/16 proposed, seed 0 / 1 | −7.53 / −31.18 | 1 / 0 |

- **The constraint changes which melanomas are missed, not how many.** ResNet BCE and the proposed model share 1 of
  their 5 and 4 seed-0 misses and none at seed 1. The proposed model's threshold sits much higher on the logit scale
  (−0.06 vs −2.68), but the misses are comparable in number.
- **Visible failure modes.** BCE misses are mostly regular-looking, light-brown lesions with low contrast to the skin;
  the proposed model also misses a dark, well-demarcated lesion, a small dark lesion, a lesion covered by dense hair
  and a faint lesion on pale skin.
- **One lesion separates constrained from baseline training.** The hair-occluded melanoma (test row 18887) falls
  below the NP threshold in 12 of the 28 runs: **11 of the 16 constrained runs** (proposed, CVaR, no regulariser,
  nominal; both backbones) but only **1 of the 12 baseline runs** (ResNet focal, seed 1). One plausible reading (not
  tested): the constraint raises most melanoma scores and the threshold with them, while this occluded lesion stays
  low. A single lesion is anecdotal, but it suggests the constraint reshapes the lower tail rather than lifting it
  uniformly.
- **The heatmaps carry little information.** On misses, Grad-CAM is mostly flat or concentrated on an image corner or
  border, not on the lesion: the model finds little evidence for melanoma anywhere in these images. Read them as
  "low evidence", not as the model attending to the corner.
- **ViT thresholds are very low.** Both ViT BCE runs miss no test melanoma because their thresholds (−10 and −7) sit
  far down the logit scale; ViT proposed seed 1 has a threshold of −31 because one calibration melanoma scores −31.
  With k = 1 a single calibration outlier sets the threshold, which is the instability in §5.2. No ViT
  BCE-vs-proposed Grad-CAM pair exists for this reason.

### 5.6 Checks (11 Dec)

- All 28 manifests: `dirty: false`; 14 runs at commit `ca5be39` (ResNet-50), 14 at `dc2ffeb` (ViT-S/16);
  `n_cal_pos` = 85 and `alpha_eff` = 1/85 in every manifest.
- NP threshold recomputed independently (one melanoma per calibration patient, seed 0, lowest of 85 logits) for all
  28 runs: identical thresholds and specificities. Example `resnet50_primal_dual-seed0`: t = −0.063, 4 of 108 test
  melanomas missed, specificity 0.520.
- 500 vs 100 re-splits: every method's mean NP specificity within ±0.01; no per-seed Δ changes sign.
- Pooled-population violation ≤ test-FNR violation for every run and NP method, as expected (pooled is optimistic,
  test is noisy).

Reproduce:

```bash
python -m src.training.experiments --stage all                          # tune -> pilot -> final (both backbones)
RUNS=results/week2/run_artifacts scripts/final_eval.sh --skip-gradcam   # -> results/week2/ (CPU, minutes)
```

## 6. Caveats

- One training seed per Week-1 model in §2–3; two seeds per Week-2 configuration in §5. Differences between methods
  are mostly within seed variance; none is statistically established.
- Each backbone's schedule was tuned on BCE only. Weighted BCE (natural sampling) may be under-trained on ResNet's
  3-epoch schedule (val AUROC 0.82–0.83 vs 0.86 in Week 1).
- The primal-dual settings were chosen on validation AUROC among converged variants. Constrained models score 0.02–0.03
  lower validation AUROC than BCE.
- Re-splits reuse one pool of calibration ∪ test patients, so they are not independent datasets; Wilson
  intervals reflect resampling noise only.
- Images are a 224 px third-party resize without age/sex/site metadata; AUROCs (0.86–0.90) are below top
  published ISIC 2020 results.
- The guarantee assumes deployment patients come from the same distribution as the calibration patients.
- The ViT schedule (lr 1e-5, 8 epochs) won its tuning by 0.003 validation AUROC, within noise.
- One dataset only (ChestX-ray14 was dropped); partial-AUC and conformal-risk-training baselines were not run.

## 7. Figures for the report and slides

| Figure | File |
| --- | --- |
| RQ2: NP specificity and violation rate per method (bars = mean, dots = seeds) | [`results/week2/summary/summary_methods.png`](../results/week2/summary/summary_methods.png) |
| RQ1: cost and safety vs calibration size, per method | [`results/week2/summary/summary_sweep.png`](../results/week2/summary/summary_sweep.png) |
| Score distributions with the four thresholds (proposed, ResNet seed 0) | [`results/week2/figs/resnet50_primal_dual-seed0_scores.png`](../results/week2/figs/resnet50_primal_dual-seed0_scores.png) |
| λ trajectory and surrogate rates during training | [`results/week2/figs/resnet50_primal_dual-seed0_dual.png`](../results/week2/figs/resnet50_primal_dual-seed0_dual.png) |
| Per-patient vs image-level calibration (Week-1 models) | [`results/week1_patient/sweep/calibration_size_sweep.png`](../results/week1_patient/sweep/calibration_size_sweep.png) |
| Grad-CAM on caught melanomas (true positives), ResNet BCE vs proposed | [`resnet50_bce-seed0_gradcam_tp.png`](../results/week2/figs/resnet50_bce-seed0_gradcam_tp.png), [`resnet50_primal_dual-seed0_gradcam_tp.png`](../results/week2/figs/resnet50_primal_dual-seed0_gradcam_tp.png) |
| Slide versions of the figures above (large text) | [`results/week2/slide_figs/`](../results/week2/slide_figs/) |
| Grad-CAM pair, ResNet BCE vs proposed (seed 0) | [`resnet50_bce-seed0_gradcam.png`](../results/week2/figs/resnet50_bce-seed0_gradcam.png), [`resnet50_primal_dual-seed0_gradcam.png`](../results/week2/figs/resnet50_primal_dual-seed0_gradcam.png) |

## Reproduce §2–3 (CPU only, from the committed scores)

```bash
python -m src.evaluation.evaluate results/week1/run_artifacts/* --splits 500 --out results/week1_patient
python -m src.evaluation.sweep results/week1/run_artifacts/* --splits 500 --out results/week1_patient/sweep
```
