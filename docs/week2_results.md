# Week-2 results

Status on **11 Dec 2026**. Week 2 changed the calibration protocol, answered RQ1 on the Week-1 models, and
implemented and **ran** the proposed method, its ablations and the baselines on both backbones (28 runs, 2 seeds).
RQ2 has an **exploratory** answer (100 re-splits, §5). The final 500-split evaluation is pending.

| Part | Status | Where |
| --- | --- | --- |
| Per-patient NP calibration (protocol change) | Done | [`results/week1_patient/`](../results/week1_patient/README.md) |
| RQ1: guarantee validity, 500 re-splits | Done on the 4 Week-1 models (1 training seed each) | §2 |
| RQ1: cost vs calibration size | Done on the 4 Week-1 models | §3 |
| Overfitting fix (validation-only schedule sweep) | Done on both backbones | §4 |
| Primal-dual pilots | Done: ResNet 5/5 converged, ViT 2/5 | §4 |
| Main comparison: 7 methods × 2 backbones × 2 seeds | Done (28 runs) | §4 |
| RQ2: specificity at the guaranteed threshold | **Exploratory** (100 re-splits); 500-split run pending | §5 |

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

## 5. RQ2 (exploratory, 100 re-splits): does the proposed method raise guaranteed specificity?

**Exploratory, not the final estimate.** 100 patient-level re-splits per run, mean ± sd over 2 training seeds.
Source: `outputs/week2/eval100/summary/summary.md`. The 500-split run will replace these numbers (`results/week2/`).

| Backbone | Method | Test AUROC | NP specificity | Δ vs BCE (seed 0 / seed 1) | NP violation (worst seed) | Naive-rank violation |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-50 | BCE | 0.870 | 0.386 ± 0.093 | — | 4.0% (7.0%) | 35.0% |
| ResNet-50 | weighted BCE | 0.835 | 0.266 ± 0.032 | −0.121 (−0.21 / −0.03) | 2.0% (3.0%) | 40.0% |
| ResNet-50 | focal | 0.865 | 0.371 ± 0.006 | −0.015 (−0.09 / +0.06) | 1.5% (3.0%) | 31.5% |
| ResNet-50 | **proposed: α_eff + quantile gap** | 0.848 | 0.339 ± 0.042 | **−0.048 (−0.14 / +0.05)** | 4.0% (6.0%) | 31.0% |
| ResNet-50 | α_eff + CVaR | 0.858 | 0.305 ± 0.097 | −0.081 (−0.08 / −0.08) | 2.5% (3.0%) | 35.0% |
| ResNet-50 | α_eff, no regulariser | 0.853 | 0.289 ± 0.001 | −0.097 (−0.16 / −0.03) | 2.0% (2.0%) | 31.5% |
| ResNet-50 | nominal (α) | 0.843 | 0.265 ± 0.009 | −0.121 (−0.19 / −0.05) | 1.5% (2.0%) | 36.5% |
| ViT-S/16 | BCE | 0.914 | 0.229 ± 0.093 | — | 2.5% (3.0%) | 36.0% |
| ViT-S/16 | weighted BCE | 0.910 | 0.381 ± 0.007 | +0.152 (+0.22 / +0.08) | 4.0% (5.0%) | 33.5% |
| ViT-S/16 | focal | 0.915 | 0.337 ± 0.020 | +0.108 (+0.19 / +0.03) | 3.0% (3.0%) | 38.5% |
| ViT-S/16 | **proposed: α_eff + quantile gap** | 0.888 | 0.269 ± 0.092 | **+0.040 (+0.04 / +0.04)** | 3.5% (4.0%) | 35.0% |
| ViT-S/16 | α_eff + CVaR | 0.894 | 0.181 ± 0.062 | −0.048 (−0.03 / −0.07) | 3.0% (3.0%) | 38.5% |
| ViT-S/16 | α_eff, no regulariser | 0.888 | 0.379 ± 0.154 | +0.150 (+0.11 / +0.19) | 4.5% (5.0%) | 33.0% |
| ViT-S/16 | nominal (α) | 0.905 | 0.337 ± 0.014 | +0.108 (+0.16 / +0.05) | 2.5% (5.0%) | 36.5% |

NP specificity is the mean over re-splits at the per-patient NP threshold. NP violation is the share of re-splits
with patient-weighted test FNR > 5% (target ≤ 5%).

**Reading (exploratory):**

1. **The guarantee holds for every method on both backbones.** Mean violations are 1.5–4.5%; single seeds reach up
   to 7% (ResNet BCE), within the noise of 100 re-splits. The naive "95% of calibration melanomas" threshold fails
   31–40% of the time.
2. **No consistent gain from the proposed method.** It is below BCE on ResNet-50 (−0.048; seeds disagree) and above
   BCE on ViT-S/16 (+0.040, both seeds). On ViT three simpler options gain about three times as much.
3. **The quantile-gap regulariser does not replicate.** It is the best constrained variant on ResNet (quantile gap >
   CVaR > none > nominal at every calibration size n = 59–85) but not on ViT (none > nominal > quantile gap > CVaR).
4. **Seed variance is as large as the effects.** The sd over 2 seeds reaches 0.09–0.15 for several methods, so most
   differences are not established. A third seed was not run (deadline).
5. **Better AUROC does not mean a cheaper guarantee.** ViT BCE has the highest test AUROC (0.914) and the lowest
   baseline NP specificity (0.229). This repeats the Week-1 finding (§2).
6. **False negatives (Grad-CAM, seed 0, split v1).** ResNet BCE misses 5 test melanomas and the proposed model 4;
   only 1 is shared, so the constraint changes *which* lesions fall below the threshold. Missed lesions include
   hair-occluded, low-contrast and regular-looking brown lesions. The heatmaps are mostly flat: a missed melanoma has
   little evidence for melanoma, so the maps say little about where the model looks. ViT BCE seed 0 has no test
   false negatives at its (very low) threshold.

Reproduce:

```bash
python -m src.training.experiments --stage all      # tune -> pilot -> final (both backbones)
SPLITS=100 OUT=outputs/week2/eval100 scripts/final_eval.sh   # this exploratory pass
scripts/final_eval.sh                               # final: 500 re-splits -> results/week2/
```

## 6. Caveats

- One training seed per Week-1 model in §2–3; two seeds per Week-2 configuration in §5. Differences between methods
  are mostly within seed variance.
- Each backbone's schedule was tuned on BCE only. Weighted BCE (natural sampling) may be under-trained on ResNet's
  3-epoch schedule (val AUROC 0.82–0.83 vs 0.86 in Week 1).
- The primal-dual settings were chosen on validation AUROC among converged variants. Constrained models score 0.02–0.03
  lower validation AUROC than BCE.
- Re-splits reuse one pool of calibration ∪ test patients, so they are not independent datasets; Wilson
  intervals reflect resampling noise only.
- Images are a 224 px third-party resize without age/sex/site metadata; AUROCs (0.86–0.90) are below top
  published ISIC 2020 results.
- The guarantee assumes deployment patients come from the same distribution as the calibration patients.

## Reproduce §2–3 (CPU only, from the committed scores)

```bash
python -m src.evaluation.evaluate results/week1/run_artifacts/* --splits 500 --out results/week1_patient
python -m src.evaluation.sweep results/week1/run_artifacts/* --splits 500 --out results/week1_patient/sweep
```
