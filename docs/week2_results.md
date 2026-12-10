# Week-2 results

Status on **10 Dec 2026**. Week 2 changed the calibration protocol, answered RQ1 on the Week-1 models, and
implemented the proposed method and its ablations. **The Week-2 training runs (tuning, primal-dual pilots and the
main comparison) have not been run yet, so RQ2 has no results.** Section 4 lists what is pending and how to
produce it.

| Part | Status | Where |
| --- | --- | --- |
| Per-patient NP calibration (protocol change) | Done | [`results/week1_patient/`](../results/week1_patient/README.md) |
| RQ1: guarantee validity, 500 re-splits | Done on the 4 Week-1 models (1 training seed each) | §2 |
| RQ1: cost vs calibration size | Done on the 4 Week-1 models | §3 |
| Proposed method (primal-dual + quantile gap), CVaR and no-regulariser ablations, nominal-level baseline | Implemented and unit-tested; only a short CPU smoke run | §4 |
| Overfitting fix (validation-only schedule sweep) | Implemented; not run | §4 |
| RQ2: specificity at the guaranteed threshold, proposed vs baselines | **Pending** | §5 |

All numbers below use α = δ = 0.05, split v1 (seed 0) and 500 patient-level calibration/test re-splits (seed 0).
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

## 4. Implemented in Week 2, not yet run at scale

**Overfitting fix.** Week-1 models peaked on validation at epoch 0–3. `src/training/experiments.py --stage tune`
sweeps learning rate {1e-4, 3e-5, 1e-5} × epochs {3, 8} per backbone with BCE, optionally capping samples per
epoch (`--epoch-size`), selects by validation AUROC, and never scores calibration or test images while tuning.

**Proposed method** (`src/training/primal_dual.py`, `loss: primal_dual`):

```text
L = FPR_τ(θ, t) + λ · (FNR_τ(θ, t) − α_eff + ξ) + β · R(θ)
```

- Smooth rates: sigmoid surrogates with temperature τ (default 0.25).
- Training threshold `t`: the ⌈α_eff · m⌉-th lowest score in a rolling bank of the last m ≤ 512 melanoma logits
  (a batch holds only ~16 melanomas); detached.
- Dual ascent: λ ← max(0, λ + η · (FNR_τ − α_eff + ξ)).
- `α_eff` = 1/85 from the per-patient calibration count, known before training.
- R: quantile gap (bank median minus training cutoff; default), CVaR of the lower tail, or none.
- Logs λ, FNR_τ, FPR_τ and `t` per step to `primal_dual.csv` (for the Lagrange-multiplier figure).
- The deployment threshold is fitted afterwards with the same per-patient NP rule as every baseline.

**Planned comparison** (`--stage final`, seeds 0 and 1, ResNet-50 and ViT-S/16):

| Group | Runs |
| --- | --- |
| Baselines | BCE, weighted BCE, focal |
| Proposed | primal-dual at `α_eff` + quantile gap |
| Ablations | `α_eff` + CVaR; `α_eff` without regulariser; nominal-level Lagrangian (target α, no regulariser) |

Pilots (`--stage pilot`) try five primal-dual settings (default, τ = 0.15, η = 0.4, ξ = 0.002, β = 0.05) and
select on validation AUROC. A toy unit test confirms the FNR surrogate reaches its budget and λ settles.
The only real-data run so far is a 12-step CPU smoke test on a small validation subsample; it shows the code runs
end to end but supports no conclusion (λ was still rising, both models peaked at epoch 0).

**Final-evaluation tooling** (`scripts/final_eval.sh`): re-split evaluation, calibration-size sweep, figures,
Grad-CAM on false negatives, and a summary of mean ± sd over seeds with paired per-seed differences against BCE.
Already checked on the Week-1 runs ([`summary.md`](../results/week1_patient/summary/summary.md)).

## 5. Pending: RQ2

Will the primal-dual model trained at `α_eff` have higher specificity at the guaranteed threshold than the
baselines, with violations still ≤ 5%? No result yet. To produce it:

```bash
python -m src.training.experiments --stage all          # tune -> pilot -> final; ResNet-50 first, then ViT
scripts/final_eval.sh                                   # -> results/week2/summary/summary.md
```

Compute estimate on the M4 Pro (MPS), from Week-1 epoch times (~2.7 min ResNet-50, ~2.3 min ViT):
about **7.5 h** for both backbones if tuning selects 3-epoch schedules, **15–16 h** if it selects 8 epochs.
`--backbones resnet50` alone gives a complete RQ2 comparison in about half that time.

When the runs finish, fill this section from `results/week2/summary/summary.md`:

| Backbone | Method | Seeds | NP specificity (mean ± sd over seeds) | Δ vs BCE (paired) | NP violation | Naive-rank violation |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-50 | BCE | | | — | | |
| ResNet-50 | weighted BCE | | | | | |
| ResNet-50 | focal | | | | | |
| ResNet-50 | **primal-dual + quantile gap** | | | | | |
| ResNet-50 | primal-dual + CVaR | | | | | |
| ResNet-50 | `α_eff`, no regulariser | | | | | |
| ResNet-50 | nominal (α) | | | | | |
| ViT-S/16 | (same 7 rows) | | | | | |

If the proposed method does not beat the baselines, report that as the result (plan.md, risks).

## 6. Caveats

- One training seed per Week-1 model; differences between models in §2–3 are not statistically established.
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
