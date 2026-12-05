# Week-1 scores re-evaluated with per-patient calibration

Same four Week-1 models and scores as [`results/week1/`](../week1/) (no re-training), evaluated with the
protocol adopted on 5 Dec 2026: the NP threshold uses **one randomly chosen melanoma image per calibration
patient** (split v1: n = 85 patients, k = 1, `alpha_eff` = 1/85 ≈ 1.2%). Image-level calibration
(n = 117 images, k = 2) is kept as the secondary method `np_umbrella_image`. 500 patient-level cal/test
re-splits, seed 0; one training seed per model.

Regenerate (CPU, ~15 s):

```bash
python -m src.evaluation.evaluate results/week1/run_artifacts/* --splits 500 --out results/week1_patient
```

## NP threshold: per patient vs all images

Violation = fraction of re-splits whose threshold has FNR > 5%. Target: ≤ δ = 5%.
"Patient FNR" weighs each melanoma patient equally (the estimand of the per-patient guarantee, primary);
"image FNR" is the Week-1 criterion; "pool" treats all pooled positives as the population (optimistic).

| run | method | n | k | viol. test patient FNR | viol. test image FNR | viol. pool patient FNR | mean spec. ± sd |
|---|---|---|---|---|---|---|---|
| resnet50_bce | per patient | 85 | 1 | 2.6% | 1.6% | 0.4% | 0.207 ± 0.158 |
| resnet50_bce | all images | 117 | 2 | **7.4%** | **6.0%** | 1.6% | 0.368 ± 0.109 |
| resnet50_wbce | per patient | 85 | 1 | 2.6% | 1.8% | 0.2% | 0.405 ± 0.047 |
| resnet50_wbce | all images | 117 | 2 | **6.4%** | **5.4%** | 1.8% | 0.439 ± 0.047 |
| resnet50_focal | per patient | 85 | 1 | 1.6% | 1.6% | 0.4% | 0.361 ± 0.065 |
| resnet50_focal | all images | 117 | 2 | 4.6% | 4.6% | 0.6% | 0.439 ± 0.045 |
| vit_s16_bce | per patient | 85 | 1 | 2.2% | 1.6% | 0.2% | 0.274 ± 0.149 |
| vit_s16_bce | all images | 117 | 2 | **6.2%** | **5.2%** | 1.2% | 0.411 ± 0.105 |

Full table (all threshold methods, Wilson CIs): [`results.md`](results.md), [`results.json`](results.json).

## Reading it

- Image-level calibration exceeds δ = 5% for 3 of 4 models on the primary criterion; per-patient
  calibration stays at 1.6–2.6%. This confirms the 5 Dec decision.
- The price is specificity: 0.03–0.16 lower on average, and much less stable for ResNet-50 BCE and
  ViT (sd ≈ 0.15), because with k = 1 the threshold is the single lowest calibration melanoma score.
  Making that lower tail less extreme is what the proposed training method targets.
- `naive_rank` (k = round(0.05·85) = 4 on the same per-patient subset) violates in 35–41% of re-splits (test patient FNR).
- Re-split noise is large at this scale: at 200 re-splits the image-level ViT rate was 3.5% with seed 0
  and 7.2% at 1,000 re-splits with seed 1. Compare methods on the same re-splits (as here), not across runs.
- The re-split masks are identical to the image-level protocol's for the same seed (the per-patient pick
  uses its own random stream), so the `np_umbrella_image` rows are the Week-1 protocol at 500 re-splits.
- Caveat as in Week 1: re-splits reuse one pool of cal ∪ test patients; Wilson intervals reflect
  resampling noise only.

## Calibration-size sweep (RQ1)

`sweep/`: [`sweep.md`](sweep/sweep.md), [`sweep.json`](sweep/sweep.json), [`calibration_size_sweep.png`](sweep/calibration_size_sweep.png).
Same 500 re-splits; calibration positives subsampled (nested) to n, NP rank recomputed for each n.

```bash
python -m src.evaluation.sweep results/week1/run_artifacts/* --splits 500 --out results/week1_patient/sweep
```

- **Sawtooth cost.** With k fixed at 1 (n = 59–92), more calibration positives lower the threshold
  (the minimum of more scores) and cut specificity: 59 → 85 patients costs 0.02–0.07. At n = 93, k
  steps to 2 and specificity jumps by 0.07–0.18 (image-level curve). Split v1's 85 melanoma patients
  sit near the expensive end of the k = 1 segment.
- **Safety follows theory.** Per-patient violation rates fall with n like P(Bin(n, α) ≤ k−1)
  (4.8% at 59 → 1.3% at 85); the test-FNR estimate sits 0–3 points above it (it is noisy and overstates),
  the pooled estimate below it.
- **Image-level fails at k = 2.** At n = 93–98 images, test patient-FNR violation is 6.4–12%
  (bound 4–5%): correlated images make k = 2 too aggressive. Per-patient calibration never reaches k = 2
  on this dataset.
- Open question for the team (not decided): n = 85 is more conservative than δ requires (bound 1.3%).
  Fixing a smaller n before seeing scores would raise specificity at a bound still ≤ δ, at the cost of
  discarding calibration patients. Do not pick n by looking at test results.
