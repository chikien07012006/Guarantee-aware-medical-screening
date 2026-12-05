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
