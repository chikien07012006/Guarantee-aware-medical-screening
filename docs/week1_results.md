# Week-1 baseline results (exploratory)

> **Protocol update (5 Dec 2026).** The tables below calibrate on **all calibration melanoma images** (n ≈ 114, k = 2).
> The project now calibrates on **one randomly chosen melanoma image per calibration patient** (n ≈ 85, k = 1),
> because images from one patient are correlated. On these same scores (200 re-splits) that changes the NP results to:
>
> | Run | Violation (image-level calibration) | Violation (per-patient calibration) | NP specificity: image-level → per-patient |
> | --- | --- | --- | --- |
> | ResNet-50 BCE | 4.5% | 0.5% | 0.365 → 0.192 |
> | ResNet-50 wBCE | 5.5% | 2.0% | 0.441 → 0.405 |
> | ResNet-50 focal | 6.5% | 2.5% | 0.434 → 0.349 |
> | ViT-S/16 BCE | 7.5% | 2.0% | 0.415 → 0.275 |
>
> Violations here are judged by image-level test FNR. Treat the image-level numbers below as a secondary analysis.
> The re-evaluation with the new protocol (500 re-splits, patient-weighted FNR as primary criterion) is in
> [`results/week1_patient/`](../results/week1_patient/README.md): per-patient violation 1.6–2.6%, image-level 4.6–7.4%.
> Week-2 write-up: [week2_results.md](week2_results.md).

Seed 0, split v1, **100 re-splits** (debug scale; the final estimate needs 500). One training seed per configuration.
alpha = delta = 0.05. Calibration positives per re-split: 102–124 (NP rank k = 2, alpha_eff ≈ 1.7%). Committed copy: [`results/week1/`](../results/week1/) (raw outputs in gitignored `outputs/results/`); regenerate with
`python -m src.evaluation.evaluate results/week1/run_artifacts/* --splits 100`.

| run | val AUROC | test AUROC | NP spec. (mean ± sd over re-splits) | naive-rank spec. | NP violation (test FNR / pool FNR) | naive-rank violation (test FNR / pool FNR) |
|---|---|---|---|---|---|---|
| resnet50_bce | 0.875 | 0.874 | 0.356 ± 0.102 | 0.584 | 0.04 / 0.02 | 0.41 / 0.40 |
| resnet50_wbce | 0.859 | 0.861 | 0.433 ± 0.047 | 0.530 | 0.04 / 0.00 | 0.40 / 0.38 |
| resnet50_focal | 0.885 | 0.874 | 0.440 ± 0.042 | 0.531 | 0.03 / 0.00 | 0.42 / 0.41 |
| vit_s16_bce | 0.914 | 0.899 | 0.413 ± 0.102 | 0.594 | 0.03 / 0.01 | 0.49 / 0.46 |

Violation = fraction of re-splits whose threshold, chosen on the new calibration set, has FNR > 5% (on the new test set, or on the pooled positives treated as the population). See `src/evaluation/evaluate.py` for why the two estimates bracket the truth.

## Findings

1. **The guarantee holds; the usual practice does not.** NP-umbrella violation rates are 0–4% (target ≤ 5%; Wilson 95% upper bounds ≤ 10% on the noisier test-FNR estimate). The naive "5% of n" rank violates in 38–49% of re-splits — the proposal's 47% figure reproduced on real images. Youden's J and probability 0.5 violate in 100% of re-splits (they never reach 95% sensitivity).
2. **The guarantee is expensive.** Mean specificity at the NP threshold is 0.36–0.44, against 0.53–0.59 for the naive rank: roughly 15–23 points of specificity, about 500–700 unnecessary biopsies per 1,000 screened at 1.8% prevalence.
3. **AUROC does not rank the guaranteed specificity.** ViT-S/16 has the best AUROC (0.899 test) but not the best specificity at the guaranteed threshold. This fits the proposal's argument that the lower tail of the melanoma scores, not average ranking quality, sets the cost. Differences between the four models' NP specificity (sd 0.04–0.10 over re-splits, one training seed, re-splits share one pool) are **not** statistically established; do not rank them.
4. **Fast overfitting.** The best validation epoch is 0 (focal, ViT), 3 (BCE) or 6 (wBCE); training loss keeps falling (ViT 0.38 → 0.02) while validation AUROC drops (ViT 0.914 → 0.894). Hypothesis: with ~300 training melanomas, the class-balanced sampler shows each one ~25 times per epoch. Before the proposed-method runs, try a lower learning rate, fewer epochs, or stronger regularisation, tuned on validation only.
5. Single-split sanity check (cal 117 / test 108 positives): NP-calibrated test sensitivity is 0.96–1.00 for all four models.

## Caveats

- 224 px images, no age/sex/site metadata, so AUROCs (0.86–0.90) are below top published ISIC 2020 results.
- Re-splits reuse one pool of {cal ∪ test} patients, so they are not independent datasets; Wilson intervals only reflect resampling noise.
- All manifests carry `git.dirty: true` (nothing committed yet).
