<!-- 4 runs; re-splits [500] (FINAL-SCALE); alpha = 0.05, delta = 0.05 -->

## RQ2: specificity at the guaranteed threshold (NP, one melanoma per calibration patient)

Mean ± sd over training seeds. Re-split columns: mean over the re-splits of each run; violation = share of re-splits with test patient FNR > α (target ≤ δ).

| backbone | method | seeds | val AUROC | test AUROC | NP spec. (re-splits) | NP violation (test patient FNR) | worst seed | NP violation (pool) | NP spec. (split v1) | biopsies/1k (split v1) | naive-rank violation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50 | BCE | 1 | 0.875 | 0.874 | 0.207 | 2.6% | 2.6% | 0.4% | 0.291 | 697 | 34.8% |
| resnet50 | weighted BCE | 1 | 0.859 | 0.861 | 0.405 | 2.6% | 2.6% | 0.2% | 0.501 | 490 | 40.8% |
| resnet50 | focal | 1 | 0.885 | 0.874 | 0.361 | 1.6% | 1.6% | 0.4% | 0.474 | 516 | 36.8% |
| vit_s16 | BCE | 1 | 0.914 | 0.899 | 0.274 | 2.2% | 2.2% | 0.2% | 0.133 | 851 | 38.6% |

## Paired difference in NP specificity vs BCE (same training seed, same re-splits)

| backbone | method | mean Δ spec. | per seed | seeds with Δ > 0 |
|---|---|---|---|---|
| resnet50 | weighted BCE | +0.198 | s0: +0.198 | 1/1 |
| resnet50 | focal | +0.154 | s0: +0.154 | 1/1 |

## RQ1: NP specificity vs number of calibration melanoma patients n (mean over seeds)

| backbone | method | n = 59 | n = 65 | n = 70 | n = 75 | n = 80 | n = 85 |
|---|---|---|---|---|---|---|---|
| resnet50 | BCE | 0.284 | 0.267 | 0.253 | 0.240 | 0.223 | 0.211 |
| resnet50 | weighted BCE | 0.424 | 0.419 | 0.416 | 0.412 | 0.409 | 0.405 |
| resnet50 | focal | 0.392 | 0.385 | 0.376 | 0.371 | 0.365 | 0.361 |
| vit_s16 | BCE | 0.340 | 0.320 | 0.309 | 0.298 | 0.288 | 0.275 |
