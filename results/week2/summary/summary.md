<!-- 28 runs; re-splits [500] (FINAL-SCALE); alpha = 0.05, delta = 0.05 -->

## RQ2: specificity at the guaranteed threshold (NP, one melanoma per calibration patient)

Mean ± sd over training seeds. Re-split columns: mean over the re-splits of each run; violation = share of re-splits with test patient FNR > α (target ≤ δ).

| backbone | method | seeds | val AUROC | test AUROC | NP spec. (re-splits) | NP violation (test patient FNR) | worst seed | NP violation (pool) | NP spec. (split v1) | biopsies/1k (split v1) | naive-rank violation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50 | BCE | 2 | 0.869 ± 0.016 | 0.870 ± 0.005 | 0.390 ± 0.086 | 2.8% ± 0.3% | 3.0% | 0.1% ± 0.1% | 0.430 ± 0.170 | 560 | 36.7% ± 0.4% |
| resnet50 | weighted BCE | 2 | 0.827 ± 0.008 | 0.835 ± 0.002 | 0.257 ± 0.037 | 2.3% ± 0.4% | 2.6% | 0.2% ± 0.3% | 0.432 ± 0.009 | 558 | 39.0% ± 0.3% |
| resnet50 | focal | 2 | 0.864 ± 0.017 | 0.865 ± 0.004 | 0.372 ± 0.014 | 2.9% ± 1.0% | 3.6% | 0.5% ± 0.1% | 0.411 ± 0.039 | 578 | 35.0% ± 2.8% |
| resnet50 | Lagrangian @ α (nominal) | 2 | 0.843 ± 0.005 | 0.843 ± 0.006 | 0.267 ± 0.015 | 2.4% ± 0.3% | 2.6% | 0.1% ± 0.1% | 0.474 ± 0.015 | 517 | 38.8% ± 1.4% |
| resnet50 | Lagrangian @ α_eff, no reg. | 2 | 0.851 ± 0.019 | 0.853 ± 0.005 | 0.293 ± 0.003 | 1.9% ± 0.1% | 2.0% | 0.0% ± 0.0% | 0.358 ± 0.148 | 630 | 36.7% ± 1.8% |
| resnet50 | Lagrangian @ α_eff + CVaR | 2 | 0.853 ± 0.008 | 0.858 ± 0.004 | 0.309 ± 0.094 | 2.7% ± 0.7% | 3.2% | 0.3% ± 0.1% | 0.384 ± 0.095 | 605 | 37.8% ± 4.2% |
| resnet50 | proposed: α_eff + quantile gap | 2 | 0.855 ± 0.012 | 0.848 ± 0.007 | 0.332 ± 0.046 | 3.2% ± 1.4% | 4.2% | 0.4% ± 0.3% | 0.504 ± 0.022 | 487 | 37.7% ± 2.4% |
| vit_s16 | BCE | 2 | 0.921 ± 0.001 | 0.914 ± 0.003 | 0.223 ± 0.086 | 2.8% ± 0.6% | 3.2% | 0.4% ± 0.6% | 0.134 ± 0.073 | 851 | 37.2% ± 2.5% |
| vit_s16 | weighted BCE | 2 | 0.901 ± 0.000 | 0.910 ± 0.004 | 0.374 ± 0.001 | 2.7% ± 0.4% | 3.0% | 0.6% ± 0.3% | 0.328 ± 0.046 | 660 | 34.0% ± 1.1% |
| vit_s16 | focal | 2 | 0.922 ± 0.007 | 0.915 ± 0.007 | 0.331 ± 0.019 | 3.2% ± 1.1% | 4.0% | 0.2% ± 0.3% | 0.287 ± 0.028 | 700 | 40.9% ± 0.7% |
| vit_s16 | Lagrangian @ α (nominal) | 2 | 0.904 ± 0.008 | 0.905 ± 0.024 | 0.332 ± 0.014 | 2.4% ± 1.4% | 3.4% | 0.5% ± 0.1% | 0.306 ± 0.050 | 682 | 37.5% ± 1.0% |
| vit_s16 | Lagrangian @ α_eff, no reg. | 2 | 0.873 ± 0.012 | 0.888 ± 0.004 | 0.378 ± 0.154 | 4.0% ± 0.8% | 4.6% | 0.4% ± 0.3% | 0.354 ± 0.173 | 634 | 35.5% ± 3.3% |
| vit_s16 | Lagrangian @ α_eff + CVaR | 2 | 0.893 ± 0.002 | 0.894 ± 0.002 | 0.183 ± 0.057 | 3.2% ± 0.3% | 3.4% | 0.4% ± 0.3% | 0.227 ± 0.060 | 760 | 38.9% ± 1.3% |
| vit_s16 | proposed: α_eff + quantile gap | 2 | 0.888 ± 0.001 | 0.888 ± 0.007 | 0.266 ± 0.082 | 2.8% ± 0.6% | 3.2% | 0.5% ± 0.1% | 0.304 ± 0.108 | 683 | 37.3% ± 2.1% |

## Paired difference in NP specificity vs BCE (same training seed, same re-splits)

| backbone | method | mean Δ spec. | per seed | seeds with Δ > 0 |
|---|---|---|---|---|
| resnet50 | weighted BCE | -0.134 | s0: -0.221, s1: -0.047 | 0/2 |
| resnet50 | focal | -0.018 | s0: -0.089, s1: +0.053 | 1/2 |
| resnet50 | Lagrangian @ α (nominal) | -0.123 | s0: -0.194, s1: -0.051 | 0/2 |
| resnet50 | Lagrangian @ α_eff, no reg. | -0.097 | s0: -0.160, s1: -0.034 | 0/2 |
| resnet50 | Lagrangian @ α_eff + CVaR | -0.081 | s0: -0.076, s1: -0.087 | 0/2 |
| resnet50 | proposed: α_eff + quantile gap | -0.058 | s0: -0.151, s1: +0.036 | 1/2 |
| vit_s16 | weighted BCE | +0.151 | s0: +0.212, s1: +0.089 | 2/2 |
| vit_s16 | focal | +0.107 | s0: +0.182, s1: +0.033 | 2/2 |
| vit_s16 | Lagrangian @ α (nominal) | +0.108 | s0: +0.159, s1: +0.057 | 2/2 |
| vit_s16 | Lagrangian @ α_eff, no reg. | +0.155 | s0: +0.107, s1: +0.203 | 2/2 |
| vit_s16 | Lagrangian @ α_eff + CVaR | -0.041 | s0: -0.020, s1: -0.061 | 0/2 |
| vit_s16 | proposed: α_eff + quantile gap | +0.043 | s0: +0.046, s1: +0.040 | 2/2 |

## RQ1: NP specificity vs number of calibration melanoma patients n (mean over seeds)

| backbone | method | n = 59 | n = 65 | n = 70 | n = 75 | n = 80 | n = 85 |
|---|---|---|---|---|---|---|---|
| resnet50 | BCE | 0.409 | 0.403 | 0.400 | 0.397 | 0.394 | 0.391 |
| resnet50 | weighted BCE | 0.305 | 0.294 | 0.281 | 0.273 | 0.263 | 0.257 |
| resnet50 | focal | 0.400 | 0.392 | 0.385 | 0.382 | 0.377 | 0.373 |
| resnet50 | Lagrangian @ α (nominal) | 0.319 | 0.307 | 0.293 | 0.286 | 0.277 | 0.268 |
| resnet50 | Lagrangian @ α_eff, no reg. | 0.348 | 0.336 | 0.321 | 0.314 | 0.304 | 0.295 |
| resnet50 | Lagrangian @ α_eff + CVaR | 0.351 | 0.342 | 0.330 | 0.325 | 0.316 | 0.310 |
| resnet50 | proposed: α_eff + quantile gap | 0.370 | 0.361 | 0.353 | 0.347 | 0.339 | 0.333 |
| vit_s16 | BCE | 0.280 | 0.264 | 0.254 | 0.246 | 0.236 | 0.225 |
| vit_s16 | weighted BCE | 0.412 | 0.398 | 0.391 | 0.386 | 0.381 | 0.375 |
| vit_s16 | focal | 0.368 | 0.354 | 0.348 | 0.344 | 0.338 | 0.331 |
| vit_s16 | Lagrangian @ α (nominal) | 0.376 | 0.360 | 0.351 | 0.344 | 0.339 | 0.332 |
| vit_s16 | Lagrangian @ α_eff, no reg. | 0.408 | 0.400 | 0.394 | 0.389 | 0.383 | 0.379 |
| vit_s16 | Lagrangian @ α_eff + CVaR | 0.261 | 0.235 | 0.218 | 0.210 | 0.199 | 0.184 |
| vit_s16 | proposed: α_eff + quantile gap | 0.335 | 0.316 | 0.300 | 0.293 | 0.282 | 0.268 |
