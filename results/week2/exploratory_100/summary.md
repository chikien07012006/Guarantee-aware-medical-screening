<!-- 28 runs; re-splits [100] (EXPLORATORY / debug-scale); alpha = 0.05, delta = 0.05 -->

## RQ2: specificity at the guaranteed threshold (NP, one melanoma per calibration patient)

Mean ± sd over training seeds. Re-split columns: mean over the re-splits of each run; violation = share of re-splits with test patient FNR > α (target ≤ δ).

| backbone | method | seeds | val AUROC | test AUROC | NP spec. (re-splits) | NP violation (test patient FNR) | worst seed | NP violation (pool) | NP spec. (split v1) | biopsies/1k (split v1) | naive-rank violation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50 | BCE | 2 | 0.869 ± 0.016 | 0.870 ± 0.005 | 0.386 ± 0.093 | 4.0% ± 4.2% | 7.0% | 0.0% ± 0.0% | 0.430 ± 0.170 | 560 | 35.0% ± 8.5% |
| resnet50 | weighted BCE | 2 | 0.827 ± 0.008 | 0.835 ± 0.002 | 0.266 ± 0.032 | 2.0% ± 1.4% | 3.0% | 0.0% ± 0.0% | 0.432 ± 0.009 | 558 | 40.0% ± 5.7% |
| resnet50 | focal | 2 | 0.864 ± 0.017 | 0.865 ± 0.004 | 0.371 ± 0.006 | 1.5% ± 2.1% | 3.0% | 0.5% ± 0.7% | 0.411 ± 0.039 | 578 | 31.5% ± 13.4% |
| resnet50 | Lagrangian @ α (nominal) | 2 | 0.843 ± 0.005 | 0.843 ± 0.006 | 0.265 ± 0.009 | 1.5% ± 0.7% | 2.0% | 0.0% ± 0.0% | 0.474 ± 0.015 | 517 | 36.5% ± 3.5% |
| resnet50 | Lagrangian @ α_eff, no reg. | 2 | 0.851 ± 0.019 | 0.853 ± 0.005 | 0.289 ± 0.001 | 2.0% ± 0.0% | 2.0% | 0.0% ± 0.0% | 0.358 ± 0.148 | 630 | 31.5% ± 2.1% |
| resnet50 | Lagrangian @ α_eff + CVaR | 2 | 0.853 ± 0.008 | 0.858 ± 0.004 | 0.305 ± 0.097 | 2.5% ± 0.7% | 3.0% | 0.5% ± 0.7% | 0.384 ± 0.095 | 605 | 35.0% ± 11.3% |
| resnet50 | proposed: α_eff + quantile gap | 2 | 0.855 ± 0.012 | 0.848 ± 0.007 | 0.339 ± 0.042 | 4.0% ± 2.8% | 6.0% | 1.0% ± 1.4% | 0.504 ± 0.022 | 487 | 31.0% ± 0.0% |
| vit_s16 | BCE | 2 | 0.921 ± 0.001 | 0.914 ± 0.003 | 0.229 ± 0.093 | 2.5% ± 0.7% | 3.0% | 0.5% ± 0.7% | 0.134 ± 0.073 | 851 | 36.0% ± 2.8% |
| vit_s16 | weighted BCE | 2 | 0.901 ± 0.000 | 0.910 ± 0.004 | 0.381 ± 0.007 | 4.0% ± 1.4% | 5.0% | 0.5% ± 0.7% | 0.328 ± 0.046 | 660 | 33.5% ± 0.7% |
| vit_s16 | focal | 2 | 0.922 ± 0.007 | 0.915 ± 0.007 | 0.337 ± 0.020 | 3.0% ± 0.0% | 3.0% | 0.0% ± 0.0% | 0.287 ± 0.028 | 700 | 38.5% ± 2.1% |
| vit_s16 | Lagrangian @ α (nominal) | 2 | 0.904 ± 0.008 | 0.905 ± 0.024 | 0.337 ± 0.014 | 2.5% ± 3.5% | 5.0% | 0.0% ± 0.0% | 0.306 ± 0.050 | 682 | 36.5% ± 3.5% |
| vit_s16 | Lagrangian @ α_eff, no reg. | 2 | 0.873 ± 0.012 | 0.888 ± 0.004 | 0.379 ± 0.154 | 4.5% ± 0.7% | 5.0% | 1.0% ± 0.0% | 0.354 ± 0.173 | 634 | 33.0% ± 4.2% |
| vit_s16 | Lagrangian @ α_eff + CVaR | 2 | 0.893 ± 0.002 | 0.894 ± 0.002 | 0.181 ± 0.062 | 3.0% ± 0.0% | 3.0% | 0.0% ± 0.0% | 0.227 ± 0.060 | 760 | 38.5% ± 0.7% |
| vit_s16 | proposed: α_eff + quantile gap | 2 | 0.888 ± 0.001 | 0.888 ± 0.007 | 0.269 ± 0.092 | 3.5% ± 0.7% | 4.0% | 0.5% ± 0.7% | 0.304 ± 0.108 | 683 | 35.0% ± 1.4% |

## Paired difference in NP specificity vs BCE (same training seed, same re-splits)

| backbone | method | mean Δ spec. | per seed | seeds with Δ > 0 |
|---|---|---|---|---|
| resnet50 | weighted BCE | -0.121 | s0: -0.209, s1: -0.033 | 0/2 |
| resnet50 | focal | -0.015 | s0: -0.086, s1: +0.055 | 1/2 |
| resnet50 | Lagrangian @ α (nominal) | -0.121 | s0: -0.193, s1: -0.049 | 0/2 |
| resnet50 | Lagrangian @ α_eff, no reg. | -0.097 | s0: -0.162, s1: -0.032 | 0/2 |
| resnet50 | Lagrangian @ α_eff + CVaR | -0.081 | s0: -0.078, s1: -0.084 | 0/2 |
| resnet50 | proposed: α_eff + quantile gap | -0.048 | s0: -0.143, s1: +0.048 | 1/2 |
| vit_s16 | weighted BCE | +0.152 | s0: +0.222, s1: +0.081 | 2/2 |
| vit_s16 | focal | +0.108 | s0: +0.187, s1: +0.028 | 2/2 |
| vit_s16 | Lagrangian @ α (nominal) | +0.108 | s0: +0.164, s1: +0.052 | 2/2 |
| vit_s16 | Lagrangian @ α_eff, no reg. | +0.150 | s0: +0.107, s1: +0.193 | 2/2 |
| vit_s16 | Lagrangian @ α_eff + CVaR | -0.048 | s0: -0.027, s1: -0.069 | 0/2 |
| vit_s16 | proposed: α_eff + quantile gap | +0.040 | s0: +0.041, s1: +0.039 | 2/2 |

## RQ1: NP specificity vs number of calibration melanoma patients n (mean over seeds)

| backbone | method | n = 59 | n = 65 | n = 70 | n = 75 | n = 80 | n = 85 |
|---|---|---|---|---|---|---|---|
| resnet50 | BCE | 0.411 | 0.403 | 0.398 | 0.395 | 0.391 | 0.387 |
| resnet50 | weighted BCE | 0.312 | 0.304 | 0.295 | 0.288 | 0.276 | 0.266 |
| resnet50 | focal | 0.396 | 0.390 | 0.384 | 0.380 | 0.376 | 0.371 |
| resnet50 | Lagrangian @ α (nominal) | 0.308 | 0.299 | 0.291 | 0.279 | 0.274 | 0.265 |
| resnet50 | Lagrangian @ α_eff, no reg. | 0.340 | 0.329 | 0.318 | 0.308 | 0.301 | 0.292 |
| resnet50 | Lagrangian @ α_eff + CVaR | 0.341 | 0.335 | 0.324 | 0.319 | 0.313 | 0.305 |
| resnet50 | proposed: α_eff + quantile gap | 0.371 | 0.365 | 0.361 | 0.353 | 0.347 | 0.339 |
| vit_s16 | BCE | 0.287 | 0.263 | 0.255 | 0.248 | 0.241 | 0.234 |
| vit_s16 | weighted BCE | 0.420 | 0.404 | 0.397 | 0.391 | 0.387 | 0.381 |
| vit_s16 | focal | 0.377 | 0.360 | 0.353 | 0.352 | 0.345 | 0.337 |
| vit_s16 | Lagrangian @ α (nominal) | 0.384 | 0.367 | 0.358 | 0.349 | 0.343 | 0.337 |
| vit_s16 | Lagrangian @ α_eff, no reg. | 0.412 | 0.401 | 0.396 | 0.389 | 0.384 | 0.382 |
| vit_s16 | Lagrangian @ α_eff + CVaR | 0.255 | 0.229 | 0.219 | 0.204 | 0.193 | 0.183 |
| vit_s16 | proposed: α_eff + quantile gap | 0.332 | 0.310 | 0.302 | 0.289 | 0.281 | 0.271 |
