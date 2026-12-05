<!-- 100 re-splits; EXPLORATORY / debug-scale -->
| run | val AUROC | test AUROC | method | k | cal FNR | test sens. | test spec. | biopsies/1k | viol. (test FNR) | viol. (pool FNR) |
|---|---|---|---|---|---|---|---|---|---|---|
| resnet50_bce-seed0 | 0.875 | 0.874 | np_umbrella | 2 | 0.017 | 0.991 | 0.291 | 697 | 0.04 | 0.02 |
| resnet50_bce-seed0 | 0.875 | 0.874 | naive_rank | 6 | 0.051 | 0.944 | 0.613 | 381 | 0.41 | 0.40 |
| resnet50_bce-seed0 | 0.875 | 0.874 | youden | - | 0.137 | 0.806 | 0.760 | 236 | 1.00 | 1.00 |
| resnet50_bce-seed0 | 0.875 | 0.874 | logit0 | - | 0.419 | 0.556 | 0.922 | 76 | 1.00 | 1.00 |
| resnet50_wbce-seed0 | 0.859 | 0.861 | np_umbrella | 2 | 0.017 | 0.972 | 0.501 | 490 | 0.04 | 0.00 |
| resnet50_wbce-seed0 | 0.859 | 0.861 | naive_rank | 6 | 0.051 | 0.935 | 0.567 | 426 | 0.40 | 0.38 |
| resnet50_wbce-seed0 | 0.859 | 0.861 | youden | - | 0.179 | 0.787 | 0.756 | 240 | 1.00 | 1.00 |
| resnet50_wbce-seed0 | 0.859 | 0.861 | logit0 | - | 0.325 | 0.685 | 0.818 | 179 | 1.00 | 1.00 |
| resnet50_focal-seed0 | 0.885 | 0.874 | np_umbrella | 2 | 0.017 | 0.963 | 0.496 | 495 | 0.03 | 0.00 |
| resnet50_focal-seed0 | 0.885 | 0.874 | naive_rank | 6 | 0.051 | 0.926 | 0.574 | 418 | 0.42 | 0.41 |
| resnet50_focal-seed0 | 0.885 | 0.874 | youden | - | 0.145 | 0.824 | 0.750 | 245 | 1.00 | 1.00 |
| resnet50_focal-seed0 | 0.885 | 0.874 | logit0 | - | 0.231 | 0.787 | 0.800 | 197 | 1.00 | 1.00 |
| vit_s16_bce-seed0 | 0.914 | 0.899 | np_umbrella | 2 | 0.017 | 1.000 | 0.265 | 722 | 0.03 | 0.01 |
| vit_s16_bce-seed0 | 0.914 | 0.899 | naive_rank | 6 | 0.051 | 0.963 | 0.601 | 392 | 0.49 | 0.46 |
| vit_s16_bce-seed0 | 0.914 | 0.899 | youden | - | 0.231 | 0.722 | 0.865 | 133 | 1.00 | 1.00 |
| vit_s16_bce-seed0 | 0.914 | 0.899 | logit0 | - | 0.359 | 0.620 | 0.911 | 87 | 1.00 | 1.00 |