# Data

## Source

ISIC 2020 training set (SIIM-ISIC Melanoma Classification), obtained as the Kaggle dataset
[`nischaydnk/isic-2020-jpg-224x224-resized`](https://www.kaggle.com/datasets/nischaydnk/isic-2020-jpg-224x224-resized):
a third-party 224×224 RGB resize. The original data is CC BY-NC 4.0 (Rotemberg et al., Sci. Data 2021) —
cite ISIC 2020 / SIIM-ISIC, not the Kaggle upload. Only `isic_id`, `patient_id`, `target` are provided
(no age/sex/site). Resize method (crop vs squash) is not documented by the uploader.

```bash
# token in ~/.kaggle/access_token
kaggle datasets download -d nischaydnk/isic-2020-jpg-224x224-resized -p data/isic2020 --unzip
```

## Audit (5 Dec 2026)

| Check | Result |
| --- | --- |
| Rows / JPEG files | 33,126 / 33,126; every CSV id has a file and vice versa |
| Image format | all 224×224 RGB, 0 corrupt (all fully decoded) |
| Labels | 584 melanomas (1.76%), 32,542 benign; no nulls |
| Patients | 2,056 (min 2, median 12, max 115 images); 428 have ≥1 melanoma |
| Duplicates | 433 groups of byte-identical images, all within a single patient |
| Extra CSV column | `Unnamed: 0` (index) — ignored |

## Derived artifacts (all under gitignored `data/`)

| Path | Created by | Content |
| --- | --- | --- |
| `data/isic2020/` | download | raw JPEGs + `train-metadata.csv` |
| `data/cache/isic224_u8.npy` | `src.data.dataset.build_cache` | uint8 memmap (33126, 224, 224, 3), rows in CSV order (5.0 GB) |
| `data/splits/v1/` | `python -m src.data.split --csv data/isic2020/train-metadata.csv --seed 0 --out data/splits/v1` | patient ids per split + `split.json` (seed, counts) |

## Split v1 (seed 0)

Patient-level, stratified by "patient has ≥1 melanoma". Fractions by patients: train 50 / val 10 / cal 20 / test 20.

| Split | Patients | Images | Melanoma images | Patients with melanoma |
| --- | --- | --- | --- | --- |
| train | 1,028 | 16,470 | 299 | 214 |
| val | 206 | 3,075 | 60 | 43 |
| cal | 410 | 7,097 | 117 | 85 |
| test | 412 | 6,484 | 108 | 86 |

This is the project's data pipeline (team decision, 5 Dec 2026). The 117 calibration melanoma images are all distinct
(no byte-identical copies); duplicate copies in the calibration split (96) are all benign.
Calibration positives are counted **per patient** (one randomly chosen melanoma image per calibration patient), so the
NP rule uses n = 85 in split v1 (k = 1). Every split seed gives exactly 85 melanoma patients in calibration.

Across 200 seeds the calibration set has 103–133 melanomas (never close to the 59 required for α = δ = 0.05).
`make_split` raises if a seed would give fewer than the minimum.

## Rules

- Train and model selection use train and val only. Calibration data is used once, to set the threshold.
- Patient IDs never overlap across splits (`check_no_leakage`, tested on the real split).
- Duplicates are not removed; they cannot cross splits because they share a patient.
- The statistical guarantee is conditional on a fixed model and i.i.d. calibration/deployment positives.
