# Two-week project plan

**Period:** 19 November 2026–2 December 2026 (Asia/Seoul)  
**Goal:** Produce a reproducible baseline-to-guarantee-aware pipeline and initial experimental results for the project proposal.

## Ownership

Adapt the labels to the actual team members. The split is designed for a three-person team; for a smaller team, keep the ownership areas but combine roles.

| Role | Primary responsibility | Review responsibility |
| --- | --- | --- |
| A — Data & reproducibility | ISIC ingestion, patient-level splits, augmentation, experiment configs | Validate no patient leakage and data documentation |
| B — Models & training | ResNet/ViT baselines, imbalance handling, primal-dual loss | Reproduce a baseline from saved config |
| C — Calibration & evaluation | NP umbrella calibration, metrics, repeated splits, plots | Validate calibration/test separation and reported intervals |

## Week 1 — Working baselines and correct calibration

| Date | A — Data & reproducibility | B — Models & training | C — Calibration & evaluation | Shared deliverable |
| --- | --- | --- | --- | --- |
| Thu 19 Nov | Create data contract and directory structure; document ISIC download/source | Create package skeleton and CPU smoke-test model | Implement FNR, FPR, sensitivity, specificity, AUROC unit tests | Repository conventions, seed policy, and task board agreed |
| Fri 20 Nov | Implement patient-level 60/20/20 split; save patient IDs and class counts | Implement ResNet-50 BCE training loop with weighted sampler | Implement NP rank calculation and threshold API | Leakage test and calibration-unit tests pass |
| Sat 21 Nov | Add image transforms and data-loader tests | Train/debug MedMNIST smoke test; log metrics | Verify minimum-positive rule and edge cases for NP calibration | End-to-end toy-data run |
| Sun 22 Nov | Prepare ISIC manifest and metadata audit | Run ResNet-50 BCE and weighted-BCE pilot | Add conventional versus NP-calibrated threshold comparison | First pilot metrics table |
| Mon 23 Nov | Freeze split v1 and write data README | Add focal-loss baseline and checkpointing | Add specificity-at-guaranteed-threshold and biopsy/1k metrics | Reproducible baseline command/config |
| Tue 24 Nov | Audit duplicates, corrupt files, and patient overlap | Start ViT-S/16 fine-tuning pilot | Implement repeated calibration/test evaluation driver | Baseline results review |
| Wed 25 Nov | Support data fixes; tag dataset manifest v1 | Finish baseline runs or document compute limitations | Produce score-distribution and ROC plots | **Week-1 checkpoint:** baseline comparison and calibration validation |

## Week 2 — Guarantee-aware training and analysis

| Date | A — Data & reproducibility | B — Models & training | C — Calibration & evaluation | Shared deliverable |
| --- | --- | --- | --- | --- |
| Thu 26 Nov | Add configuration for calibration-size sweep | Implement differentiable FNR/FPR surrogates and dual update | Compute `alpha_eff` from calibration-positive count | Primal-dual toy test passes |
| Fri 27 Nov | Check class balance per split and sampler behavior | Implement nominal-level and `alpha_eff` constrained models | Validate threshold is selected only after training | First constrained-training pilot |
| Sat 28 Nov | Add deterministic-run and artifact manifests | Implement positive-score memory bank and soft quantile-gap loss | Add guarantee violation-rate aggregation with confidence intervals | Quantile-gap ablation ready |
| Sun 29 Nov | Launch/monitor configured runs; record resource use | Run no-regularizer, quantile-gap, and CVaR alternatives | Run repeated-split evaluation (start with a small debug count) | Preliminary ablation table |
| Mon 30 Nov | Verify all result artifacts map to configs and commits | Complete ResNet experiments; run ViT where compute permits | Scale repeated evaluation toward 500 splits; create plots | Results table and figures v1 |
| Tue 1 Dec | Curate final manifests and reproducibility instructions | Prepare Grad-CAM examples for false negatives | Analyse guarantee cost, failure cases, and limitations | Draft results narrative |
| Wed 2 Dec | Final data/leakage review | Code cleanup and rerun selected best configuration | Final metric verification and figure export | **Two-week milestone:** reproducible code, initial results, and report-ready figures |

## Acceptance criteria

- Patient IDs never overlap among training, calibration, and test sets.
- The trained model is fixed before NP threshold calibration begins.
- Each run logs seed, split IDs, `alpha`, `delta`, number of calibration positives, `alpha_eff`, selected threshold, and package/config versions.
- Baselines and the proposed method use the same evaluation protocol.
- Report both utility (specificity/FPR, AUROC, biopsies per 1,000) and safety (test FNR, sensitivity, guarantee violation rate).
- Clearly label exploratory, debug-scale results separately from the planned 500-split estimate.

## Risks and decisions

- **Too few positive calibration examples:** report the count; do not claim the stated guarantee when the minimum sample requirement is unmet.
- **GPU or time constraints:** prioritize ResNet-50, then run ViT-S/16 as a smaller pilot; do not mix protocols when comparing them.
- **Unstable constrained optimization:** tune temperature, dual learning rate, and slack on training/validation only; retain BCE and nominal-level baselines.
- **No gain from the regularizer:** report the negative result and ablations honestly.

## Status (live tracker)

The schedule above was not followed; this section records what actually exists and is updated as work lands. The proposal ([Proposal.pdf](Proposal.pdf)) puts analysis, slides, video and code at **4–13 Dec 2026**. Next steps for whoever picks this up are in [Handoff: next steps](#handoff-next-steps). **Final handoff (evaluation and everything before the report): [docs/HANDOFF_final.md](docs/HANDOFF_final.md).**

Legend: `[x]` done and tested · `[~]` in progress · `[ ]` not started.

### Week-1 items (original plan, re-mapped)

- [x] Repository skeleton, pinned Python 3.12 environment, `requirements.txt`, `pytest.ini`
- [x] ISIC 2020 (224 px) download + audit: 33,126 images, 584 positives, 2,056 patients, 0 corrupt, 433 duplicate groups (all within one patient)
- [x] Patient-level 50/10/20/20 split, leakage test; split v1 (seed 0): cal 117 positives (103–133 over 200 seeds)
- [x] Metrics: FNR, FPR, sensitivity, specificity, AUROC, biopsies per 1,000 (tests; AUROC checked against sklearn)
- [x] NP umbrella rank/threshold API, `alpha_eff`, minimum-positive rule, tie flag (checked against the proposal's numbers and a Monte Carlo guarantee test)
- [x] Image cache (uint8 memmap, 5 GB, rebuilt in 12 s), class-balanced batching, GPU augmentation, loader tests incl. "train loader never touches other splits"
- [x] ResNet-50 / ViT-S/16 factory (timm, pretrained, 1-logit head); BCE / weighted-BCE / focal losses
- [x] Training script: val-only model selection, fp32 scoring of val/cal/test once after training, per-run manifest (seed, git commit, versions, split meta, `alpha`, `delta`, `n_cal_pos`, `alpha_eff`); smoke run passes on MPS
- [x] Offline evaluation: NP vs naive-rank vs Youden vs logit-0 thresholds, repeated patient-level cal/test re-splits, Wilson CIs, markdown table
- [x] Plot code (test score distributions with thresholds, ROC with operating points, training curves) and `docs/DATA.md`
- [x] ResNet-50 BCE / weighted BCE / focal baselines trained (8 epochs, ~22 min each; best val AUROC 0.875 / 0.859 / 0.885)
- [x] ViT-S/16 BCE trained with the same protocol (19 min; best val AUROC 0.914, test 0.899)
- [x] Evaluation (100 re-splits, exploratory) and plots (`outputs/results/`); write-up in [docs/week1_results.md](docs/week1_results.md)
- [x] **Week-1 checkpoint reached:** baseline comparison + calibration validation. NP violation 0–4% vs naive rank 38–49%; guaranteed specificity 0.36–0.44.
- [x] Fix fast overfitting: schedule sweeps done 10–11 Dec. ResNet-50: `lr` 1e-4, 3 epochs (val AUROC 0.880, best epoch 1). ViT-S/16: `lr` 1e-5, 8 epochs (0.922, best epoch 4). No ResNet trial peaks at epoch 0.
- [x] Second training seed: done (seeds 0 and 1 for all 28 Week-2 runs); 500-split evaluation done 11 Dec (`results/week2/`).
- [x] Data documentation (`docs/DATA.md`); split v1 is frozen (seed 0, `data/splits/v1`) and tagged `data-v1` (12 Dec, on `947afd2`, the commit that added `results/week1/split_v1/`).

### Week-2 items

Tracked step by step in [Handoff: next steps](#handoff-next-steps) (steps 3–6).

- [x] Nominal-level Lagrangian trained on both backbones with 2 seeds (step 4). Partial AUC and conformal risk training were not done (optional).
- [x] Differentiable FNR/FPR surrogates, dual update, `alpha_eff`-constrained model (step 3)
- [x] Positive-score memory bank + soft quantile-gap regulariser (+ CVaR / none ablations) (step 3)
- [x] 500 re-splits for the final estimate; calibration-size sweep (step 5): done 11 Dec, `results/week2/`.
- [x] Grad-CAM (false negatives and true positives) and dual-trajectory plots on the final runs; narrative, slides, video and submission package done (steps 5–6, 13 Dec).

### Decisions adopted (override the original plan)

- **Data pipeline: Week-1 pipeline** (Kaggle 224 px ISIC 2020, split v1 seed 0) for all experiments — team decision, 5 Dec. Part A's official-ISIC pipeline is not used.
- Split is **50/10/20/20** (train/val/cal/test) per the proposal, not 60/20/20.
- **Calibration positives are counted per patient** (decision 5 Dec): the NP threshold uses **one randomly chosen melanoma image per calibration patient** (seeded). Split v1: n = 85 melanoma patients → k = 1, `α_eff` = 1/85 ≈ 1.2% (it was 117 images → k = 2, 1.7%). Image-level calibration is kept only as a labelled secondary analysis. Rationale and evidence: Step 2b.
- Convention: flag a lesion when `score > t`, `t` = k-th lowest calibration-positive score; `alpha_eff = k/n`.
- Scores are fp32 **logits** (sigmoid saturates and creates ties; ties break the NP continuity argument).
- Model selection metric: validation AUROC. Training in fp32.
- MedMNIST smoke test replaced by an ISIC-subset smoke test (`--smoke`).
- Baseline definitions: `bce` = balanced sampler + BCE; `wbce` = natural sampling + `pos_weight = n_neg/n_pos`; `focal` = balanced sampler + focal (γ=2, no α).
- Guarantee violations are reported two ways (test-FNR and pooled-population FNR) because a finite test set makes the first noisy and the pooled population makes the second optimistic; see `src/evaluation/evaluate.py`.
- Runs recorded while the repo has uncommitted changes carry `git.dirty: true` in their manifest; commit before the final runs.

### Progress log

- **13 Dec** — **project submitted.** Final slides (16 pages, Canva → PDF) and the recorded video (13 min 26 s, three presenters: Tam slides 1–4, Chuong 5–8, Kien 9–16) packaged with the source code as `Final_20262949_20262948_20242009.zip` (slides, video, code; no images or weights, which come from Kaggle and the `week2-models` release). README rewritten for a fresh clone (instructors/TAs): three levels — reproduce from committed scores, download release weights, full setup with images. `scripts/setup.sh` now also downloads and verifies the 28 `week2-models` checkpoints (`--skip-week2-weights` to skip). Re-checked: `final_eval.sh --skip-gradcam` reproduces `results/week2/summary/summary.md` and `results.md` exactly.
- **12 Dec** — slide figures redrawn with large text on white (`scripts/slide_figures.py` → `results/week2/slide_figs/`); true-positive Grad-CAM added (`grad_cam --kind tp`, `figs/*_gradcam_tp.png`); 113 tests pass.
- **12 Dec** — validated the 11 Dec final evaluation: `final_eval.sh` (500 re-splits) reproduces the committed `results/week2/` exactly from the committed scores; every number in `docs/week2_results.md` §5 recomputed from raw data and correct. Added the pooled n = 59 / n = 85 violation estimate to §5.3. Tagged split v1 as `data-v1`. Wrote the results narrative and slide plan ([docs/final_report.md](docs/final_report.md)). Code cleanup skipped: optional, and code is frozen after the final results.
- **11 Dec** — final evaluation (role C): 500 re-splits on all 28 Week-2 runs → `results/week2/` (`results.md`, `sweep/`, `figs/`, `summary/`). Checks passed: manifests clean, NP thresholds recomputed by hand for all 28 runs, 500 vs 100 splits within ±0.01, no Δ sign flips, pooled ≤ test violations. RQ1: NP violation 1.4–4.6% per run, naive 33–41%; about 600–800 unnecessary biopsies per 1,000. RQ2: **no consistent gain**: proposed −0.058 vs BCE on ResNet-50 (seeds disagree), +0.043 on ViT-S/16, where weighted BCE (+0.151) and α_eff without regulariser (+0.155) gain more. Write-up: `docs/week2_results.md` §5. Grad-CAM done on the final runs (§5.5).

- **11 Dec** — final handoff prepared: Week-2 bundle committed in [`results/week2/`](results/week2/README.md) (28 runs' scores, manifests and dual logs; tuning and pilot records; training logs; exploratory pass; paths made repo-relative). The 28 checkpoints (2.5 GB) are published as the public GitHub Release [`week2-models`](https://github.com/chikien07012006/Guarantee-aware-medical-screening/releases/tag/week2-models) (tag at `7d2b0a2`; public download, checksums and loading verified). To-do list for the evaluation owner: [docs/HANDOFF_final.md](docs/HANDOFF_final.md). Verified: `final_eval.sh` runs from the committed bundle alone.
- **11 Dec** — exploratory evaluation (100 re-splits, `outputs/week2/eval100/`) of all 28 final runs. RQ1 holds on both backbones: NP violation 1.5–4.5% (mean over seeds), naive rank 31–40%. RQ2: **no consistent gain**. The proposed method is −0.048 vs BCE in NP specificity on ResNet-50 (seeds disagree) and +0.040 on ViT-S/16 (both seeds), where weighted BCE (+0.152), `α_eff` without a regulariser (+0.150) and focal (+0.108) gain more. The quantile-gap ablation ranks first among constrained variants on ResNet but not on ViT. Write-up: [docs/week2_results.md](docs/week2_results.md) §5. Decided: no third seed; go to the 500-split evaluation.
- **11 Dec** — ViT-S/16 tune → pilot → final done (25 runs, 00:20–07:32, all `dirty: false`). Tuning picked `lr` 1e-5 × 8 epochs (val AUROC 0.922 vs 0.919 for 3 epochs at 3e-5). Pilot: 2 of 5 variants converged (default, τ); default selected. Dual lr 0.4 diverged (λ 34).
- **10 Dec** — ResNet-50 final stage done: 14 runs, seeds 0/1, all `dirty: false`. `final_eval.sh` now also draws Grad-CAM for BCE seed 0. BCE and proposed (seed 0) miss mostly different test melanomas on split v1 (BCE 5, proposed 4, only 1 shared).
- **10 Dec** — ResNet-50 primal-dual pilot: all 5 variants converged (λ ≈ 3–13, FNR_τ within 0.008 of budget); default selected; val AUROC 0.863 vs BCE 0.880. ResNet-50 final stage (14 runs, seeds 0/1) launched.
- **10 Dec** — ResNet-50 schedule sweep (Step 2) done on MPS: `lr` 1e-4 × 3 epochs selected (val AUROC 0.880, best epoch 1; fast overfitting fixed). Pilot selection changed to require dual convergence (Step 3); ResNet-50 pilot launched. GPU smoke test: primal-dual adds no visible per-step overhead.
- **10 Dec** — Week-2 write-up: [docs/week2_results.md](docs/week2_results.md) (protocol change, RQ1 validity and calibration-size results on the Week-1 models, implemented methods; RQ2 pending the Week-2 runs).
- **9 Dec** — role C: `src/evaluation/summary.py` (groups `{backbone}_{method}-seed{N}` runs, mean ± sd over seeds, paired Δ vs BCE, sweep by method; 7 tests) and `scripts/final_eval.sh` (evaluate → sweep → plots → Grad-CAM → summary). Role C code is complete; Step 5 waits for the Week-2 runs.
- **7 Dec** — implemented the validation-only tuning queue, primal-dual training and ablations, per-step dual logs and false-negative Grad-CAM. Verified the Kaggle cache and committed Week-1 split assignments locally. An abbreviated CPU pilot exercised both BCE and primal-dual training. Drafted the English slides and narration using the confirmed Week-1 results. The full optimization sweep and multi-seed runs still need compute.
- **5 Dec** — calibration-size sweep (role C): `src/evaluation/sweep.py` + `plot_sweep`, 7 tests; Week-1 result: specificity falls with n while k = 1 (59 → 85), jumps at n = 93 (k = 2); image-level calibration violates δ at k = 2 (6–12%).
- **5 Dec** — Step 2b done (role C): per-patient NP calibration in `evaluate.py` (+ `np_umbrella_image` secondary, patient-weighted FNR as primary violation estimand), manifest and split check count melanoma patients, 9 new tests; Week-1 scores re-evaluated at 500 re-splits into `results/week1_patient/`. Found that `tests/test_isic_data.py` (part A) fails to import `src.data.loaders`, which is not in the repo; not fixed (part A pipeline is unused).
- **5 Dec** — skeleton, pinned env, data download/audit, split, NP calibration, metrics (53 tests).
- **5 Dec** — data layer, models, losses, training script, evaluation module; ResNet-50 BCE/wBCE/focal baselines launched (epoch 0 of BCE: val AUROC 0.874, 160 s/epoch).
- **5 Dec** — plots, `docs/DATA.md`, ViT-S/16 + evaluation + plots queued behind the ResNet runs (~85 min total queue).
- **5 Dec** — all four baselines finished and evaluated. Fixed a pickle/object-dtype bug in `scores.npz` (patient ids now saved as str) and vectorised the Youden search. Results in `docs/week1_results.md`.
- **5 Dec** — found that `.gitignore`'s unanchored `data/` rule also ignored `src/data/`, so commit `1d9310d` (pushed to `origin/chun`) lacks the data package and a fresh clone cannot import `src.data`. Fixed by anchoring to `/data/*`; checked with a simulated clone (47 passed, 22 data-dependent skipped).
- **5 Dec** — decided to count calibration positives per patient (one random melanoma per calibration patient; split v1 n = 85, k = 1, α_eff ≈ 1.2%). Evidence: image-level calibration violated δ in 3 of 4 Week-1 models at 200 re-splits. Implementation is Step 2b.
- **5 Dec** — team chose the Week-1 data pipeline for all experiments; README data section restructured (part A kept as reference, marked not used). Checked split v1: no duplicate copies among calibration melanomas; 117 images from 85 patients.
- **5 Dec** — added `scripts/setup.sh` (one-command setup incl. release weights) and a README Quick start; tested on a fresh clone.
- **5 Dec** — merged `chun` into `main` (README conflicts resolved by documenting both data pipelines).
- **5 Dec** — pushed `947afd2` to `chun`; weights released as `week1-baselines`.
- **5 Dec** — handoff prepared: Week-1 results bundled in `results/week1/` (committed), weights staged with checksums for separate transfer; next steps written below.

## Handoff: next steps

Start here. Do the steps in order: steps 3–5 depend on step 2.

### State at handoff (5 Dec 2026)

- Code: data pipeline, ResNet-50 / ViT-S/16 training, NP calibration, metrics, evaluation, plots. `python -m pytest` → 69 passed.
- Results: four baselines, 100 re-splits, in [`results/week1/`](results/week1/) and [docs/week1_results.md](docs/week1_results.md). Headline: NP threshold violates 0–4% of re-splits (target ≤ 5%), naive rank 38–49%; guaranteed specificity 0.36–0.44.
- Open problem: **fast overfitting** (best val epoch 0–3; ViT train loss 0.38 → 0.02 while val AUROC falls 0.914 → 0.894).
- Runtime on an M4 Pro (MPS): ~160 s/epoch for ResNet-50, ~140 s for ViT-S/16; ~20 min per 8-epoch run.

### Setup for a new machine

```bash
git clone https://github.com/chikien07012006/Guarantee-aware-medical-screening.git
cd Guarantee-aware-medical-screening
scripts/setup.sh            # env, Kaggle data, split v1 check, cache, release weights, tests
source .venv/bin/activate
python -m src.training.train --config configs/resnet50_bce.yaml --smoke
```

Needs Python 3.12 and a Kaggle token in `~/.kaggle/access_token` (or run with `--skip-data`). Details: README → Quick start.

### Step 1 — Commit and tag

- [x] Code, configs, tests, docs and both PDFs committed in `1d9310d` (branch `chun`).
- [x] Follow-up commit `947afd2` on `chun`: `.gitignore` fix + `src/data/` (missing from `1d9310d`), `results/week1/`, handoff plan.
- [x] Weights published as the public GitHub Release [`week1-baselines`](https://github.com/chikien07012006/Guarantee-aware-medical-screening/releases/tag/week1-baselines) (tag at `947afd2`; download + checksums + loading verified).
- [x] Merged `chun` into `main` (5 Dec). `main` also contains `cc03d9d` "part A": an official-ISIC data pipeline (full resolution, duplicates removed, seed 42, manifest + checksums, `src/reproducibility.py` run recorder, calibration-size sweep).
- [x] **Data pipeline chosen (team decision, 5 Dec): the Week-1 pipeline** (Kaggle 224 px, `src/data/split.py`, split v1 seed 0, duplicates kept). All experiments, including the final results, use it; the Week-1 baselines need no re-run.
- [x] **Calibration positives: counted per patient** (decision 5 Dec, see Step 2b and "Decisions adopted").
- [x] Read [`2026_DL_Project.pdf`](2026_DL_Project.pdf) and incorporate the final deliverables in Step 6.
- Done when: `git status` is clean, so new runs record `dirty: false`.

### Step 2 — Fix overfitting (before anything else)

- [x] Add a small sweep: `lr` ∈ {1e-4, 3e-5, 1e-5} × `epochs` ∈ {3, 8}, with an optional `--epoch-size`. Run `python -m src.training.experiments --stage tune`.
- [x] Select by validation AUROC (ResNet-50 10 Dec, ViT-S/16 11 Dec; `outputs/week2/selection.json`, logs `outputs/week2/tune_resnet50.log`, `outputs/week2/vit_s16_all.log`).

  | ResNet-50 BCE, best val AUROC (epoch) | 3 epochs | 8 epochs |
  | --- | --- | --- |
  | lr 1e-4 | **0.880 (1)** | 0.875 (3) |
  | lr 3e-5 | 0.856 (2) | 0.874 (3) |
  | lr 1e-5 | 0.813 (2) | 0.846 (6) |

  Every trial peaks after epoch 0; longer training lowers train loss (0.53 → 0.25 at 1e-4) without raising val AUROC. With 60 validation melanomas, gaps < ~0.01 are noise. A 3-epoch ResNet-50 run takes ~8 min.

  | ViT-S/16 BCE, best val AUROC (epoch) | 3 epochs | 8 epochs |
  | --- | --- | --- |
  | lr 1e-4 | 0.915 (2) | 0.914 (0) |
  | lr 3e-5 | 0.919 (0) | 0.912 (1) |
  | lr 1e-5 | 0.917 (2) | **0.922 (4)** |

  The ViT winner leads by 0.003, which is within noise, but it more than doubled the remaining ViT compute (8-epoch runs, ~19 min each). The rule takes the highest AUROC with no preference for shorter schedules.
- [x] Re-train the baselines with the chosen setting: done inside the Step 4 final stage (BCE, weighted BCE, focal; both backbones, seeds 0/1). Exploratory 100-split evaluation done. Caveat: weighted BCE uses natural sampling and may be under-trained on ResNet-50's 3-epoch schedule (val AUROC 0.82–0.83).
- Files: `configs/*.yaml`, `src/training/train.py` (`DEFAULTS`).
- Done when: val AUROC no longer peaks at epoch 0 and the new baseline table replaces `results/week1/` (keep week 1 for comparison, write to `results/week2/`).
- Why first: the primal-dual constraint is evaluated on training data; if training melanomas are memorised, the constraint looks satisfied and λ collapses to 0.

### Step 2b — Patient-level calibration (implements the 5 Dec decision; no GPU, can run in parallel with Step 2)

**Decision.** The NP threshold is computed from **one randomly chosen melanoma image per calibration patient**, not from all calibration melanoma images. Image-level results are reported only as a secondary analysis labelled "assumes independent images".

**Why.** The guarantee `P(FNR > α) ≤ δ` assumes the calibration positives are independent. In split v1 the 117 calibration melanoma images come from 85 patients (22 patients contribute 54 images; up to 5 per patient), and a patient's melanomas score alike (ViT: within-patient variance of melanoma logits 4.3 vs 8.7 between patients). Measured on the Week-1 scores (200 patient-level re-splits, exploratory, violations judged by image-level test FNR):

| Run | Violation, all images (a) | Violation, one per patient (b) | NP specificity (a) → (b) |
| --- | --- | --- | --- |
| ResNet-50 BCE | 4.5% | 0.5% | 0.365 → 0.192 |
| ResNet-50 wBCE | 5.5% | 2.0% | 0.441 → 0.405 |
| ResNet-50 focal | 6.5% | 2.5% | 0.434 → 0.349 |
| ViT-S/16 BCE | 7.5% | 2.0% | 0.415 → 0.275 |

Image-level calibration reaches or exceeds δ = 5% for three of four models; per-patient calibration stays well inside it. The cost is lower specificity, because with n ≈ 85 the rank drops to k = 1 (the threshold is the lowest calibration melanoma score; k = 2 would need ≥ 93). That cost is what the proposed method (Step 3) targets.

**What the guarantee then says:** for a new patient from the same population and one of their melanomas chosen at random, the probability it is missed is ≤ 5%, with 95% confidence over the calibration draw.

Counts are stable: every split seed gives exactly 85 melanoma patients in calibration (the split stratifies patients), every evaluation re-split gives 86; always ≥ 59, always k = 1.

Tasks:
- [x] `src/evaluation/evaluate.py`: add `one_positive_per_patient(patients, y, rng)` (seeded; for the single split use seed 0, for re-split r use the re-split's rng). `thresholds()` takes the patient array; `np_umbrella` (primary) uses the per-patient subset; add `np_umbrella_image` = current image-level rule (secondary). `naive_rank` uses the same per-patient subset as `np_umbrella` so the comparison is like for like.
- [x] Violation estimand: primary = **patient-weighted** test FNR (each test melanoma patient weighs 1, averaged over their melanomas), which matches the guarantee above; also report image-level test FNR and the pooled-population FNR.
- [x] `src/training/train.py` manifest: record `n_cal_pos_images` and `n_cal_pos_patients`; compute `alpha_eff` from **patients** (split v1: 85 → 1/85 ≈ 0.0118).
- [x] `src/data/split.py` `make_split`: check the ≥ 59 minimum on melanoma **patients** in calibration, not images.
- [x] Tests: subset has exactly one image per positive patient and only calibration rows; deterministic given the seed; split v1 gives n = 85, k = 1; `alpha_eff` = 1/85.
- [x] Re-evaluate the Week-1 scores with the new protocol (offline, minutes) into `results/week1_patient/` so the report can show image-level vs per-patient side by side. From Step 2 on, all results use the new protocol.
- Done when: tests pass and `results/week1_patient/results.md` reproduces the per-patient column above (to within re-split noise).
- **Done (5 Dec, role C).** 500 re-splits: per-patient violation 1.6–2.6% (test patient FNR), image-level 4.6–7.4% (3 of 4 models > 5%); NP specificity per patient 0.21 / 0.41 / 0.36 / 0.27 (BCE / wBCE / focal / ViT). Table and notes: [`results/week1_patient/README.md`](results/week1_patient/README.md). The table above (200 re-splits) differs from the 500-split numbers by re-split noise only; specificities agree to ±0.01.
- Implementation notes: the per-patient pick in re-splits uses its own random stream (`default_rng([seed, 1])`), so re-split masks equal the image-level protocol's; `thresholds(..., cal_patients=None)` treats each image as its own patient; `naive_rank` uses the per-patient subset, `youden` all cal images. Manifest field `n_cal_pos` now means melanoma **patients** (also written as `n_cal_pos_patients`, plus `n_cal_pos_images`); Week-1 manifests still hold the old image count (117) and `alpha_eff` 2/117 — `evaluate.py` recomputes both from `scores.npz`. `split.json` counts gain `positive_patients`.

### Step 3 — Implement the primal-dual loss (proposal slide 7)

`L = FPR_τ(θ,t) + λ·(FNR_τ(θ,t) − α_eff + ξ) + β·R_QG(θ)`

- [x] `src/training/primal_dual.py`: sigmoid surrogates `σ((t−s)/τ)` for FNR and `σ((s−t)/τ)` for FPR; dual ascent `λ ← max(0, λ + η·(FNR_τ − α_eff + ξ))`.
- [x] The rolling bank keeps up to 512 detached melanoma logits from training batches.
- [x] The training cutoff is the `ceil(target × current bank size)`-th lowest bank score. See the [README](README.md#week-2-experiments) for the gradient and calibration details.
- [x] `R_QG` penalizes the gap between the bank median and the training cutoff. CVaR and no-regularizer variants support the ablation.
- [x] `α_eff` from `src.calibration.np_umbrella.alpha_eff(n, α, δ)` with **n = calibration melanoma patients** (split v1 gives 1/85).
- [x] The toy test trains synthetic scores until the FNR surrogate enters its budget and the multiplier settles.
- [x] `loss: primal_dual` writes λ, `FNR_τ`, `FPR_τ` and the training cutoff to `primal_dual.csv`.
- [x] Pilot selection (10 Dec): `src/training/experiments.py` now keeps the best val AUROC **among variants whose dual converged**, judged on the last quarter of `primal_dual.csv`: surrogate FNR within one target of its budget (`FNR_τ − target + ξ ≤ target`) and the multiplier settled (mean λ changes ≤ 10% between the last two quarters). If none converge it falls back to best val AUROC and records `pilot_fallback: true`; diagnostics are stored per trial in `selection.json`. Tests: `tests/test_experiments.py`.
- [x] ResNet-50 pilot (10 Dec, 3 epochs, lr 1e-4; log `outputs/week2/pilot_resnet50.log`): **all 5 variants converged**, λ settles at a positive value (constraint active), surrogate FNR ends within 0.008 of the 1.2% budget. Selected: default settings (no fallback).

  | Variant | Best val AUROC (epoch) | Violation (last ¼) | λ end | λ drift |
  | --- | --- | --- | --- | --- |
  | **default** | **0.863 (0)** | +0.002 | 4.0 | 2% |
  | margin ξ = 0.002 | 0.863 (1) | +0.006 | 4.4 | 5% |
  | β = 0.05 | 0.857 (1) | +0.008 | 4.4 | 6% |
  | dual lr 0.4 | 0.851 (0) | +0.005 | 13.0 | 5% |
  | τ = 0.15 | 0.840 (0) | +0.000 | 3.2 | 1% |

  Val AUROC is **0.017 below BCE (0.880)** for the best variant, so the "not worse than BCE" criterion is not met (borderline: 60 validation melanomas). The constraint trades global ranking for the lower tail of melanoma scores; the deciding metric is NP specificity in Step 5. 3 of 5 variants peak at epoch 0 — a lower lr for constrained runs is a possible follow-up if the final results are weak.
- [x] ViT-S/16 pilot (11 Dec, 8 epochs, lr 1e-5): **2 of 5 variants converged**. Default selected (no fallback).

  | Variant | Best val AUROC (epoch) | Violation (last ¼) | λ end | λ drift | Converged |
  | --- | --- | --- | --- | --- | --- |
  | dual lr 0.4 | 0.894 (5) | +0.217 | 34.1 | 85% | no (diverged) |
  | **default** | **0.889 (7)** | +0.008 | 3.8 | 7% | yes |
  | margin ξ = 0.002 | 0.884 (7) | +0.010 | 4.4 | 11% | no (drift) |
  | β = 0.05 | 0.880 (5) | +0.009 | 4.0 | 12% | no (drift) |
  | τ = 0.15 | 0.876 (1) | +0.002 | 4.0 | 2% | yes |

  The selected variant is 0.033 below ViT BCE (0.922) on val AUROC.
- [x] (Superseded) The 7 Dec 12-step CPU pilot was a smoke test only; the full pilots above replace it.
- Done when: the toy test passes and a pilot run shows λ converging, with val AUROC not worse than BCE. **Status:** λ converges (both backbones). The AUROC condition is not met: −0.017 (ResNet) and −0.033 (ViT). Report this; the deciding metric is NP specificity (Step 5).

### Step 4 — Main experiments

- [x] Proposed method vs BCE / weighted BCE / focal, ResNet-50 and ViT-S/16, **2 training seeds** (seeds 0, 1): 28 runs in `outputs/week2/runs/`, all with `scores.npz` and `dirty: false` (ResNet 10 Dec 20:51–22:55; ViT 11 Dec, ~19 min per run). A third seed was considered (seed spread ±0.09 in NP specificity) and not run, because of the deadline.
- [x] Nominal-level Lagrangian and `α_eff` without a regularizer provide the matched target comparison. The queue also includes the quantile-gap and CVaR ablations. Done for both backbones.
- [ ] Optional if time: partial-AUC and conformal-risk-training baselines.
- The default queue has 12 schedule trials, 10 constrained pilots and 28 final runs. The Week-1 eight-epoch runs took about 20 minutes each on an M4 Pro; use the selected epoch budgets and target hardware to estimate the total.
- Done when: every configuration has ≥ 2 seeds with `scores.npz` and a clean (`dirty: false`) manifest.

### Step 5 — Final evaluation and figures

- [x] `--splits 500` for every run: done 11 Dec → `results/week2/` (checks in `docs/week2_results.md` §5.6). The 100-split pass is kept as `results/week2/exploratory_100/`.
- [x] Calibration-size sweep (`src/evaluation/sweep.py`): subsample calibration melanoma **patients**, n = 59–85, on the Week-1 scores (`results/week1_patient/sweep/`) and on all 28 Week-2 runs (`results/week2/sweep/`, by method in `results/week2/summary/summary_sweep.png`). The image-level secondary analysis extends to n = 98, labelled as assuming independence.
- [x] Figures regenerated on the final runs (`results/week2/figs/`, `results/week2/summary/*.png`; list in `docs/week2_results.md` §7), including false-negative Grad-CAM for ResNet BCE / proposed and ViT proposed (seed 0).
- [x] Report both violation estimates (test FNR and pooled FNR) and say why: `docs/week2_results.md` §5.1.
- [x] Final summary across methods and seeds: `src/evaluation/summary.py` (table + `summary_methods.png`, `summary_sweep.png`, paired Δ vs BCE); one command for all of Step 5: `scripts/final_eval.sh`. Checked on Week-1 results (`results/week1_patient/summary/`).
- Done when: one table answers RQ1 (violation rates, cost vs n) and RQ2 (specificity at the guaranteed threshold, proposed vs baselines).

### Step 6 — Report, slides, video (deadline 13 Dec)

- [x] Results narrative written (12 Dec): [docs/final_report.md](docs/final_report.md), following the course's Steps 1–5, with a 13-slide plan (5-min and 15-min versions) and the figure for each slide. Original task: complete the English results narrative with numerical and qualitative evidence from Steps 4–5. Cover the question, dataset, model design, experiments and conclusions. Report negative results and discuss 224 px resolution, the single dataset, the i.i.d. assumption and reuse of a finite pool.
- [x] Final slides exported as PDF (16 slides, 13 Dec). Recorded video: 13 min 26 s (the brief allows up to 15 min for the final video). In-class version (up to 5 min, 15 or 17 Dec): slides 1, 2, 4, 6, 7, 8, 11, 13, about 35 s each; presenter per slide is in the Canva speaker notes.
- [x] Packaged as `Final_20262949_20262948_20242009.zip` (slides PDF, video, source code) on 13 Dec. Upload to Google Drive and share the link with the instructor (email subject `Final_20262949_20262948_20242009`).

### Decisions already made (do not revisit without reason)

See "Decisions adopted" above. In particular: Week-1 data pipeline (Kaggle 224 px, split v1 seed 0); 50/10/20/20 patient split; **calibration positives counted per patient (one random melanoma per calibration patient, n = 85, k = 1, α_eff ≈ 1.2%)**; flag if `score > t`; logits not probabilities; model selection on val AUROC; cal/test scored once after training; ChestX-ray14 is optional.
