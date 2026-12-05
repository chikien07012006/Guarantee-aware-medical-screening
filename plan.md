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

The schedule above was not followed; this section records what actually exists and is updated as work lands. The proposal ([Proposal.pdf](Proposal.pdf)) puts analysis, slides, video and code at **4–13 Dec 2026**. Owners and new dates are **not yet assigned** (see table at the bottom).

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
- [ ] Fix fast overfitting before the proposed-method runs (lower LR / fewer epochs / regularisation; tune on val only)
- [ ] Re-run the evaluation at 500 re-splits and add a second training seed for the final table
- [x] Data documentation (`docs/DATA.md`); split v1 is frozen (seed 0, `data/splits/v1`). Dataset manifest tag still needs a commit.

### Week-2 items

- [ ] Remaining baselines: partial AUC, nominal-level Lagrangian, conformal risk training
- [ ] Differentiable FNR/FPR surrogates, dual update, `alpha_eff`-constrained model
- [ ] Positive-score memory bank + soft quantile-gap regulariser (+ CVaR / none ablations)
- [ ] 500 re-splits for the final estimate; calibration-size sweep
- [ ] Grad-CAM for false negatives; results narrative, slides, video

### Decisions adopted (override the original plan)

- Split is **50/10/20/20** (train/val/cal/test) per the proposal, not 60/20/20.
- Convention: flag a lesion when `score > t`, `t` = k-th lowest calibration-positive score; `alpha_eff = k/n`.
- Scores are fp32 **logits** (sigmoid saturates and creates ties; ties break the NP continuity argument).
- Model selection metric: validation AUROC. Training in fp32.
- MedMNIST smoke test replaced by an ISIC-subset smoke test (`--smoke`).
- Baseline definitions: `bce` = balanced sampler + BCE; `wbce` = natural sampling + `pos_weight = n_neg/n_pos`; `focal` = balanced sampler + focal (γ=2, no α).
- Guarantee violations are reported two ways (test-FNR and pooled-population FNR) because a finite test set makes the first noisy and the pooled population makes the second optimistic; see `src/evaluation/evaluate.py`.
- Runs recorded while the repo has uncommitted changes carry `git.dirty: true` in their manifest; commit before the final runs.

### Progress log

- **5 Dec** — skeleton, pinned env, data download/audit, split, NP calibration, metrics (53 tests).
- **5 Dec** — data layer, models, losses, training script, evaluation module; ResNet-50 BCE/wBCE/focal baselines launched (epoch 0 of BCE: val AUROC 0.874, 160 s/epoch).
- **5 Dec** — plots, `docs/DATA.md`, ViT-S/16 + evaluation + plots queued behind the ResNet runs (~85 min total queue).
- **5 Dec** — all four baselines finished and evaluated. Fixed a pickle/object-dtype bug in `scores.npz` (patient ids now saved as str) and vectorised the Youden search. Results in `docs/week1_results.md`.

### Owners

| Item | Owner | Due |
| --- | --- | --- |
| Data loader + ResNet-50 BCE baseline | _tbd_ | _tbd_ |
| Primal-dual training | _tbd_ | _tbd_ |
| Repeated-split evaluation + figures | _tbd_ | _tbd_ |
