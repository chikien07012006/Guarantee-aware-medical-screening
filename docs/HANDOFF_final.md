# Final handoff: evaluation and everything before the report

Written 11 Dec 2026. **All training is finished.** What remains is CPU evaluation, checks and documentation, so
that the final report, slides and video (due **13 Dec**) can be written from finished numbers and figures. Work
through the tasks in order. Tick boxes in this file as you go and commit them.

## Where things stand

| Area | Status |
| --- | --- |
| Data, split v1, per-patient NP calibration | Done (`docs/DATA.md`, `results/week1_patient/`) |
| Week-1 baselines, RQ1 on them (500 re-splits) | Done (`docs/week2_results.md` §2–3) |
| Week-2 training: schedule tuning, primal-dual pilots, 28 final runs (2 seeds) | **Done**, committed in [`results/week2/`](../results/week2/README.md); weights in release `week2-models` |
| Exploratory evaluation (100 re-splits) | Done, `results/week2/exploratory_100/`, written up in `docs/week2_results.md` §5 |
| **Final evaluation (500 re-splits), checks, analysis, figures** | **Your tasks 1–6 below** |
| Report, slides, video, zip (handoff Step 6 in `plan.md`) | After your tasks |

**Headline so far (exploratory, will be replaced by your 500-split numbers):**
- **RQ1 holds.** The per-patient NP threshold keeps violations at 1.5–4.5% for every method; the naive threshold fails
  31–40% of the time.
- **RQ2 shows no consistent gain from the proposed method.** It is −0.048 vs BCE on ResNet-50 and +0.040 on ViT-S/16.
  On ViT, weighted BCE, the constraint without a regulariser and focal loss all gain more.
- **Seed variance is as large as most effects.**

## Decisions you must not change

Week-1 data pipeline (Kaggle 224 px, split v1 seed 0) · 50/10/20/20 patient split · **calibration positives counted
per patient** (one random melanoma per calibration patient: n = 85, k = 1, `α_eff` = 1/85) · α = δ = 0.05 · flag when
`logit > t` · fp32 logits · model selection on validation AUROC · violations reported two ways (patient-weighted test FNR
= primary; pooled-population FNR) · 2 training seeds (a third was considered and dropped for time). Background:
`plan.md` → "Decisions adopted".

---

## Task 0: setup (about 30 min, mostly the download)

- [x] Clone and set up. You need Python 3.12 and a Kaggle token in `~/.kaggle/access_token`. The data and cache are
      only needed for Grad-CAM (task 2c).

  ```bash
  git clone https://github.com/chikien07012006/Guarantee-aware-medical-screening.git
  cd Guarantee-aware-medical-screening
  scripts/setup.sh                 # env, Kaggle data, split v1 check, image cache, Week-1 weights, tests
  source .venv/bin/activate
  python -m pytest -q              # all must pass (113 with the data; data-dependent tests skip without it)
  ```

  No Kaggle token? Run `scripts/setup.sh --skip-data`. Everything except Grad-CAM still works.

## Task 1: get the Week-2 weights (only for Grad-CAM)

- [x] (4 checkpoints needed for Grad-CAM, checksums OK) Download the 28 checkpoints from the release `week2-models` and verify them against the committed checksums.
      This puts each one at `results/week2/run_artifacts/<run>/best.pt`. `*.pt` is git-ignored, so they are never
      committed.

  ```bash
  REL=https://github.com/chikien07012006/Guarantee-aware-medical-screening/releases/download/week2-models
  mkdir -p outputs/handoff_weights_week2 && cd outputs/handoff_weights_week2
  for f in $(awk '{print $2}' ../../results/week2/weights_SHA256SUMS); do curl -fL -O "$REL/$f"; done
  cp ../../results/week2/weights_SHA256SUMS SHA256SUMS && shasum -a 256 -c SHA256SUMS   # all must say OK
  for f in *.pt; do cp "$f" "../../results/week2/run_artifacts/${f%.pt}/best.pt"; done
  cd ../..
  ```

  If the release does not exist yet, ask the project owner. The weights are staged and checksummed on their machine.

## Task 2: final evaluation, 500 re-splits (minutes, CPU)

- [x] **2a. Run it.** This writes everything into `results/week2/`, next to `run_artifacts/`.

  ```bash
  RUNS=results/week2/run_artifacts scripts/final_eval.sh                 # with Grad-CAM (needs tasks 0–1)
  RUNS=results/week2/run_artifacts scripts/final_eval.sh --skip-gradcam  # without weights or images
  ```

  It produces:
  - `results.md` / `results.json`: every run × threshold method, violations with Wilson CIs.
  - `sweep/`: specificity vs number of calibration patients, n = 59…85.
  - `figs/`: score distributions, ROC, training curves, λ trajectories, Grad-CAM.
  - `summary/summary.md` and `summary/*.png`: mean ± sd over seeds, paired Δ vs BCE, the RQ1 sweep table.

  The script warns if any run was recorded with uncommitted code. There should be no warning.

- [x] **2b. Check the run count.** The header of `summary/summary.md` must say **28 runs** and **500** re-splits.

- [x] **2c. Grad-CAM for ViT.** (Done 11 Dec: ViT BCE seed 1 also has no test false negatives, so only ViT proposed seed 0 has a figure.) The script draws `*_primal_dual-seed0` and `*_bce-seed0`. ViT BCE seed 0 has **no**
      test false negatives at its NP threshold, so no figure is produced for it (this is expected). Draw seed 1 instead
      for a ViT comparison:

  ```bash
  python -m src.visualization.grad_cam results/week2/run_artifacts/vit_s16_bce-seed1 --out results/week2/figs
  ```

## Task 3: verify the numbers (the C-column "final metric verification")

- [x] **3a. Every artifact maps to a commit and config.** All 28 manifests must have `dirty: false`. There should be exactly
      2 commit hashes: `ca5be39` (14 ResNet-50 runs, 10 Dec) and `dc2ffeb` (14 ViT-S/16 runs, 11 Dec).

  ```bash
  grep -h '"dirty"' results/week2/run_artifacts/*/manifest.json | sort | uniq -c
  grep -h '"commit"' results/week2/run_artifacts/*/manifest.json | sort | uniq -c
  ```

- [x] **3b. Leakage and protocol checks.**
  - `python -m pytest -q` must pass. It includes the patient-overlap and "training never touches other splits" tests.
  - Confirm `n_cal_pos` = 85 and `alpha_eff` = 0.01176 in every manifest.

- [x] **3c. Recompute one threshold by hand.** Take `resnet50_primal_dual-seed0` on split v1:
  1. Use `src.evaluation.evaluate.one_positive_per_patient` with seed 0 to take one melanoma per calibration patient.
  2. The threshold is the lowest of those 85 logits (k = 1).
  3. Check the test specificity and missed melanomas against `results.md`. The exploratory pass gave threshold
     ≈ −0.06, 4 of 108 test melanomas missed, specificity 0.520.

- [x] **3d. Compare with the exploratory pass.**
  - 500-split means should be within about ±0.02 of `results/week2/exploratory_100/summary.md`.
  - The per-seed Δ signs should not flip for the large effects.
  - Note any that do flip; they are the fragile claims.

- [x] **3e. Check both violation estimates.** For each method, check that the pooled-population FNR violation is
      ≤ the test-FNR violation. Pooled is optimistic and test-FNR is noisy (see the docstring in
      `src/evaluation/evaluate.py`). The report must state both and why.

## Task 4: analysis (the C-column "analyse guarantee cost, failure cases, limitations")

Write the findings straight into `docs/week2_results.md` (task 5). Answer these questions:

- [x] **Guarantee cost (RQ1).**
  - What is the NP specificity, and unnecessary biopsies per 1,000, for each method?
  - How does it change with n (sweep)? Is there the same k = 1 sawtooth as in Week 1?
  - What would k = 2 (n ≥ 93) buy?
- [x] **RQ2 verdict.** Does the proposed method beat BCE on either backbone once the 500-split and per-seed numbers are
      in? Use the paired Δ table, counting seeds with Δ > 0. Say plainly if there is no gain: `plan.md` → "Risks" asks
      for negative results to be reported.
- [x] **Ablation.** Rank quantile gap vs CVaR vs no regulariser vs nominal target on each backbone. On the exploratory
      numbers the ranking differs between ResNet and ViT.
- [x] **AUROC vs guaranteed specificity.** Exploratory: ViT BCE had the best AUROC and the worst NP specificity among
      baselines. Does this hold at 500 splits?
- [x] **Failure cases (Grad-CAM).**
  - Which test melanomas does each model miss, and how many are shared? Exploratory, ResNet seed 0: BCE 5, proposed 4,
    1 shared.
  - Describe the visible failure modes: hair occlusion, low contrast, regular-looking lesions.
  - The heatmaps on misses are mostly flat. Describe them as "little evidence for melanoma", not as "attention to the
    corner".
- [x] **Limitations** (already listed in `docs/week2_results.md` §6; confirm and extend):
  - 2 seeds.
  - 224 px images without metadata.
  - A single dataset.
  - The i.i.d. assumption.
  - The re-splits reuse one finite pool.
  - Schedules were tuned on BCE only. Weighted BCE may be under-trained on ResNet's 3-epoch schedule.
  - Constrained models have 0.02–0.03 lower validation AUROC than BCE.
  - The ViT schedule won its tuning by a noise-level 0.003.

## Task 5: update the documents

- [x] `docs/week2_results.md`:
  - Replace the exploratory table and reading in §5 with the 500-split numbers. Keep the "exploratory" table out, or
    label it clearly.
  - Update the status block.
  - Add the guarantee-cost and failure-case analysis from task 4.
- [x] `plan.md`:
  - Tick Step 5 in "Handoff: next steps" and the Week-2 items.
  - Add a progress-log entry with the date and headline numbers.
- [x] `results/week2/README.md`: add the new outputs (`results.md`, `sweep/`, `figs/`, `summary/`).

## Task 6: commit and publish

- [x] (Done 11 Dec, `0220e62`.) Commit `results/week2/` (everything except `*.pt`, which git ignores) and the updated docs, then push to `main`.

  ```bash
  git add results/week2 docs plan.md && git status   # check that no .pt or data files are staged
  git commit -m "Final 500-split evaluation of the Week-2 runs" && git push origin main
  ```

- [x] **Report-ready figures.** List in `docs/week2_results.md` which files go into the report and slides:
  - `summary/summary_methods.png`: RQ2 bar chart.
  - `summary/summary_sweep.png`: RQ1 cost vs n.
  - One `figs/*_scores.png` with the thresholds.
  - A λ trajectory from `figs/`.
  - The Grad-CAM pair, ResNet BCE vs proposed.

## Smaller open items (do if time allows)

- [x] (Done 12 Dec: `data-v1` on `947afd2`.) **Dataset manifest tag** (Week-1 A column):
      `git tag -a data-v1 -m "split v1 (seed 0), Kaggle 224 px ISIC 2020" && git push origin data-v1`.
      Ask the owner first; tags are shared.
- [ ] (Skipped 12 Dec: optional; code stays frozen after the final results.) **Code cleanup** (Week-2 B column): remove dead code and stale comments only. **Do not change** anything under
      `src/training/` or `src/evaluation/` that affects results after task 2.

## After this: the report (handoff Step 6, due 13 Dec): done 13 Dec

Done: narrative in `docs/final_report.md`, 16-slide deck and 13.5-minute video, submitted as
`Final_20262949_20262948_20242009.zip`. The notes below are kept for the record.

Based on tasks 2–5: an English results narrative, slides as a PDF (a draft exists from 7 Dec using Week-1 numbers), a
recorded video of up to 5 minutes, and `Final_[studentIDs].zip` (slides, video, source code) uploaded to Google
Drive with the link sent to the instructor. Details are in `plan.md` → Step 6 and `2026_DL_Project.pdf`.

## Reference

| What | Where |
| --- | --- |
| Live tracker and decisions | `plan.md` |
| Week-2 write-up (fill in) | `docs/week2_results.md` |
| Week-2 bundle (scores, manifests, selection, logs) | `results/week2/` |
| Evaluation code | `src/evaluation/{evaluate,sweep,summary}.py`, `scripts/final_eval.sh` |
| Figures | `src/visualization/{plots,grad_cam}.py` |
| Training (finished; for reference) | `src/training/{train,experiments,primal_dual}.py` |
