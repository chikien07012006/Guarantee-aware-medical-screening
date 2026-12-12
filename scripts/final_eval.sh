#!/usr/bin/env bash
# Final evaluation (role C): every finished Week-2 run -> results/week2/.
#   scripts/final_eval.sh                  # 500 re-splits, all steps
#   SPLITS=100 scripts/final_eval.sh       # quick exploratory pass
#   scripts/final_eval.sh --skip-gradcam   # no image cache / weights on this machine
# Env: RUNS (default outputs/week2/runs), OUT (default results/week2), PY (default python).
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS=${RUNS:-outputs/week2/runs}; OUT=${OUT:-results/week2}; SPLITS=${SPLITS:-500}; PY=${PY:-python}
SKIP_GRADCAM=0; [ "${1:-}" = "--skip-gradcam" ] && SKIP_GRADCAM=1

runs=()
for d in "$RUNS"/*/; do
  [ -f "$d/scores.npz" ] && [ -f "$d/manifest.json" ] && runs+=("${d%/}")
done
[ ${#runs[@]} -gt 0 ] || { echo "no finished runs (scores.npz + manifest.json) in $RUNS" >&2; exit 1; }
echo "==> ${#runs[@]} runs, $SPLITS re-splits -> $OUT"
dirty=$(grep -l '"dirty": true' "${runs[@]/%//manifest.json}" || true)
[ -z "$dirty" ] || echo "    warning: runs recorded with uncommitted changes:"$'\n'"$dirty"

echo "==> 1/5 threshold comparison + re-splits";  "$PY" -m src.evaluation.evaluate "${runs[@]}" --splits "$SPLITS" --out "$OUT" >/dev/null
echo "==> 2/5 calibration-size sweep";            "$PY" -m src.evaluation.sweep "${runs[@]}" --splits "$SPLITS" --out "$OUT/sweep" >/dev/null
echo "==> 3/5 per-run figures";                   "$PY" -m src.visualization.plots "${runs[@]}" --out "$OUT/figs"
if [ "$SKIP_GRADCAM" = 1 ]; then
  echo "==> 4/5 Grad-CAM: skipped"
else
  # Proposed method and the BCE baseline side by side (seed 0): which melanomas each one misses.
  pd=(); for r in "${runs[@]}"; do case "$r" in *_primal_dual-seed0|*_bce-seed0) pd+=("$r");; esac; done
  if [ ${#pd[@]} -gt 0 ]; then echo "==> 4/5 Grad-CAM (false negatives, proposed + BCE)"; "$PY" -m src.visualization.grad_cam "${pd[@]}" --out "$OUT/figs"
    echo "==> 4/5 Grad-CAM (true positives, proposed + BCE)"; "$PY" -m src.visualization.grad_cam "${pd[@]}" --kind tp --out "$OUT/figs"
  else echo "==> 4/5 Grad-CAM: no *_primal_dual-seed0 or *_bce-seed0 run, skipped"; fi
fi
echo "==> 5/5 summary across methods and seeds"
"$PY" -m src.evaluation.summary "$OUT/results.json" --sweep "$OUT/sweep/sweep.json" --out "$OUT/summary" >/dev/null
echo "Done: $OUT/summary/summary.md, $OUT/summary/*.png, $OUT/figs/"
