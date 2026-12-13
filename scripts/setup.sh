#!/usr/bin/env bash
# One-command setup for a fresh clone: environment, data, split, cache, model weights, tests.
#
#   scripts/setup.sh                       # everything
#   scripts/setup.sh --skip-data           # no Kaggle download / split / cache (no token needed)
#   scripts/setup.sh --skip-weights        # no release downloads at all
#   scripts/setup.sh --skip-week2-weights  # Week-1 weights only (~370 MB instead of ~2.9 GB)
#   scripts/setup.sh --skip-tests
#   VENV=~/.venv scripts/setup.sh    # use another virtualenv location (default: .venv in the repo)
#
# Safe to re-run: each step skips work that is already done and verified.
set -euo pipefail

REPO_SLUG="chikien07012006/Guarantee-aware-medical-screening"
RELEASE_TAG="week1-baselines"
RELEASE_TAG_WEEK2="week2-models"
KAGGLE_DATASET="nischaydnk/isic-2020-jpg-224x224-resized"
RUNS="resnet50_bce-seed0 resnet50_wbce-seed0 resnet50_focal-seed0 vit_s16_bce-seed0"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VENV="${VENV:-$ROOT/.venv}"
PY="$VENV/bin/python"

SKIP_DATA=0; SKIP_WEIGHTS=0; SKIP_WEEK2=0; SKIP_TESTS=0
for arg in "$@"; do
  case "$arg" in
    --skip-data) SKIP_DATA=1 ;;
    --skip-weights) SKIP_WEIGHTS=1 ;;
    --skip-week2-weights) SKIP_WEEK2=1 ;;
    --skip-tests) SKIP_TESTS=1 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }
ok()   { printf '    ok: %s\n' "$*"; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

sha256_check() {  # verify a SHA256SUMS file in the current directory
  if command -v shasum >/dev/null; then shasum -a 256 -c "$1"; else sha256sum -c "$1"; fi
}

# ---------------------------------------------------------------- 1. environment
step "1/6 Python 3.12 environment ($VENV)"
if [ ! -x "$PY" ]; then
  PY312="$(command -v python3.12 || true)"
  [ -n "$PY312" ] || die "python3.12 not found. Install Python 3.12 (e.g. 'brew install python@3.12' or 'uv python install 3.12') and re-run."
  "$PY312" -m venv "$VENV"
fi
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
  || die "$VENV is not a Python 3.12 environment; remove it or set VENV to another path."
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -r requirements.txt
"$PY" -m pip check >/dev/null || die "pip check failed in $VENV"
ok "$("$PY" -c 'import torch, timm; d="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"); print(f"torch {torch.__version__}, timm {timm.__version__}, device {d}")')"

# ---------------------------------------------------------------- 2-4. data
if [ "$SKIP_DATA" = 1 ]; then
  step "2-4/6 data: skipped (--skip-data)"
else
  step "2/6 ISIC 2020 (224 px) from Kaggle -> data/isic2020"
  META="data/isic2020/train-metadata.csv"
  if [ ! -f "$META" ]; then
    if [ ! -f "$HOME/.kaggle/access_token" ] && [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ -z "${KAGGLE_API_TOKEN:-}${KAGGLE_KEY:-}" ]; then
      die "No Kaggle credentials. Create a token at https://www.kaggle.com/settings (API section),
       save it to ~/.kaggle/access_token, run 'chmod 600 ~/.kaggle/access_token', and re-run.
       Or re-run with --skip-data to set up everything else."
    fi
    "$VENV/bin/kaggle" datasets download -d "$KAGGLE_DATASET" -p data/isic2020 --unzip
  fi
  "$PY" - <<'EOF'
import pandas as pd, pathlib
df = pd.read_csv("data/isic2020/train-metadata.csv")
n_files = sum(1 for _ in pathlib.Path("data/isic2020/train-image").rglob("*.jpg"))
assert (len(df), int(df.target.sum()), df.patient_id.nunique(), n_files) == (33126, 584, 2056, 33126), \
    (len(df), int(df.target.sum()), df.patient_id.nunique(), n_files)
print("    ok: 33,126 images, 584 melanomas, 2,056 patients")
EOF

  step "3/6 patient-level split v1 (seed 0) -> data/splits/v1"
  if [ ! -f data/splits/v1/split.json ]; then
    "$PY" -m src.data.split --csv "$META" --seed 0 --out data/splits/v1 >/dev/null
  fi
  for s in train val cal test; do
    cmp -s "data/splits/v1/${s}_patients.csv" "results/week1/split_v1/${s}_patients.csv" \
      || die "data/splits/v1/${s}_patients.csv differs from the committed results/week1/split_v1 (delete data/splits/v1 and re-run)."
  done
  ok "identical to the split used for the Week-1 results"

  step "4/6 image cache -> data/cache/isic224_u8.npy (5 GB)"
  "$PY" -c "from src.data.dataset import build_cache; build_cache('data/isic2020', 'data/cache/isic224_u8.npy')"
  ok "cache ready"
fi

# ---------------------------------------------------------------- 5. weights
if [ "$SKIP_WEIGHTS" = 1 ]; then
  step "5/6 weights: skipped (--skip-weights)"
else
  step "5/6 Week-1 weights from release '$RELEASE_TAG' -> outputs/runs/<run>/"
  W="outputs/handoff_weights"
  mkdir -p "$W"
  BASE="https://github.com/$REPO_SLUG/releases/download/$RELEASE_TAG"
  for f in SHA256SUMS $(for r in $RUNS; do echo "$r.pt"; done); do
    if [ "$f" = SHA256SUMS ] || [ ! -f "$W/$f" ]; then
      curl -fsSL --retry 3 -o "$W/$f.part" "$BASE/$f" && mv "$W/$f.part" "$W/$f"
    fi
  done
  (cd "$W" && sha256_check SHA256SUMS >/dev/null) || die "checksum mismatch in $W (delete the bad file and re-run)"
  ok "4 checkpoints verified against SHA256SUMS"
  for r in $RUNS; do
    mkdir -p "outputs/runs/$r"
    cp "$W/$r.pt" "outputs/runs/$r/best.pt"
    cp "results/week1/run_artifacts/$r/manifest.json" "results/week1/run_artifacts/$r/scores.npz" "outputs/runs/$r/"
  done
  ok "outputs/runs/<run>/{best.pt,manifest.json,scores.npz} in place"

  if [ "$SKIP_WEEK2" = 1 ]; then
    ok "Week-2 weights skipped (--skip-week2-weights)"
  else
    step "5b/6 Week-2 final weights (28 runs, ~2.5 GB) from release '$RELEASE_TAG_WEEK2' -> results/week2/run_artifacts/<run>/best.pt"
    W2="outputs/handoff_weights_week2"
    mkdir -p "$W2"
    BASE2="https://github.com/$REPO_SLUG/releases/download/$RELEASE_TAG_WEEK2"
    cp results/week2/weights_SHA256SUMS "$W2/SHA256SUMS"   # committed checksums are the reference
    for f in $(awk '{print $2}' "$W2/SHA256SUMS"); do
      if [ ! -f "$W2/$f" ]; then
        curl -fsSL --retry 3 -o "$W2/$f.part" "$BASE2/$f" && mv "$W2/$f.part" "$W2/$f"
      fi
    done
    (cd "$W2" && sha256_check SHA256SUMS >/dev/null) || die "checksum mismatch in $W2 (delete the bad file and re-run)"
    ok "28 checkpoints verified against results/week2/weights_SHA256SUMS"
    for f in "$W2"/*.pt; do
      r="$(basename "$f" .pt)"
      ln -f "$f" "results/week2/run_artifacts/$r/best.pt" 2>/dev/null || cp "$f" "results/week2/run_artifacts/$r/best.pt"
    done
    ok "results/week2/run_artifacts/<run>/best.pt in place (git-ignored)"
  fi
fi

# ---------------------------------------------------------------- 6. tests
if [ "$SKIP_TESTS" = 1 ]; then
  step "6/6 tests: skipped (--skip-tests)"
else
  step "6/6 tests"
  "$PY" -m pytest -q
fi

step "Done"
cat <<EOF
    Activate:   source $VENV/bin/activate
    Reproduce:  RUNS=results/week2/run_artifacts scripts/final_eval.sh   # all final tables and figures
    Report:     docs/final_report.md
    Smoke run:  python -m src.training.train --config configs/resnet50_bce.yaml --smoke
EOF
