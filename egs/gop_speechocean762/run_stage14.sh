#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: uv run bash run_stage14.sh TRAIN_NPZ TEST_NPZ OUTDIR [stage14|full|diag]" >&2
  exit 2
fi

TRAIN_NPZ="$1"
TEST_NPZ="$2"
OUTDIR="$3"
MODE="${4:-stage14}"

case "$MODE" in
  stage14|full|diag) ;;
  *) echo "Error: invalid mode '$MODE' (expected stage14, full, or diag)" >&2; exit 2 ;;
esac

[[ -f "$TRAIN_NPZ" ]] || { echo "Error: TRAIN_NPZ not found: $TRAIN_NPZ" >&2; exit 1; }
[[ -f "$TEST_NPZ" ]] || { echo "Error: TEST_NPZ not found: $TEST_NPZ" >&2; exit 1; }
[[ -n "$OUTDIR" ]] || { echo "Error: OUTDIR must not be empty" >&2; exit 2; }

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-$(command -v python || command -v python3 || true)}"
[[ -n "$PYTHON" ]] || { echo "Error: python not found in active environment" >&2; exit 1; }

MODEL="${MODEL:-microsoft/wavlm-large}"
MODEL_REVISION="${MODEL_REVISION:-c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c}"
EXTRACT_THREADS="${EXTRACT_THREADS:-3}"
GMM_THREADS="${GMM_THREADS:-2}"

mkdir -p -- "$OUTDIR"
"$PYTHON" "$SCRIPT_DIR/stage14.py" fit "$TRAIN_NPZ" "$OUTDIR/stage14.joblib" --seed 0
"$PYTHON" "$SCRIPT_DIR/stage14.py" predict "$OUTDIR/stage14.joblib" "$TEST_NPZ" "$OUTDIR/stage14.csv"

if [[ "$MODE" == "stage14" ]]; then exit 0; fi

EMB_TRAIN="$OUTDIR/emb-train.npz"
EMB_TEST="$OUTDIR/emb-test.npz"
# Always invoke extraction; mixgop.py handles its own validated checkpoints.
"$PYTHON" "$SCRIPT_DIR/mixgop.py" extract "$TRAIN_NPZ" "$EMB_TRAIN" \
  --model "$MODEL" --revision "$MODEL_REVISION" --layer 24 --threads "$EXTRACT_THREADS"
"$PYTHON" "$SCRIPT_DIR/mixgop.py" extract "$TEST_NPZ" "$EMB_TEST" \
  --model "$MODEL" --revision "$MODEL_REVISION" --layer 24 --threads "$EXTRACT_THREADS"

if [[ "$MODE" == "full" ]]; then
  "$PYTHON" "$SCRIPT_DIR/mixgop_full.py" "$TRAIN_NPZ" "$EMB_TRAIN" "$TEST_NPZ" "$EMB_TEST" \
    "$OUTDIR/full.csv" --threads "$GMM_THREADS"
else
  "$PYTHON" "$SCRIPT_DIR/mixgop.py" fit "$TRAIN_NPZ" "$EMB_TRAIN" "$OUTDIR/diag.joblib" --threads "$GMM_THREADS"
  "$PYTHON" "$SCRIPT_DIR/mixgop.py" predict "$OUTDIR/diag.joblib" "$TEST_NPZ" "$EMB_TEST" "$OUTDIR/diag.csv" --threads "$GMM_THREADS"
fi

COMPARE_ARGS=("$SCRIPT_DIR/stage14_compare.py" "$TEST_NPZ" "$OUTDIR/stage14.csv" "$OUTDIR/$MODE.csv" "$OUTDIR/$MODE-report")
if [[ -n "${FORWARD_SHARDS:-}" ]]; then COMPARE_ARGS+=(--forward-shards "$FORWARD_SHARDS"); fi
"$PYTHON" "${COMPARE_ARGS[@]}"
