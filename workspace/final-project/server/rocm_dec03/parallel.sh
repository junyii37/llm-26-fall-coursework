#!/usr/bin/env bash
# Original 18 runs. Use only in a fresh checkout with the two model snapshots.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export FP_ROOT="$project" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 FP_BATCH_SIZE=32
cd "$code"
mkdir -p logs
for model in "$FP_STUDENT" "$FP_REWRITER"; do
  [[ -f "$model/config.json" ]] || { echo "Missing model in $model" >&2; exit 1; }
done
workers() {
  local mode="$1" gpu pid rc=0
  local -a pids=()
  for gpu in {0..7}; do
    HIP_VISIBLE_DEVICES="$gpu" python parallel.py "$mode" >>"logs/parallel-$mode-$gpu.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
  return "$rc"
}
workers rewrite
python parallel.py publish
workers train
