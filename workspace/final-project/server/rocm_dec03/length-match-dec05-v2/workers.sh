#!/usr/bin/env bash
set -eu
job=$(cd "$(dirname "$0")" && pwd -P)
source "$job/../env.sh"
export MATCH_PROJECT="$project" FP_ROOT="$job" PYTHONPATH="$rt:$PYTHONPATH" FP_BATCH_SIZE=32 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mode=$1
pids=()
for gpu in {0..7}; do
  if [[ "$mode" = pilot || "$mode" = formal ]]; then
    cmd=(python "$job/rewrite_matched.py" "$mode" "$gpu" 8)
  else
    cmd=(python "$job/study.py" "$mode" "$gpu")
  fi
  HIP_VISIBLE_DEVICES=$gpu "${cmd[@]}" >> "$job/logs/$mode-$gpu.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
