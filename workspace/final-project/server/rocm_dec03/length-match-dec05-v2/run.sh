#!/usr/bin/env bash
set -euo pipefail
job=$(cd "$(dirname "$0")" && pwd -P)
source "$job/../env.sh"
export MATCH_PROJECT="$project" FP_ROOT="$job" PYTHONPATH="$rt:$PYTHONPATH" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec 7>"$job/controller.lock"
flock -n 7
trap 'rc=$?; echo "$rc" > "$job/logs/formal.exit"' EXIT
for stage in formal publish train evaluate report; do
  echo "$(date -Is) $stage"
  case "$stage" in
    publish|report) python "$job/study.py" "$stage" ;;
    *) bash "$job/workers.sh" "$stage" ;;
  esac
done
