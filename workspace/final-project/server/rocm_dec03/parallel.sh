set -euo pipefail
source "$(dirname "$0")/env.sh"
export FP_ROOT="$project" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 FP_BATCH_SIZE=32
pids=()
workers() {
 local mode="$1" rc=0
 pids=()
 for gpu in {0..7}; do
  (
   if [[ "$gpu" == 0 && "$mode" == rewrite ]]; then
     until [[ -s logs/smoke.exit ]]; do sleep 4; done
     [[ $(cat logs/smoke.exit) == 0 ]]
   fi
   if [[ "$gpu" == 1 && "$mode" == rewrite ]]; then
     until [[ -s logs/baseline.exit ]]; do sleep 4; done
     [[ $(cat logs/baseline.exit) == 0 ]]
   fi
   export HIP_VISIBLE_DEVICES="$gpu"
   python parallel.py "$mode"
  ) >> "logs/parallel-$mode-$gpu.log" 2>&1 &
  pids+=("$!")
 done
 for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
 return "$rc"
}
until [[ -s smoke/data/rewrite_stats.json ]]; do
 if [[ -s logs/smoke.exit ]]; then exit 1; fi
 sleep 4
done
python -c 'import json; assert json.load(open("smoke/data/rewrite_stats.json"))["accepted"] > 0'
echo "Parallel rewrite started $(date -Is)"
workers rewrite
python parallel.py publish
echo "Formal SFT started $(date -Is)"
workers train
echo "Formal SFT complete $(date -Is)"
