#!/usr/bin/env bash
# Full experiment on the A100, resumable: every stage skips work whose output exists.
# Start detached:  setsid nohup bash server/run_all.sh > outputs/logs/run_all.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source server/env.sh
cd "$FP_ROOT"
PY="$PWD/.venv/bin/python"
SEEDS="${SEEDS:-1 2 3}"
mkdir -p outputs/logs outputs/runs
stamp() { echo "$(date '+%F %T') $*" | tee -a outputs/logs/timing.log; }

stamp "start"
if [ ! -f data/rewrite_stats.json ]; then
  stamp "rewrite start"; (cd fp && "$PY" rewrite.py); stamp "rewrite done"
fi
if [ ! -f data/sets/manifest.json ]; then
  (cd fp && "$PY" make_sets.py --seeds $SEEDS)
fi

runs=()
for s in $SEEDS; do
  for c in long short rewrite answer; do runs+=("eqex-$c-s$s:eqex-$c:$s"); done
  for f in data/sets/eqtok-*-s$s.jsonl; do
    n=$(basename "$f" .jsonl); runs+=("$n:$n:$s")
  done
done
for spec in "${runs[@]}"; do
  IFS=: read -r name set seed <<< "$spec"
  [ -f "outputs/runs/$name/train_log.json" ] && continue
  stamp "train $name start"
  (cd fp && "$PY" train.py --set "$set" --seed "$seed" --out "../outputs/runs/$name") > "outputs/logs/train-$name.log" 2>&1
  stamp "train $name done"
done

stamp "eval start"
(cd fp && "$PY" evaluate.py --runs base ../outputs/runs/*/) 2>&1 | tee outputs/logs/eval.log | grep -E "acc=|Error|error" || true
stamp "eval done"
(cd fp && "$PY" analyze.py) | tee outputs/logs/analyze.log
stamp "all done"
