#!/usr/bin/env bash
set -euo pipefail
job=$(cd "$(dirname "$0")" && pwd -P)
source "$job/../env.sh"
export MATCH_PROJECT="$project" FP_ROOT="$job" PYTHONPATH="$rt:$PYTHONPATH"
while [[ ! -s "$job/logs/pilot.exit" ]]; do sleep 5; done
[[ "$(cat "$job/logs/pilot.exit")" == 0 ]]
python "$job/check_pilot.py"
exec bash "$job/run.sh"
