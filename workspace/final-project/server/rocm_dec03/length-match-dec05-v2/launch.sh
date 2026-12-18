#!/usr/bin/env bash
set -euo pipefail
job=$(cd "$(dirname "$0")" && pwd -P)
source "$job/../env.sh"
export MATCH_PROJECT="$project" FP_ROOT="$job"
mkdir -p "$job/logs"
bash "$job/workers.sh" pilot
python "$job/check_pilot.py"
exec bash "$job/run.sh"
