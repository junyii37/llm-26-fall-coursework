#!/usr/bin/env bash
# Optional replay of the original 18 adapters after parallel.sh, on one assigned ROCm GPU.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export FP_ROOT="$project" FP_BATCH_SIZE=32
cd "$code"
[[ -f "$FP_STUDENT/config.json" ]] || { echo "Missing student snapshot" >&2; exit 1; }
python gpu.py evaluate --runs base --splits dev
python assay_fast.py worker dev
python assay.py freeze
python assay_fast.py worker test
python assay.py collect
python "$project/fp/analyze.py"
