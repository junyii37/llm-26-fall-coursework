#!/usr/bin/env bash
# No arguments runs the full, resumable, one-GPU experiment after the CPU checks.
set -euo pipefail
source "$(dirname "$0")/rocm_dec03/env.sh"
export FP_BATCH_SIZE=32 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if [[ $# == 0 ]]; then set -- run; fi
exec "${PYTHON:-python3}" "$project/server/retained_free.py" "$@"
