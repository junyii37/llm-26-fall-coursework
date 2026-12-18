# Source from Bash. Respect the scheduler's device selection.
set -eu
code=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
project=$(cd "$code/../.." && pwd -P)
default_rt="$(cd "$project/../../.." && pwd -P)/.final-project-runtime/dec03"
if [[ -z "${FP_RUNTIME:-}" && ! -d "$default_rt" ]]; then
  default_rt="$project/outputs/rocm-runtime"
fi
rt="${FP_RUNTIME:-$default_rt}"
mkdir -p "$rt/tmp" "$rt/cache"
rt=$(cd "$rt" && pwd -P)
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HOME="$rt/cache/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$rt/cache" TMPDIR="$rt/tmp"
export TORCH_HOME="$rt/cache/torch" TRITON_CACHE_DIR="$rt/cache/triton" TORCHINDUCTOR_CACHE_DIR="$rt/cache/inductor"
export MIOPEN_USER_DB_PATH="$rt/cache/miopen" MIOPEN_CUSTOM_CACHE_DIR="$rt/cache/miopen-kernels"
export MPLCONFIGDIR="$rt/cache/mpl" TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$project/fp:$code:$rt/packages${PYTHONPATH:+:$PYTHONPATH}"
export FP_STUDENT="${FP_STUDENT:-$rt/models/Qwen3-0.6B-Base}"
export FP_REWRITER="${FP_REWRITER:-$rt/models/Qwen3-8B}"
