set -eu
rt=/home/tione/notebook/private/junyiihe/afdu/.final-project-runtime/dec03
project=/home/tione/notebook/private/junyiihe/afdu/llm-26-fall-coursework/workspace/final-project
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HOME="$rt/cache/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$rt/cache" TMPDIR="$rt/tmp" TORCH_HOME="$rt/cache/torch" TRITON_CACHE_DIR="$rt/cache/triton" TORCHINDUCTOR_CACHE_DIR="$rt/cache/inductor" MIOPEN_USER_DB_PATH="$rt/cache/miopen" MIOPEN_CUSTOM_CACHE_DIR="$rt/cache/miopen-kernels" PYTHONPYCACHEPREFIX="$rt/cache/pyc" MPLCONFIGDIR="$rt/cache/mpl"
export PYTHONPATH="$rt/packages:$project/fp" FP_STUDENT="$rt/models/Qwen3-0.6B-Base" FP_REWRITER="$rt/models/Qwen3-8B" TOKENIZERS_PARALLELISM=false
cd "$rt"
