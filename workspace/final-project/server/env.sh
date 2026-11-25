# Source in Bash from a Git checkout or a copy deployed to the school server.
export FP_ROOT="${FP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HF_HOME="${HF_HOME:-$HOME/hf-cache}"
export PATH="$HOME/.local/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export VLLM_LOGGING_LEVEL=WARNING
