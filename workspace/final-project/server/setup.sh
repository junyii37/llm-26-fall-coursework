#!/usr/bin/env bash
# One-time setup on a fresh GPU server.
# VLLM_SPEC can pin a vLLM build that matches the driver, e.g. VLLM_SPEC="vllm==0.11.0".
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$FP_ROOT"
mkdir -p outputs/logs "$HF_HOME"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee outputs/logs/gpu.txt
df -h "$FP_ROOT" | tee -a outputs/logs/gpu.txt

command -v uv >/dev/null || python3 -m pip install --user -q uv
[ -x .venv/bin/python ] || uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python "${VLLM_SPEC:-vllm}" peft "math-verify[antlr4_13_2]" pyarrow matplotlib
uv pip freeze --python .venv/bin/python > outputs/logs/pip-freeze.txt

.venv/bin/python - <<'PY'
import torch, transformers, peft, vllm
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("transformers", transformers.__version__, "peft", peft.__version__, "vllm", vllm.__version__)
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
print("matmul ok", float((x @ x).float().abs().mean()))
PY

.venv/bin/python - <<'PY'
import os
from huggingface_hub import snapshot_download
for m in [os.environ.get("FP_STUDENT", "Qwen/Qwen3-0.6B-Base"), os.environ.get("FP_REWRITER", "Qwen/Qwen3-8B")]:
    print(m, snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"]))
PY
echo "setup done"
