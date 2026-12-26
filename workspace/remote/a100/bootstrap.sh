#!/usr/bin/env bash
set -euo pipefail
umask 077
export PATH="/inspire/hdd/project/fdu-llm-26-fall/public/junyii37/.bin:/root/.local/bin:$PATH"
export UV_CACHE_DIR=/home/junyii37/.cache/uv
export HF_HOME=/home/junyii37/.cache/huggingface
export UV_PYTHON_INSTALL_DIR=/inspire/hdd/project/fdu-llm-26-fall/public/junyii37/.python
TASK_ROOT=/inspire/hdd/project/fdu-llm-26-fall/public/junyii37/llm-26-fall
mkdir -p "$UV_CACHE_DIR" "$HF_HOME"
uv python install 3.11
cd "$TASK_ROOT"
uv sync --locked --python 3.11 --extra tokenization --extra multimodal
cd "$TASK_ROOT/workspace/assignments/a2-build-a-small-lm"
uv sync --locked --python 3.11
cd "$TASK_ROOT"
python3 - <<'PY'
import json
from pathlib import Path
root = Path('/inspire/hdd/project/fdu-llm-26-fall/public/junyii37/llm-26-fall')
for folder in (root, root / 'workspace/assignments/a2-build-a-small-lm'):
    p = folder / '.vscode/settings.json'
    p.parent.mkdir(exist_ok=True)
    settings = json.loads(p.read_text()) if p.exists() else {}
    settings['python.defaultInterpreterPath'] = '${workspaceFolder}/.venv/bin/python'
    settings['python.terminal.activateEnvironment'] = True
    p.write_text(json.dumps(settings, indent=2) + '\n')
bashrc = Path('/root/.bashrc')
line = '[ -f /inspire/hdd/project/fdu-llm-26-fall/public/junyii37/llm-26-fall/workspace/remote/a100/env.sh ] && . /inspire/hdd/project/fdu-llm-26-fall/public/junyii37/llm-26-fall/workspace/remote/a100/env.sh'
s = bashrc.read_text()
if line not in s:
    bashrc.write_text(s.rstrip() + '\n\n# FDU A100 course environment\n' + line + '\n')
PY
uv run --no-sync python -m ipykernel install --user --name fdu-a100-80g --display-name 'FDU A100 (Python 3.11)'
printf '\nEnvironment ready. Open %s in VS Code.\n' "$TASK_ROOT"
