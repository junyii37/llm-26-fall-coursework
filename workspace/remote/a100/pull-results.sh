#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TASK_DEST="$SCRIPT_DIR/downloads/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$TASK_DEST"
ssh fdu-a100-80g 'python3 -' <<'PY' | tar -xzf - -C "$TASK_DEST"
import hashlib
import io
import json
import os
from pathlib import Path
import sys, tarfile
root = Path('/inspire/hdd/project/fdu-llm-26-fall/public/junyii37/llm-26-fall/workspace/assignments')
skip = {'.venv', '__pycache__', '.pytest_cache', '.mypy_cache'}
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
files = []
for directory, dirs, names in os.walk(root):
    dirs[:] = [name for name in dirs if name not in skip]
    for name in names:
        p = Path(directory) / name
        if p.is_file() and not p.is_symlink():
            files.append(p)
files.sort()
manifest = {str(p.relative_to(root)): digest(p) for p in files}
with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as tar:
    for p in files:
        tar.add(p, arcname=str(p.relative_to(root)), recursive=False)
    payload = json.dumps(manifest, indent=2).encode()
    item = tarfile.TarInfo('.sha256.json')
    item.size, item.mode = len(payload), 0o600
    tar.addfile(item, io.BytesIO(payload))
PY
python3 - "$TASK_DEST" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
manifest = json.loads((root / '.sha256.json').read_text())
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
for rel, expected in manifest.items():
    path = root / rel
    if not path.is_file() or digest(path) != expected:
        raise SystemExit(f'Checksum mismatch: {rel}')
print(f'Backed up and SHA-256 verified {len(manifest)} files to {root}')
PY
