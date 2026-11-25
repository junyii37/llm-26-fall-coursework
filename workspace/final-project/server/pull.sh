#!/usr/bin/env bash
# Server -> Mac: copy /root/fp/outputs and generated data into a timestamped folder,
# then check SHA-256 of every file. Run before stopping the instance.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST="${HOST:-fdu-a100-80g}"
DEST="results/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$DEST"
ssh "$HOST" 'cd /root/fp && find outputs data -type f ! -path "data/raw/*" -print0 | xargs -0 sha256sum > /root/fp/.sha256 && tar -czf - --exclude data/raw .sha256 outputs data' | tar -xzf - -C "$DEST"
(cd "$DEST" && shasum -a 256 -c --quiet .sha256) && echo "pulled and verified $(wc -l < "$DEST/.sha256") files -> $DEST"
