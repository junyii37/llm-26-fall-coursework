#!/usr/bin/env bash
# Mac -> server: copy code and prepared data to /root/fp (never touches outputs/ there).
set -euo pipefail
cd "$(dirname "$0")/.."
HOST="${HOST:-fdu-a100-80g}"
tar -czf - --exclude '__pycache__' --exclude '.DS_Store' fp server data/raw data/problems.jsonl \
  data/test.jsonl data/prepare_stats.json | ssh "$HOST" 'mkdir -p /root/fp && tar -xzf - -C /root/fp && ls /root/fp'
