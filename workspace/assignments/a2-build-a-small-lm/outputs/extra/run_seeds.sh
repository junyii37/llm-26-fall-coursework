#!/bin/sh
cd "$(dirname "$0")/../.." || exit 1
for s in 1 2; do for c in baseline post dedup; do
  .venv/bin/python run.py train --config outputs/extra/cpu-seed$s.json --condition $c --out outputs/extra/seed$s/$c
done; done
echo SEEDSDONE
