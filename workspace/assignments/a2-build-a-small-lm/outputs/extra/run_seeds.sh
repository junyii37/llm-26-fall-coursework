#!/bin/sh
cd /inspire/hdd/project/fdu-llm-26-fall/public/hejunyi/llm-26-fall/workspace/assignments/a2-build-a-small-lm
for s in 1 2; do for c in baseline post dedup; do
  .venv/bin/python run.py train --config outputs/extra/cpu-seed$s.json --condition $c --out outputs/extra/seed$s/$c
done; done
echo SEEDSDONE
