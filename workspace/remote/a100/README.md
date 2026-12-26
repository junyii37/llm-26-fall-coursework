# FDU A100 workspace

This public copy uses `junyii37` in example paths. Set the path segments in the scripts to your own storage account before running them.

The course snapshot is on project storage at
`/inspire/hdd/project/fdu-llm-26-fall/public/junyii37/llm-26-fall`. Open that
folder in VS Code Remote SSH using the
`fdu-a100-80g` host. Its Python interpreter is `.venv/bin/python`. Assignment
A2 also has an independent environment at
`workspace/assignments/a2-build-a-small-lm/.venv/bin/python`.

The project storage persists when this Notebook stops. No personal global
storage quota is currently allocated. The `junyii37` subdirectory has mode
`700`, but this is still project shared storage and should not be treated as a
private personal storage allocation. Keep the Mac repository as the source
copy and pull any new experiment results before stopping the instance.

## Shell and environments

```bash
source /inspire/hdd/project/fdu-llm-26-fall/public/junyii37/llm-26-fall/workspace/remote/a100/env.sh
cd "$FDU_LLM_ROOT"
uv run --no-sync python workspace/remote/a100/verify-env.py
cd workspace/assignments/a2-build-a-small-lm
uv run --no-sync python ../../remote/a100/verify-env.py
```

The A2 course driver uses CPU settings for its required reference run. The
`verify-env.py` command checks only the installed environment and a small
CUDA matrix multiplication. Run A2 experiments separately when ready. For
notebook work, select the **FDU A100** kernel.

## Transfer

On the Mac, run these commands from the local repository:

```bash
python3 workspace/remote/a100/sync-to-a100.py
bash workspace/remote/a100/pull-results.sh
```

The upload script permits only selected source files and preserves changed
remote files by stopping on conflicts. The pull script saves an isolated,
timestamped copy of all private assignment files and checks their SHA-256
hashes; it does not overwrite the Mac originals. Run it before stopping the
server.
