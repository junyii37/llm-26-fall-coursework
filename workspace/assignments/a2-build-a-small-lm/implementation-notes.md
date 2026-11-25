# A2 implementation status

Implementation and lightweight checks completed on October 12, 2026
(Asia/Shanghai). Full experiments are deferred until the server is connected.

## Implemented modules

- `a2/model.py`: explicit scaled attention, causal multihead attention, pre/post
  normalization blocks, learned positions, and tied raw-logit readout.
- `a2/train.py`: contiguous shifted batches, mean cross-entropy, global clipping,
  the specified schedule, and full-state checkpoints. Checkpoints record format
  and PyTorch versions, configuration, device type, completed updates, AdamW
  state, and Python/torch/sampler/active-accelerator RNG state. Incompatible
  metadata is rejected before loading model or optimizer state.
- `a2/generate.py`: stable token-ID tie breaking, crossing-token-inclusive top-p,
  CPU-generator sampling, context cropping, EOS handling, and mode restoration.
- `a2/data_policy.py`: NFC/newline/outer-whitespace normalization, smallest-ID
  representatives, sorted retained records, and deterministic removal audit.

Submitted modules import only the standard library and PyTorch. Supplied data,
constructors, drivers, configurations, dependency files, and report template
are unchanged.

## Verified locally

The host has 8 GiB RAM. Checks reused the existing course environment with
Python 3.11.16 and PyTorch 2.14.0; no assignment environment was installed.
PyTorch intra-op/inter-op threads and OMP/MKL threads were limited to one.

- All 6 public examples and 36 additional local test cases passed.
- The test invocation took 7.43 seconds after importing the runtime. Main-process
  peak RSS was 208.0 MiB, measured by macOS `getrusage`; this does not describe
  total simultaneous memory use including the fresh child process.
- Checks covered an independent attention reference, head/token order, causal
  prefix and input-gradient invariance for both norm variants, shifted batches,
  schedule boundaries, gradient clearing/clipping, and one optimizer update.
- A tiny two-update checkpoint plus two further updates was restored in a fresh
  process. The subsequent RNG draws, losses, and final parameters matched exactly.
  This is a small contract check, not the required 100-update restart experiment.
- Sampling/generation edge cases and invalid/Unicode/order-sensitive data cases
  passed. Supplied training data yielded 2,048 retained and 768 removed records
  from 2,816 records, without tokenization or model training.
- Copying only the five `a2/` Python files into a temporary directory allowed
  independent imports and a tiny forward pass without `support.py` or local data.

Reproduce the lightweight tests from this assignment directory:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --no-project --python ../../../.venv/bin/python python -c 'import torch, pytest; torch.set_num_threads(1); torch.set_num_interop_threads(1); raise SystemExit(pytest.main(["-q", "tests/test_public.py", "tests/test_local_contract.py", "-p", "no:cacheprovider"]))'
```

`tests/test_local_contract.py` and this note are private working aids and are
excluded by the supplied submission packager.

## Remaining server work

1. Install the supplied locked environment and rerun the small checks.
2. Run the supplied smoke suite, then the required CPU suite and plots.
3. Review the development comparisons before finalization.
4. Run finalization and validate `results.json`; complete the report with actual
   measurements and AI-use disclosure, then use the official packager.

No smoke suite, required training suite, 100-update restart check, or final-split
evaluation has been run. No measured `results.json` or submission ZIP exists.
CUDA/MPS RNG branches are implemented but have not been exercised locally.
