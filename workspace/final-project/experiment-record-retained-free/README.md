# Free-length rewrite on the retained questions

This directory supplements the [original evidence](../experiment-record-2026-12-05/README.md). The [paper](../final-report/final-report-Junyi-He.pdf) and submission ZIP include both studies. See the [analysis](analysis.md) for the estimates and their interpretation and the [protocol](../gpu-plan.md) for the GPU commands.

## Contents

- [Portable evidence](retained-free-evidence.tar.gz) contains 149 files. The root holds the training manifest and results. Each of three run directories contains a sanitized software and model record, all 254 optimizer steps, an adapter SHA-256 digest and 23 prediction shards with individual timing records. Each JSONL row stores the problem ID, reference answer, generated text, token count, finish flag and grade at the generation limit. The reference problem text is in the repository's [data directory](../data/).
- [Results](results.json) is a byte copy of the exported summary for both splits and both scoring limits. [Paired analysis](paired-analysis.json) adds per-seed counts, training diagnostics, duplicate groups, paired outcomes and the joint change in gaps. In the transition tables the first character denotes the left model and the second denotes the right model. C means correct, W means finished without credit and T means unfinished or over the scoring limit. Differences are right minus left.
- [Audit](audit.py) reads both evidence archives and the original data, reconstructs the ordered training set and every shuffled batch's response-token total, and checks the training options against the two earlier retained arms. It regrades predictions from text using the original offline grader. It checks the four contrasts against the exported estimates, including intervals, and recomputes the completion decomposition and the change in gaps.
- The training code, runner and generation implementation are preserved in [fp/train.py](../fp/train.py), [server/retained_free.py](../server/retained_free.py), [server/run_retained_free.sh](../server/run_retained_free.sh) and [server/rocm_dec03](../server/rocm_dec03/). The experiment uses the code at revision `f4d1f494292500f44534ca358ac99dbd6cc07312`.
- [Masked review](analysis.md#masked-review-of-completed-responses) describes the sampling and error categories for Table 5. [Review labels](review-labels.csv) store one check per response and [the summary](review-summary.json) maps case IDs to archived predictions. [Review code](review.py) checks each text hash and recomputes the sensitivity estimates in Table 6.

## CPU verification

Use a project checkout or the extracted ZIP. No model, GPU, external data or access to the training host is needed. From `workspace/final-project/` or the extracted root, install the audit dependencies once while connected. For example, use Python 3.12 and uv.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy==2.3.5 math-verify==0.9.0 pytest
.venv/bin/python -m pytest -q tests
.venv/bin/python experiment-record-2026-12-05/audit.py --regrade
.venv/bin/python experiment-record-retained-free/audit.py
.venv/bin/python experiment-record-retained-free/review.py
```

The last four commands work offline once the packages are installed. The first audit covers all original predictions and both sets of rewrites. The second covers the new predictions plus all four reference groups used in the gap calculation. Running the retained `audit.py` with `--write` regenerates the paired analysis. Its default mode only checks the saved files. The final command rebuilds the masked sample and seed analysis. Pass `--masked` to `review.py` to read the original problem and responses, or `--json` to print the decoded summary. A matching adapter digest records the identity of weights verified on the training host. The weights themselves are excluded, so this CPU audit cannot rerun inference or verify the model's internal computations.

## Run record

One external AMD Instinct MI308X (192 GiB) ran seeds 1–3 sequentially in a persistent tmux session. No course GPU was used. The Qwen3-0.6B-Base snapshot was `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. The environment used PyTorch 2.6.0 with ROCm 6.4.1, Transformers 4.57.6, PEFT 0.17.0, NumPy 1.24.4 and Math-Verify 0.9.0. The offline NumPy 2.3.5 calculation reproduced all reported paired intervals. The GPU implementation and evaluation rules were unchanged.

The [smoke check](smoke-check.json) used 32 examples and one optimizer step. Loss was 0.4902 and the saved adapter generated two development responses. Both reached the 128-token smoke limit and were graded as truncated. Smoke training and generation took an additional 19.51 seconds and are excluded from formal totals.

| Seed | First 20 steps, mean loss | Last 20 steps, mean loss | Final loss | Train (s) | Dev generation (s) | Test generation (s) | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2524 | 0.1451 | 0.1480 | 430.94 | 1,376.87 | 9,528.28 | 3.149 |
| 2 | 0.2644 | 0.1405 | 0.1290 | 427.57 | 2,445.27 | 9,586.68 | 3.461 |
| 3 | 0.2525 | 0.1452 | 0.1531 | 427.41 | 3,512.93 | 12,967.12 | 4.697 |

Formal training took 0.3572 GPU-hours. Development and test generation took 2.0375 and 8.9117 GPU-hours, respectively, for a total of 11.3064. The process ran from December 18, 2026 at 23:43:25 to December 19 at 11:11:22 (UTC+8), or 11 h 27 min 57 s including startup, scoring and reporting. The timed total counts training and batch generation only. The earlier archive recorded 192.5926 GPU-hours. Together they account for about 203.90 GPU-hours. Monetary cost was unavailable.

All 762 losses and gradient norms were finite. Each adapter file was nonempty, its SHA-256 matched the saved signature after evaluation, and the three signatures were distinct. The [device samples](telemetry.csv) record utilization, VRAM usage and file counts approximately every four minutes. The highest observed device usage was 183.89 GiB, including memory reserved by the runtime. PyTorch's peak allocated memory during training was 46.45 GB per run. Device observations are samples, so brief peaks can be missed. The third run spent longer in generation, with 14 batches over 1,000 seconds compared with nine and ten in the first two runs. No job was restarted or skipped.

## Integrity and transfer

The training input SHA-256 is `bcf6f70ea36a0f9bbd8332a47ecbad2b1e4efd4dc81a328a7a565b37050ea5f6`. The new evidence archive SHA-256 is `04629d66b4a6430c97bd2185e867acc405b8f5ebc5a44d1baa54f5f387ef3599`. The [original evidence](../experiment-record-2026-12-05/report-evidence.tar.gz) supplies both the raw rewrites and the ordered matched IDs. The retained training JSONL can be reconstructed from those inputs using the CPU preparation command in the protocol.

The new archive includes 21 development and 48 test prediction files with a timing file for each. Each seed has 200 development and 500 test IDs with their reference answers in source order. The only path fields in the training logs were reduced to the model and run basenames during export. The smoke check and device samples are separate from the archive. Model and adapter weights, caches, runtime directories and raw shell output remain outside the repository.
