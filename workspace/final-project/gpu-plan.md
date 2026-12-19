# Free-length rewrites on the same 4,051 training records

**Completed on December 19, 2026.** Preparation, smoke test, three training runs, evaluation, export and CPU regrading passed. All 2,100 predictions and 69 timing records were verified. See the [record](experiment-record-retained-free/README.md) and [analysis](experiment-record-retained-free/analysis.md). This is an exploratory follow-up designed after the primary test results. Keep the original scores and evaluation rules fixed.

## Comparison and interpretation

In the primary comparison, public short led the free rewrite by 5.40 percentage points. On the retained records, public short led the length-matched rewrite by 2.33 points. The decrease was 3.07 points with a paired 95% interval of −0.33 to 6.47. Matching the lengths also changed the prompt and the set of questions. The added comparison uses the original rewrites on the retained subset.

| Name in results | Supervision | Training records | Response tokens per epoch | Status |
|---|---|---:|---:|---|
| full | Free-length rewrite | 5,180 | 1,469,392 | Archived, 44.93% |
| public | Public short solution | 4,051 | 1,756,667 | Archived, 50.07% |
| matched | Length-matched rewrite | 4,051 | 1,751,144 | Archived, 47.73% |
| free | Free-length rewrite, retained IDs | 4,051 | 1,105,594 | Verified, 44.73% |

The primary contrast is `matched_minus_free` on MATH-500 at 3,072 tokens. The question set, ordering and optimizer step count are identical. A difference can reflect the rewrite instructions, number of supervised tokens and choice of steps. It cannot be assigned to length alone. Also report `public_minus_free` on the same records and `free_minus_full` to describe the joint effect of filtering and reducing training exposure. `public_minus_matched` must reproduce the archival result before interpretation. Report all seeds regardless of direction.

## Observed results

At 3,072 tokens, free scored 42.6%, 45.8% and 45.8% across seeds. Matched exceeded free by 3.00 points [0.27, 5.73]. Public exceeded free by 5.33 points [2.53, 8.07]. Free differed from full by −0.20 points [−2.33, 2.00]. Public exceeded matched by 2.33 points [−0.27, 4.93], reproducing the archived result. Intervals are paired 95% question bootstrap intervals. The formal run used 11.31 timed GPU-hours on one MI308X. The commands below preserve the original reproduction protocol.

## Inputs and hardware

Run from the private repository on the company server. Use one assigned AMD Instinct MI308X (192 GiB), the earlier ROCm environment and the local Qwen3-0.6B-Base snapshot. The default command uses one GPU sequentially. Earlier records put three comparable runs at roughly 18 GPU-hours including generation. This is a planning estimate based on half of the six-arm follow-up evaluation (35.43 GPU-hours) plus training, not a reservation or a measured time for this experiment. The one-step smoke test is a smaller fallback.

The runner looks for the earlier `.final-project-runtime/dec03` next to the repository. It uses `packages/` and `models/Qwen3-0.6B-Base/` under that directory. For a different layout, set `FP_RUNTIME` and/or `FP_STUDENT` to absolute paths. `PYTHON` can select the Python executable. Use the scheduler's GPU visibility or set `HIP_VISIBLE_DEVICES` to an assigned device. The runner never downloads weights. Match the software and base model revision in the [experiment record](final-report/experiment-record.md). Use a fresh `FP_FREE_ROOT` if the environment or snapshot has changed.

## Run sequence

In a repository checkout, update the working copy and enter the project directory. From the extracted submission root, start with the first Bash command.

```bash
git pull --ff-only origin main
cd workspace/final-project
bash server/run_retained_free.sh prepare
bash server/run_retained_free.sh smoke
bash server/run_retained_free.sh run
```

1. **Prepare on CPU.** Verify input SHA-256 values and the original frozen cap. Join the archived matched rows to the first-round rewrites by ID, checking the order, prompt and length constraint. The result is `data/sets/free-retained.jsonl` under the output directory. Expected SHA-256 is `bcf6f70ea36a0f9bbd8332a47ecbad2b1e4efd4dc81a328a7a565b37050ea5f6`. No new rewrite generation, retokenization-based selection, data download or resplitting is needed.
2. **Smoke on GPU.** Run one optimizer step on 32 records and load the adapter for two development generations with a 128-token cap. Check completion of the pipeline and finite loss. A truncated smoke response is acceptable. All smoke files are isolated under `smoke/`.
3. **Train and evaluate on GPU.** Run seeds 1, 2, 3 with the original `fp/train.py` defaults. Each seed uses two epochs, 254 optimizer steps and 2,211,188 supervised response tokens. Each seed generates 200 development and 500 test responses greedily to 8,192 tokens, in batches of 32, with the same ROCm cache and stopping rules. No score-based tuning or early selection.
4. **Resume and summarize.** Repeat the same command after an interruption. Completed adapters and batches are validated on reuse. The full command automatically runs the report. To divide work across assigned jobs, use `bash server/run_retained_free.sh run --seed 1` and the equivalent commands for 2 and 3, one seed per job with the same shared output directory. Then run `bash server/run_retained_free.sh report` once.

## Acceptance and return files

The default directory is `outputs/retained-free/`. A complete study has three train logs and 69 evaluation shards covering 2,100 distinct seed/split/ID combinations. The reporter verifies the IDs, reference answers, saved grades and archived public and matched scores. It recomputes greedy scores at 3,072 and 8,192, reports truncation, wrong and malformed rates, and resamples questions 10,000 times with seeds kept together (NumPy seed 20261203). The paired intervals condition on the trained seeds.

Preserve `manifest.json`, `results.json`, each `runs/free-s*/environment.json`, `train_log.json`, `adapter.sha256` and the `eval/` trees including timing files. Keep model files on the server. The following creates a portable evidence archive after successful reporting, without adapters, caches, or smoke records:

```bash
bash server/run_retained_free.sh export
```

The [validated evidence](experiment-record-retained-free/retained-free-evidence.tar.gz) and [paired analysis](experiment-record-retained-free/paired-analysis.json) are available offline. The [paper](final-report/final-report-Junyi-He.pdf) and submission ZIP include this control. The [experiment record](final-report/experiment-record.md) accounts for the additional GPU time and documents AI assistance.
