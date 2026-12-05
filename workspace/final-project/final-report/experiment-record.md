# Experiment record · Junyi He · CS40008.01

**Question.** How should Qwen3-0.6B-Base spend a fixed budget of supervised math-solution tokens? The primary experiment compared two public teachers, verified rewrites of the long teacher, and answer-only training. A follow-up retrained the public-short and length-matched rewrite arms on identical retained questions. The report distinguishes the planned comparison from the follow-up designed after the first test results.

## Evidence and versions

The submission ZIP contains the report and editable source under `final-report/`, research code under `fp/` and `server/rocm_dec03/`, prepared input data under `data/`, and the offline evidence archive, run-level CSV, figures and analysis under `experiment-record-2026-12-05/`. These experiment materials correspond to project snapshot `3f37f05cdbe932eddc19de7f9b9701e90fa7af0a`. The report uses the [official ACL style](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409).

| Component | Version or recorded choice |
|---|---|
| Student / free-length and matched rewriter | Qwen/Qwen3-0.6B-Base, model metadata revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`; Qwen/Qwen3-8B, `b968826d9c46dd6066d109eabc6255188de91218` |
| Paired training data | UWNSL/MATH_training_split_long_cot and UWNSL/MATH_training_split_short_cot; 5,383 paired questions, three removed, split seed 0, 200 development, 5,180 pool |
| Test data | HuggingFaceH4/MATH-500, all 500 questions. Preparation checks for identical problem text across test and the training/development corpus. |
| Input checksums (SHA-256) | `problems.jsonl`: `ee5e7b1755c061b526538cbc0ada5f9a962c57253c6c63b133c4edf9ef60bc32`; `test.jsonl`: `cd8dcd9e49d089ef1b7a654823c6976338fcfb44d4a2d9c9afb53b8437e29876` |
| Software | PyTorch 2.6.0+rocm6.4.1.lw.gita36323ae, Transformers 4.57.6, PEFT 0.17.0, Math-Verify 0.9.0. BF16, SDPA, per-worker greedy evaluation. |
| Training | Two epochs, response-only loss including EOS, 32 examples per optimizer batch, 8,192 padded tokens per microbatch, LoRA rank 32/alpha 64/dropout 0.05, attention and MLP projections, AdamW, LR 0.0002, 3% linear warmup and cosine decay. Seeds 1, 2, 3. |
| Scoring | The final box on a completed response is checked against the reference. Primary test cap 3,072, sensitivity cap 8,192. An EOS or configured new-problem marker terminates generation. Paired bootstrap resamples questions with all seeds held together. |

## Runs and decisions

1. **November baseline.** On an 8 GiB Mac, compare the original and published prompts on the same 16 development questions (seed 20261125). The 512-token cap hid some correct answers. Its effect varied by prompt. Keep one prompt fixed and choose the formal common cap on held-out development data.
2. **December primary experiment.** The rewriter in `fp/rewrite.py` first decodes greedily and retries failures up to twice with sampling. All 5,180 rewrites passed. `fp/make_sets.py --seeds 1 2 3` defines the two budget controls. For each dataset–seed assignment, `fp/train.py --set DATASET --seed SEED --out RUN_DIRECTORY` uses the recorded defaults. Eighteen new adapters and the untuned base supply the main comparison. ROCm orchestration and scoring code are archived under `server/rocm_dec03/`.
3. **Follow-up.** For targets equal to the public short token count, require a completed, answer-verified rewrite within ±15% and shorter than its long source. The revised length feedback passed 14/16 pilot items, following 1/16 under the first version. Five total attempts were allowed. Keep 4,051 question pairs, drop the other 1,129 from both arms, and train six fresh adapters. The final prompt and check are in `server/rocm_dec03/length-match-dec05-v2/rewrite_matched.py`; `study.py` contains dataset publication, SFT invocation, evaluation and paired analysis.
4. **Error review.** Check test ID order, reference answers, both caps and every seed. Select three consistently discordant questions in each direction by a deterministic hash and inspect the saved outputs. Compare repetition among completed and capped long responses. All selection IDs, per-run counts and target-length statistics are in `error_audit.json`.

## Compute accounting

External company research notebook, AMD Instinct MI308X (192 GiB per device). Jobs used one device per worker, up to eight workers concurrently. No course-pool GPU allocation was used for the formal runs. Currency cost and the complete provider billing record were unavailable.

| Timed operation | GPU-hours summed across workers |
|---|---:|
| Initial full-pool rewrites | 17.09 |
| Main baseline generation batches | 1.15 |
| Main development and test generation batches | 27.16 + 68.80 |
| Two length-control pilots | 0.16 + 0.12 |
| Formal length-matched rewrites | 37.25 |
| Follow-up development and test generation batches | 35.43 |
| All 24 completed SFT runs | 5.43 |
| **Accounted subtotal** | **192.59** |

[Per-batch generation timings](generation-timings.csv) give the phase, source log, line number and elapsed seconds for each counted batch. The [first length-control pilot script](../server/rocm_dec03/length-match-dec05/rewrite_matched.py) preserves the initial prompt. Generation time sums single-device worker entries labeled `last batch`, including logged retry batches. Training time sums `wall_seconds` for completed single-device adapters. Maximum recorded training allocation was 47.31 GB. Untimed interrupted work, cache tests, loading, idle reservations and Mac work are outside the subtotal. The original six-GPU-hour proposal was an estimate. Autoregressive generation, especially long evaluations, dominated measured compute.

## Offline check

From the root of the extracted submission ZIP, run:

```bash
record=experiment-record-2026-12-05
work=$(mktemp -d)
tar -xzf "$record/report-evidence.tar.gz" -C "$work"
python3 "$record/analyze_errors.py" "$work" data "$work/recomputed.json"
cmp "$record/error_audit.json" "$work/recomputed.json"
```

The primary and follow-up comparison JSON files provide the confidence intervals and all seed results. The supplementary README maps question IDs to the raw text and provides instructions for examining a case. To rebuild the paper, enter `final-report/` and run `latexmk -pdf final-report.tex`. Model weights and adapter binaries are unnecessary for checking these results. Material AI assistance and the checks used on its outputs are disclosed in the paper.
