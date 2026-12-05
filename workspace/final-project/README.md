# Final project: do longer teaching traces make a better small model?

**Final report.** [Read the paper (PDF)](final-report/final-report-Junyi-He.pdf), [edit the LaTeX source](final-report/final-report.tex), or [download the self-contained submission ZIP](final-report/final-project-Junyi-He.zip). The [experiment record](final-report/experiment-record.md) describes how to rebuild the paper and recheck the results offline.

**December 5 final results.** All training and evaluation runs are complete. The [report materials and offline reproduction instructions](experiment-record-2026-12-05/README.md) include the results draft, figures, saved predictions and paired error analysis. The November handoff below records the earlier project state.


## Project handoff · November 25, 2026

With a fixed number of training tokens, should a small math model study fewer detailed solutions or more concise ones? We teach Qwen3-0.6B-Base by supervised fine-tuning (SFT) with LoRA. For each math problem the student learns to predict the teacher's solution one token at a time. Only the solution and its end token contribute to the loss. The comparison that motivates this project is whether compressing a given teacher's solution has the same effect as replacing it with a short solution from a different teacher.

We have measured the untuned student and prepared the paired data. The main Base-model training runs, the 200-problem evaluation of trained models and the final MATH-500 scores are still pending. The company GPU server is the next execution site. The [proposal](../projects/proposal-何俊懿-26210980043.pdf) describes the original plan. The [two-page progress report](progress-2026-11-25/progress-report-Junyi-He.pdf) gives the preliminary results and paired examples. The [course schedule](../../docs/schedule.md) lists December 30 for the final report, code and experiment record. The report allows six main-text pages, with references and appendices outside that limit.

### What we measured before training

We ran the untuned student on the same 16 of 200 development problems (seed 20261125) using greedy decoding. Our original prompt ends in `Solution:`. Li et al.'s prompt explicitly requests a boxed final answer. We scored the last box on completed responses using exact match or Math-Verify. A generation that reached the cap before an end token or a new-problem marker earned zero. The grading measures the final answer. A correct count can earn credit even when the explanation contains a mistake.

| Maximum new tokens | Correct, original | Correct, Li | Hit cap, original | Hit cap, Li |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 5/16 | 10/16 | 6/16 | 3/16 |
| 1,024 | 8/16 | 11/16 | 2/16 | 1/16 |
| 2,048 | 8/16 | 11/16 | 1/16 | 1/16 |
| 4,096 | 8/16 | 11/16 | 1/16 | 1/16 |

A low cap can hide an answer the student can finish. In the plane-angle example, the original prompt produced the value 11/21 before token 512, but the student boxed it and stopped at token 640. The 16-problem pilot motivates checking the cap again after SFT on all 200 development problems. [Saved generations and protocol](progress-2026-11-25/evidence/) · [Scores by cap](progress-2026-11-25/evidence/cap_comparison_4096.json)

We downloaded paired UWNSL MATH teacher solutions for 5,383 problems. We dropped three pairs with conflicting final answers and held out 200 problems, leaving 5,180 candidate training pairs. The 5,180 short solutions use 2,239,499 response tokens including end tokens. With that allowance, shuffling with seeds 1, 2 and 3 fits 1,650, 1,639 and 1,611 complete long solutions. This establishes how much problem coverage changes with trace length. Which set teaches the student better is the question for SFT. [Data preparation counts](data/prepare_stats.json) · [Budget allocations](progress-2026-11-25/evidence/trace_summary.json)

## Conditions

| condition | response the student is trained on |
|---|---|
| `long` | QwQ-32B-Preview long solution |
| `short` | Qwen2.5-32B-Instruct short solution (public) |
| `rewrite` | the long solution rewritten short by Qwen3-8B (non-thinking), kept only if its answer is still correct and it is shorter |
| `answer` | `The final answer is $\boxed{...}$.` |

Comparisons:

- `eqex-*`: equal examples. All four conditions use the same N questions (pool problems with an accepted rewrite).
- `eqtok-*`: equal training tokens. Budget = response tokens of the cheaper of `short`/`rewrite` on the full pool; the other trace conditions get a random subset of questions within the budget (subset depends on the seed). Answer-only is not in this comparison.

Shared hyperparameters (train.py defaults): 2 epochs, 32 examples per step, AdamW lr 2e-4, cosine with 3% warmup, LoRA r=32, alpha=64, dropout 0.05 on all attention and MLP projections, bf16. Seeds 1, 2, 3.

We keep each selected teacher solution whole. At equal problem count, all four conditions use the same questions. At equal response-token budget, spending fewer tokens per question allows more questions to fit. The formal allocation must be recomputed after rewrite verification because the accepted pool and the cheapest condition can change. The long/rewrite pair shares the original teacher and problem, although rewriting can also change wording and reasoning steps.

The [progress report](progress-2026-11-25/progress-report-Junyi-He.pdf) records two points of comparison. Li et al. found a benefit from shorter solutions supplied by a different teacher for their 0.5B student. In *Compress-Distill*, the 0.8B LoRA student favored original traces over their shorter rewrites. Our design tests both comparisons with one student and one grader. A possible later extension is to use joint or nested sampling to interpret variation across problem subsets; the current protocol uses seeded shuffles.

Evaluation: greedy decoding, generated once at 8,192 tokens. The limit actually used is chosen on 200 held-out dev problems (smallest limit at which every trained run is within 1 point of its 8,192-token accuracy) and applied to test by truncation, which is exact for greedy decoding. Grades: correct / wrong / truncated / malformed (no `\boxed{}`), with `math_verify` for equivalence.

## Files

```text
fp/common.py      prompt format, \boxed extraction, grader
fp/prepare.py     data/problems.jsonl (dev 200 + pool), data/test.jsonl (MATH-500)
fp/rewrite.py     data/rewrites.jsonl via vLLM
fp/make_sets.py   data/sets/*.jsonl and manifest.json
fp/train.py       one LoRA run -> outputs/runs/<name>/{adapter,train_log.json}
fp/evaluate.py    outputs/eval/<run>/{dev,test}.jsonl
fp/analyze.py     outputs/results/{summary.md,per_run.csv,acc_vs_tokens.png,examples.md,dev_limit.json}
server/           env.sh, setup.sh, run_all.sh (on the server); push.sh, pull.sh (on the Mac)
results/<time>/   copies pulled back from the server
```

## Running

### First session on the company GPU server

The prepared data are included in the checkout. Start on one compatible NVIDIA GPU, measure the runtime, and keep the smoke test in its own output directory. The evaluation script skips existing result files, so a two-problem run needs a separate location from the official 200-problem run. From the repository root, in Bash:

```bash
cd workspace/final-project
bash server/setup.sh
source server/env.sh
mkdir -p outputs
smoke_dir=$(mktemp -d "$PWD/outputs/smoke.XXXXXXXX")
mkdir -p "$smoke_dir/data"
ln -s "$PWD/data/problems.jsonl" "$PWD/data/test.jsonl" "$smoke_dir/data/"
FP_ROOT="$smoke_dir" .venv/bin/python fp/evaluate.py --runs base --splits dev --limit 2 --max-tokens 512
```

Inspect the two records in `$smoke_dir/outputs/eval/base/dev.jsonl`. Then use the same isolated `FP_ROOT` for a small rewrite batch, inspect the accepted answers, build the training sets and run one LoRA update. Check that the adapter loads for dev evaluation. Record the GPU, software versions, time and peak memory before scaling to seeds 1, 2 and 3.

For the formal experiment, keep the prompt and grading protocol fixed across conditions. The training and evaluation scripts currently use the original prompt from [common.py](fp/common.py). Record any change before the full runs. Generate on development first with `evaluate.py --splits dev`; choose and record the smallest common cap at which every trained run is within one percentage point of its accuracy at 8,192. Then evaluate MATH-500 and report both accuracy and truncation rate, plus accuracy at 8,192. The convenience script [run_all.sh](server/run_all.sh) generates both splits by default, and [analyze.py](fp/analyze.py) expects test files. Run the evaluation stages separately to freeze the cap before inspecting test scores.

### School instance

For the school instance, the Mac can also ship the prepared data. From the repository root:

```bash
bash workspace/final-project/server/push.sh
```

On the server (only under `/root`, which is wiped when the instance stops):

```bash
cd /root/fp && bash server/setup.sh
setsid nohup bash server/run_all.sh > outputs/logs/run_all.log 2>&1 &
```

Back on the Mac, before stopping the instance:

```bash
bash workspace/final-project/server/pull.sh
```
