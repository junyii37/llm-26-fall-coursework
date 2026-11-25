# Final project: do longer teaching traces make a better small model?

Student: Qwen3-0.6B-Base, LoRA SFT, loss on response tokens only.
Data: UWNSL MATH long/short CoT (same 5,383 MATH train problems). Test: MATH-500.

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

From a clone on a compatible NVIDIA GPU server, the prepared data are already in `workspace/final-project/data/`. From the repository root:

```bash
cd workspace/final-project
bash server/setup.sh
bash server/run_all.sh
```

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
