# Experiment record

**Output Budgets Can Reverse the Ranking of Math Distillation Targets**
Junyi He · Fudan University · CS40008.01 · Fall 2026

## Study and protocol

I fine-tuned Qwen3-0.6B-Base on worked math solutions. I compared teachers and rewrites at a fixed number of training questions and at a fixed response-token budget. I then compared two rewrites on identical retained questions. The development-selected scoring limit was 3,072 tokens. The later budget analysis reuses saved responses. It adds no training, inference or test-based model selection.

| Item | Recorded setting |
|---|---|
| Training and development | UWNSL/MATH_training_split_long_cot (QwQ-32B-Preview) and UWNSL/MATH_training_split_short_cot (Qwen2.5-32B-Instruct). After removing three answer disagreements from 5,383 pairs, split with seed 0 into 5,180 training and 200 development questions. The short solution supplies the reference. |
| Test | All 500 HuggingFaceH4/MATH-500 questions, using their own answers. No whitespace-normalized test statement matched either split. One development item overlaps training. Excluding it preserved the two-answer rule. |
| Models | Qwen/Qwen3-0.6B-Base at `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. Qwen/Qwen3-8B rewriter at `b968826d9c46dd6066d109eabc6255188de91218`, thinking disabled. |
| Optimization | Two epochs of response-only supervision including EOS, LoRA on attention and MLP projections, rank 32, alpha 64, dropout 0.05. AdamW, peak learning rate 0.0002, 3% warmup, cosine decay, 32 examples per update, 8,192 padded tokens per microbatch. Seeds 1, 2 and 3. |
| GPU software | PyTorch 2.6.0+rocm6.4.1.lw.gita36323ae, Transformers 4.57.6, PEFT 0.17.0, BF16 and SDPA. CPU verification uses Python 3.12 and the versions in `code/requirements.txt`. |
| Evaluation | Fixed problem/solution prompt, greedy decoding up to 8,192 tokens, EOS or next-problem stop. A completed response receives credit for an exact or Math-Verify 0.9.0 equivalent last boxed answer. A late or unfinished response receives zero. |
| Uncertainty | Pair by question and seed. Draw 10,000 bootstrap samples of questions with replacement, carrying all conditions, limits and seeds together. Use NumPy seed 20261203. Intervals are pointwise and conditional on the fitted models. |

## Decisions and results

1. **Pilot and scoring.** A correct solution in the 16-problem pilot finished after token 512. I chose the smallest candidate limit costing at most two correct development answers for every primary adapter relative to 8,192. Maximum loss was four at 2,048 and two at 3,072. I kept that evaluation rule fixed for both follow-ups.
2. **Primary study.** The prompt requested essential calculations without repetition. Acceptance required a completed, shorter solution and an equivalent final answer. All 5,180 passed within three attempts. Each seed has four equal-question runs and two further runs at the 1,469,392-token budget shared with Free. The three-seed MATH-500 means are below. The untuned model scored 19.40%.
3. **Length control.** The first matching prompt passed 1/16. Moving the length request to the end and quantifying the deviation on retries raised this to 14/16. Up to five attempts yielded 4,051 shorter, verified rewrites within 15% of the second teacher's length. Six new runs compared Matched and Public short. Three more trained on the original Free targets for the same IDs. For each seed, all three conditions shared the same questions at each of 254 optimizer steps. Matched used 58.4% more supervision than retained Free.
4. **Reanalysis.** At 512, Matched lost 79 correct answers relative to Free. At 3,072 it gained 45, comprising +51 on joint completions and −6 on one-sided completions. The change was 124/1,500 or +8.27 points, with a 95% interval of [6.33, 10.34]. The review of 24 masked disagreements found errors in eight credited responses. Sampling was balanced by winning condition and seed.

5. **Equal-token check.** For the original Free and token-limited Public short runs, Public short scored 601 versus 644 at 512 and 763 versus 674 at 3,072. The paired change was +8.80 points [6.73, 10.93]. This additional exploratory contrast changes the teacher and training coverage while holding the supervised response budget fixed.

| Training condition | Long | Free | Matched | Public short | Answer only |
|---|---:|---:|---:|---:|---:|
| All questions, 3,072 | 28.87 | 44.93 | — | 50.33 | 13.00 |
| Equal tokens, 3,072 | 29.60 | 44.93 | — | 50.87 | — |
| Retained, 3,072 | — | 44.73 | 47.73 | 50.07 | — |
| Retained, 512 (exploratory) | — | 42.73 | 37.47 | 39.73 | — |

## Evidence in this directory

- `configs/` contains the three training manifests and the frozen cap. `logs/` contains all 27 training logs. These are direct copies from the archives.
- `results/output_limits.csv` summarizes all nine limits on both splits. `budget_replay.json` adds seed counts, token usage, filtering and the paired change. The key `equal_token_test` gives the separate original-budget check in Section 8. The two original records are `experiment-record-2026-12-05/` and `experiment-record-retained-free/`.
- `report-evidence.tar.gz` and `retained-free-evidence.tar.gz` inside those directories contain 17,500 and 2,100 predictions, respectively. The checks read them directly. Prepared inputs are in `data/`, pilot evidence in `progress-2026-11-25/evidence/`, and original timings in `final-report/generation-timings.csv`.
- `code/README.md` at the ZIP root explains the offline checks and optional training procedure. The paper, vector figures and code use the same archived inputs. Model weights are excluded.

## Compute and AI assistance

An external company server supplied up to eight AMD Instinct MI308X GPUs with 192 GiB each. The 24 initial runs and associated data generation and evaluation used 192.59 GPU-hours. The retained control used 11.31 GPU-hours on one GPU. Training accounted for 5.79 of 203.90 measured GPU-hours with peak training allocation of 47.31 GB. Totals exclude setup, idle time, the Mac pilot, untimed interruptions and the control smoke test. Monetary cost was unavailable. The formal study used no course GPUs.

Claude and Codex assisted with code. Codex ran experiments, reviewed the masked responses, helped write the report and plots, and proposed varying the scoring limit. The pilot, length filter and fixed-question control motivated the choices above. I report the later replay separately from the frozen evaluation. CPU checks regrade the saved answers and verify numerical tables and case identities. The qualitative labels come from one model reviewer.
