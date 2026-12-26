# Experiment record · junyii37 · CS40008.01

The primary experiment compares long solutions, free rewrites and public short solutions for Qwen3-0.6B-Base under fixed question and response-token budgets. Two exploratory follow-ups compared matched rewrites with public short solutions and then with the original free rewrites on the same 4,051 training questions.

## Evidence and versions

The [paper](final-report-junyii37.pdf) uses the [ACL style](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409). Code lives in [fp](../fp/) and [server](../server/). The [prepared inputs](../data/) and two archives cover 27 trained adapters and the untuned base. Each model contributed 200 development and 500 test predictions, for 19,600 in total.

- [Original study](../experiment-record-2026-12-05/README.md) includes 17,500 predictions, 24 training logs, rewrites, the frozen cap and analyses. Original measurement snapshot `3f37f05cdbe932eddc19de7f9b9701e90fa7af0a`.
- [Retained free control](../experiment-record-retained-free/README.md) includes 2,100 predictions, three training logs, 69 timed batches and all paired comparisons. Runner revision `f4d1f494292500f44534ca358ac99dbd6cc07312`, verified evidence revision `f2cedd89e4840a5abc55ef0220e51f0bed16d997`.

| Component | Version or recorded choice |
|---|---|
| Student / free-length and matched rewriter | Qwen/Qwen3-0.6B-Base, model metadata revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` and Qwen/Qwen3-8B, `b968826d9c46dd6066d109eabc6255188de91218` |
| Paired training data | UWNSL/MATH_training_split_long_cot and UWNSL/MATH_training_split_short_cot. 5,383 paired questions, three removed, split seed 0, 200 development, 5,180 pool |
| Test data | HuggingFaceH4/MATH-500, all 500 questions. Preparation checks for identical problem text across test and the training/development corpus. |
| Input checksums (SHA-256) | `problems.jsonl` `ee5e7b1755c061b526538cbc0ada5f9a962c57253c6c63b133c4edf9ef60bc32` and `test.jsonl` `cd8dcd9e49d089ef1b7a654823c6976338fcfb44d4a2d9c9afb53b8437e29876` |
| Software | PyTorch 2.6.0+rocm6.4.1.lw.gita36323ae, Transformers 4.57.6, PEFT 0.17.0, Math-Verify 0.9.0. BF16, SDPA, per-worker greedy evaluation. |
| Training | Two epochs, response-only loss including EOS, 32 examples per optimizer batch, 8,192 padded tokens per microbatch, LoRA rank 32/alpha 64/dropout 0.05, attention and MLP projections, AdamW, LR 0.0002, 3% linear warmup and cosine decay. Seeds 1, 2, 3. |
| Scoring | The final box on a completed response is checked against the reference. Primary test cap 3,072, sensitivity cap 8,192. An EOS or configured new-problem marker terminates generation. Paired bootstrap resamples questions with all seeds held together. |

## Runs and decisions

1. **November baseline.** On an 8 GiB Mac, compare the original and published prompts on the same 16 development questions (seed 20261125). The 512-token cap hid some correct answers. Its effect varied by prompt. Keep one prompt fixed and choose the formal common cap on held-out development data.
2. **December primary experiment.** The rewriter in `fp/rewrite.py` first decodes greedily and retries failures up to twice with sampling. All 5,180 rewrites passed. `fp/make_sets.py --seeds 1 2 3` defines the two budget controls. For each dataset–seed assignment, `fp/train.py --set DATASET --seed SEED --out RUN_DIRECTORY` uses the recorded defaults. Eighteen new adapters and the untuned base supply the main comparison. ROCm orchestration and scoring code are archived under `server/rocm_dec03/`.
3. **Follow-up.** For targets equal to the public short token count, require a completed, answer-verified rewrite within ±15% and shorter than its long source. The revised length feedback passed 14/16 pilot items, following 1/16 under the first version. Five total attempts were allowed. Keep 4,051 question pairs, drop the other 1,129 from both arms, and train six fresh adapters. The final prompt and check are in `server/rocm_dec03/length-match-dec05-v2/rewrite_matched.py`. The adjacent `study.py` contains dataset publication, SFT invocation, evaluation and paired analysis.
4. **Error review.** Check test ID order, reference answers, both caps and every seed. Select three consistently discordant questions in each direction by a deterministic hash and inspect the saved outputs. Compare repetition among completed and capped long responses. All selection IDs, per-run counts and target-length statistics are in `error_audit.json`.
5. **Retained free control.** Restrict the archived free rewrites to the matched IDs in source order. No teacher regeneration. The ordered data SHA-256 is `bcf6f70ea36a0f9bbd8332a47ecbad2b1e4efd4dc81a328a7a565b37050ea5f6`. Each new adapter uses 1,105,594 supervised tokens per epoch and the same 254 updates as the other retained conditions. The [runner](../server/retained_free.py) saves greedy responses up to 8,192 tokens. All three seeds and both scoring limits enter the analysis.

## Completion and robustness checks

The primary protocol uses the public short solution’s last boxed answer as the training and development reference. The long source must agree. The rewriter only sees the question and the long text in the primary experiment. The follow-up adds a length target. Answer acceptance checks equivalence to the reference, without certifying each intermediate step. MATH-500 supplies separate test answers.

The December 18 analysis pairs the original and rewritten models by question and seed. At 3,072, the 600 jointly completed pairs yield 92 long-only and 47 rewrite-only successes. Single-completion pairs contribute 287 rewrite-only successes and one long-only success. Together these yield 241 more correct responses, or 16.07 points. Holding out one seed for scoring and requiring both models to finish on both remaining seeds gives 378 pairs across 192 questions. The rewrite leads by 54 correct answers. The change between the primary and follow-up gaps is 3.07 points (95% interval −0.33 to 6.47). These are post hoc analyses conditional on three seeds. The interval code resamples 500 questions 10,000 times with NumPy seed 20261203 and keeps each question’s three seeds together.

On the retained IDs, matched gained 45 correct answers over free. The 1,382 jointly finished pairs contributed +51 and one-sided completions contributed −6. The direct contrast is +3.00 points [0.27, 5.73]. Holding out the scored seed for selection yielded 690 versus 644 correct responses in 1,297 pairs. Restricting both training sets changed the public lead by only 0.07 points [−2.87, 2.87]. This includes changes in both selection and exposure. See the [decomposition](../experiment-record-retained-free/analysis.md).

Ignoring whitespace, development item `train-02947` matches training item `train-03041`. Two training items (`train-03081` and `train-03226`) also match. No normalized test item matches either partition. With the overlapping development record excluded, a two-answer tolerance still selects 3,072. A one-percentage-point tolerance on 199 items selects 4,096. The original evaluation remains frozen at 3,072.

## Output budgets and paired change

The [replay](budget_replay.py) aligns nine retained adapters by evaluation ID and seed. It reads 4,500 test and 1,800 development responses without another model call. It uses the recorded completion flag and counts credit only when the response finished by the scoring limit and the last box passed the grader. The sweeps are exploratory. The main evaluation retains the 3,072-token limit chosen before scoring the primary test set.

| Limit | Free correct | Matched correct | Public short correct | Both finish, net | One finishes, net | Matched minus Free, points |
|---|---:|---:|---:|---:|---:|---:|
| 512 | 641 | 562 | 596 | +28 | −107 | −5.27 |
| 1,024 | 671 | 696 | 745 | +48 | −23 | +1.67 |
| 3,072 | 671 | 716 | 751 | +51 | −6 | +3.00 |
| 8,192 | 671 | 717 | 751 | +50 | −4 | +3.07 |

Each row has 1,500 attempts per condition. The gap changed by 124 correct responses (+8.27 points, 95% interval 6.33 to 10.34). The seed-specific changes were +41, +38 and +45. For this interval the same bootstrap draw selects questions for both limits and all trained models. The script also records mean lengths clipped at the scoring limit, including incomplete responses. At 3,072 the means were 405 for Free, 698 for Matched and 664 for Public short.

A separate exploratory comparison in Section 8 uses the primary response-token budget. It pairs `eqex-rewrite` (the shared Free baseline) with `eqtok-short` on 500 test questions and three seeds. The two conditions use 5,180 and 3,371–3,420 training examples respectively. At 512 tokens, Public short minus Free was 601 − 644 = −43 correct answers. At 3,072 it was 763 − 674 = +89. The paired difference in those gaps is +132 answers, or +8.80 points (95% interval 6.73 to 10.93). The seed-specific differences at 512 were −3, −16 and −24 and at 3,072 they were +42, +32 and +15. The replay stores this calculation under `equal_token_test`. It controls the response-token budget while allowing source, coverage and update counts to differ.

The length-control records show 2,153 first-pass acceptances and 1,898 more on retry. Four targets were infeasible. Among the 1,129 exclusions, 618 had at least one completed response with the correct final answer. The [replay tests](../tests/test_budget_replay.py) verify those counts, the opening example and the two archived scoring limits.

## Sensitivity and masked review

The [follow-up analysis](../experiment-record-retained-free/analysis.md) omits each seed from both sides of the matched versus free comparison in turn. At 3,072 tokens the remaining two seeds gave gains of 1.40, 4.50 and 3.10 percentage points. The same code repeats this analysis at 4,096 and 8,192 tokens.

The [review script](../experiment-record-retained-free/review.py) selected 24 pairs from the 317 joint completions with different credit, excluding two previously illustrated problems. The sample balances seeds and winning conditions. Codex annotated the first error in each response, with the training condition, seed, reference and score hidden. The [48 judgments](../experiment-record-retained-free/review-labels.csv) include the mathematical checks. The [case key](../experiment-record-retained-free/review-summary.json) restores the identities and grades. Eight of the 24 credited responses contained an error. These annotations describe the sampled disagreements and leave all grades unchanged.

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
| Original 24 SFT runs | 5.43 |
| Original subtotal | 192.59 |
| Three retained free SFT runs | 0.36 |
| Retained free development and test generation | 2.04 + 8.91 |
| **Combined timed total** | **203.90** |

The [original batch timings](generation-timings.csv) include logged retries. The [control timings](../experiment-record-retained-free/results.json) sum 69 per-shard records and three training logs from one device, totaling 11.3064 GPU-hours. Across both archives, training used 5.79 GPU-hours with peak allocated memory of 47.31 GB. Timed totals exclude loading, idle time, untimed interruptions, the Mac pilot and the control's separate 19.51-second smoke test. Generation dominated the cost and exceeded the proposal's six-GPU-hour planning estimate. The [control record](../experiment-record-retained-free/README.md) distinguishes sampled device usage from training allocation.

## Offline check

Use the following commands from the project directory in the repository. The extracted submission has its own [verification instructions](submission/README.md). Package installation needs internet access once. The checks use saved outputs only. The original audit also supports a standard-library check without `--regrade` or bootstrap intervals.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r final-report/submission/requirements.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python final-report/budget_replay.py
.venv/bin/python experiment-record-2026-12-05/audit.py --regrade > original-audit.json
.venv/bin/python experiment-record-retained-free/audit.py
.venv/bin/python experiment-record-retained-free/review.py
```

The first audit checks all earlier predictions and rewrites. The second regrades the new responses and paired references, verifies timing and training records, then checks the [paired estimates](../experiment-record-retained-free/paired-analysis.json). The last command checks the masked text hashes, label counts and sensitivity estimates. Use `review.py --masked` in the retained experiment directory to inspect the unlabeled responses. The [original case analysis](../experiment-record-2026-12-05/analyze_errors.py) compares public short and matched rewrites.

## Rebuild the paper

The three vector figures are included. With the Python environment above, TeX Live, latexmk, BibTeX, Times and Courier, rebuild from the project directory.

```bash
.venv/bin/python final-report/plot_comparisons.py
.venv/bin/python final-report/plot_budget.py
cd final-report
latexmk -pdf -halt-on-error final-report.tex
cp final-report.pdf final-report-junyii37.pdf
```

## Original GPU workflow

The scripts under `server/rocm_dec03/` implement the original experiment. Use a fresh Linux working copy for a new run. They write working files beside the orchestration scripts. Keep the package and archive separate. The wrappers now resolve paths from their own location, create log directories and start pilot jobs directly. The model, optimizer, grading and sampling code retain the measured protocol.

Use the ROCm software above with both local snapshots. Set `FP_RUNTIME` to the absolute path of a writable runtime containing `models/Qwen3-0.6B-Base`, `models/Qwen3-8B` and optionally `packages/`. Alternatively set `FP_STUDENT` and `FP_REWRITER` to the two absolute snapshot paths. The wrappers run offline. The original multi-worker launchers expect eight assigned devices numbered 0–7 on a dedicated node. They set HIP visibility for each worker. Use Bash, Python, NumPy, Linux flock and the specified model stack. Run the following from the project root.

```bash
bash server/rocm_dec03/parallel.sh
bash server/rocm_dec03/evaluate.sh
bash server/rocm_dec03/length-match-dec05-v2/launch.sh
```

The first stage recreates rewrites, builds the sets and trains 18 adapters. The second runs the base development evaluation, evaluates trained models, freezes a cap and evaluates test on one device. The last stage runs the revised pilot and, if it passes, launches the matched experiment. Its fixed 3,072 cap is the archived setting. Verify that a new primary run selected the same cap before comparing its results with this follow-up. Exact generated text may vary across software and hardware.

For the [retained control](../gpu-plan.md), use the original saved evidence and one assigned GPU. The training set is reconstructed from archived responses. From the project root, run the stages in order.

```bash
bash server/run_retained_free.sh prepare
bash server/run_retained_free.sh smoke
bash server/run_retained_free.sh run
bash server/run_retained_free.sh export
```

## AI assistance and decisions

Claude and Codex assisted with implementation. Codex ran the experiments, inspected outputs, regraded the predictions, wrote verification code and helped draft the report. The [November pilot](../progress-2026-11-25/evidence/cap_comparison_4096.json) motivated a common development-based scoring cap. The first length prompt failed on 15 of 16 examples, so retries used explicit token feedback. The smaller public lead could have reflected filtering. The added control fixed the training IDs and update count before comparing rewrite strategies. Codex reviewed the masked cases and drafted the case notes. The checks reconstruct the sampled texts and numerical results on CPU. The labels record one model's qualitative assessment of the reasoning. Codex proposed the multi-limit replay and drafted the figures. The replay retains the original grading procedure and separates the exploratory limits from the primary evaluation.
