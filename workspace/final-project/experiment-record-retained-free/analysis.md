# Rewrite length and accuracy on the same training problems

**Junyi He · December 19, 2026 · Exploratory follow-up to the MATH-500 study**

## Abstract

Length-matched rewrites improved MATH-500 final-answer accuracy by 3.00 percentage points over free-length rewrites on the same 4,051 training records (paired 95% interval 0.27 to 5.73). The matched model finished fewer responses. Its advantage arose on questions where both models finished, with 51 more correct answers across 1,382 such pairs. Moving both the public and free-length conditions to the retained subset changed their accuracy gap by only 0.07 points, with substantial uncertainty. These estimates favor the revised supervision strategy on the retained questions. The design leaves solution length, content and the number of supervised tokens coupled.

## Design

The [original experiment](../final-report/final-report.tex) compared public short solutions with free-length rewrites of long solutions. A later prompt requested the length of the corresponding public solution, within 15%. The prompt, retries and acceptance filter changed together. Only 4,051 of 5,180 questions passed. The new control recovers the original free-length response for each retained ID in the exact order of the matched training file. No teacher was queried. All primary and earlier follow-up estimates use archived predictions.

Each new run started from Qwen3-0.6B-Base. The three retained conditions use identical problem prompts, seeded shuffles, two epochs, batches of 32 and 254 optimizer steps. LoRA adapts the attention and MLP projections with rank 32, alpha 64 and dropout 0.05. AdamW uses a peak learning rate of 0.0002, 3% warmup, cosine decay and response-only loss. Each free-length run receives 2,211,188 supervised response tokens including EOS. The matched condition receives 58.4% more per step on average. The full-data conditions use 324 steps.

The three seeds each generated 200 development and 500 MATH-500 responses by greedy decoding in batches of up to 32. We retained outputs up to 8,192 tokens. The original development rule fixed the primary scoring limit at 3,072 before this follow-up. A response must finish within the limit and supply a correct last boxed answer under the archived exact-match and Math-Verify rule. We report the larger limit as a sensitivity check on the same outputs. All runs enter both analyses.

## Main results

Each seed column reports MATH-500 accuracy at 3,072 tokens. The last three columns give three-seed mean accuracies in percent. Tokens count supervised responses per epoch. Only the final row required new training.

| Supervision | Records | Tokens | Seed 1 | Seed 2 | Seed 3 | Test 3,072 | Test 8,192 | Dev 3,072 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Public short, full | 5,180 | 2,239,499 | 52.0 | 51.2 | 47.8 | 50.33 | 50.40 | 66.67 |
| Free rewrite, full | 5,180 | 1,469,392 | 42.8 | 45.4 | 46.6 | 44.93 | 44.93 | 60.17 |
| Public short, retained | 4,051 | 1,756,667 | 50.0 | 49.0 | 51.2 | 50.07 | 50.07 | 68.33 |
| Matched rewrite, retained | 4,051 | 1,751,144 | 48.8 | 45.8 | 48.6 | 47.73 | 47.80 | 63.50 |
| **Free rewrite, retained** | **4,051** | **1,105,594** | **42.6** | **45.8** | **45.8** | **44.73** | **44.73** | **60.67** |

The new models answered 213, 229 and 229 test questions correctly. Their sample standard deviation was 1.85 points. Development scores were 64.5%, 59.5% and 58.0%. Seed 1 ranked first on development and last on test. The matched advantage was 6.2, 0.0 and 2.8 points by seed. Seed 1 accounted for 31 of the 45 net additional correct answers. Raising the scoring cap recovered one more correct matched response and no additional correct responses for the retained free-length models.

### Paired estimates

We sampled 500 question IDs with replacement 10,000 times using NumPy seed 20261203. Each draw carries all paired predictions and training seeds for every sampled ID. The table gives percentage-point differences and percentile intervals conditional on these trained models. The study was proposed after inspection of the earlier results. The first row was specified as the primary comparison in the [follow-up plan](../gpu-plan.md). Other contrasts and decompositions are exploratory, without multiplicity adjustment.

| First arm minus second arm | Test 3,072 [95% CI] | Test 8,192 [95% CI] |
|---|---:|---:|
| Matched − free | +3.00 [0.27, 5.73] | +3.07 [0.33, 5.80] |
| Public − free | +5.33 [2.53, 8.07] | +5.33 [2.53, 8.07] |
| Free − full free rewrite | −0.20 [−2.33, 2.00] | −0.20 [−2.33, 2.00] |
| Public − matched | +2.33 [−0.27, 4.93] | +2.27 [−0.33, 4.80] |

Here public, matched and free refer to the retained records. Public short led matched rewrites on each seed, but the interval for their mean difference includes zero. This reproduces the earlier comparison with its sign expressed as the public lead. On development data, the matched advantage over free was 2.83 points [−2.50, 8.17] at either limit.

### Sensitivity to training seed

The paired intervals resample questions for the trained models. To check how the estimate depends on the choice of training runs, I removed one seed from both rewrite conditions at a time and repeated the question bootstrap. All three omissions leave a positive point estimate. Removing seed 1 gives the smallest gain and an interval spanning zero.

| Omitted seed | Matched minus free at 3,072 [95% CI], points |
|---|---:|
| None | +3.00 [0.27, 5.73] |
| 1 | +1.40 [−1.70, 4.50] |
| 2 | +4.50 [1.40, 7.70] |
| 3 | +3.10 [0.10, 6.20] |

The [summary](review-summary.json) gives the estimates for 3,072, 4,096 and 8,192 tokens under `seed_sensitivity_pp`. At 4,096 the gain and intervals match the primary cap. At 8,192 one more matched response earns credit in seed 2.

### Change in the public lead

The public lead over free rewrites was 5.40 points [2.60, 8.20] on the full set and 5.33 on the retained set. Public accuracy fell by 0.27 points and free accuracy fell by 0.20. Using the same bootstrap draw for all terms, we can partition the observed 3.07-point narrowing of the public lead.

| Change in the public lead at 3,072 | Estimate | Paired 95% CI |
|---|---:|---:|
| Restrict both arms to the retained set, keeping the original rewrites | +0.07 | [−2.87, 2.87] |
| Replace free with matched rewrites on the retained set | +3.00 | [0.27, 5.73] |
| Total narrowing from 5.40 to 2.33 | +3.07 | [−0.33, 6.47] |

The direct estimate compares rewriting strategies on identical training questions. The first term also includes the drop from 324 to 254 updates, lower token exposure and a change in minibatches. Its interval and the interval for the total change both span zero.

## Completion and correctness

The four outcomes below are mutually exclusive and exhaust all 1,500 test responses per arm at 3,072 tokens. Wrong denotes a finished, parseable but incorrect answer. Malformed denotes a finished answer without a usable box. Token means include unfinished responses up to the cap.

| Supervision | Correct (%) | Wrong (%) | Truncated (%) | Malformed (%) | Mean tokens |
|---|---:|---:|---:|---:|---:|
| Free, full | 44.93 | 52.53 | 2.53 | 0.00 | 411.53 |
| Free, retained | 44.73 | 52.60 | 2.67 | 0.00 | 404.52 |
| Matched, retained | 47.73 | 46.13 | 6.13 | 0.00 | 698.39 |
| Public, retained | 50.07 | 43.13 | 6.73 | 0.07 | 663.91 |

For each seed and question, we separated pairs in which both responses finished from those in which only one finished. Pairs with neither response finished contributed zero. The contribution columns divide the net additional correct answers in each subset by all 1,500 pairs.

| Contrast | Both finished (n) | Both finished (points) | One finished (points) | Total (points) |
|---|---:|---:|---:|---:|
| Matched − free | 1,382 | +3.40 | −0.40 | +3.00 |
| Public − free | 1,373 | +5.93 | −0.60 | +5.33 |
| Free − full free rewrite | 1,429 | 0.00 | −0.20 | −0.20 |
| Public − matched | 1,330 | +2.47 | −0.13 | +2.33 |

Among the 1,382 jointly completed pairs, matched answered 712 correctly (51.52%) and free answered 661 (47.83%). Matched won 184 disagreements and lost 133. Among pairs with only one completion, matched alone earned credit four times and free alone ten times. The corresponding contributions were +3.40 points [0.73, 6.07] and −0.40 [−0.87, 0.07]. Thus the net gain of 45 correct answers came despite a higher truncation rate. The same pattern held at 8,192, with contributions of +3.33 and −0.27 points before rounding.

Conditioning on completion selects on a model outcome. As a sensitivity check, for each held-out seed we selected questions on which both arms finished for the other two seeds, then scored **all** responses for the held-out seed, including truncations. Matched scored 690 and free 644 correct across 1,297 selected pairs spanning 477 questions. The difference was 3.55 points [0.61, 6.50]. This diagnostic reduces direct selection on the scored response. The selected questions may still be easier.

### Illustrative errors

The initial case review selected one short example in each direction. It minimized the sum of the problem length and the two response lengths, counting at most 500 characters per response.

- On `test/number_theory/132.json` (seed 1), free incorrectly multiplied 12 by 167 to obtain 1,964 and reported remainder 4 for 2,004 divided by 12. Matched returned 0 in 86 tokens, fewer than the free model's 155.
- On `test/prealgebra/1924.json` (seed 2), free combined the coefficients of −k and 3k correctly and returned 2k + 2 in 73 tokens. Matched replaced the coefficient 3 with 1 when combining terms and returned 2 after 169 tokens.

## Masked review of completed responses

Of 1,382 pairs in which both models finished at 3,072 tokens, 317 differed in final-answer credit. Matched won 184 and free won 133. I excluded the two problems described above across all seeds before sampling. The review covers 24 pairs across 23 MATH-500 problems. One seating problem appears under two seeds.

### Sampling and annotation

Within each seed, the script selects four matched wins and four free wins by sorting SHA-256 digests of `sample|seed|problem_id`. Two separate hashes, `order|seed|problem_id` and `side|seed|problem_id|condition`, determine presentation order and A/B labels. The review sheet contains the problem, response and a case ID. It hides model labels, seed, reference answers and grades. The original response style and length remain visible.

Codex read each pair and recorded a label and a mathematical check for each response before joining the labels to the grades. The [annotations](review-labels.csv) store a SHA-256 digest of the question text, a vertical bar and the response text, encoded as UTF-8. The [key](review-summary.json) records each condition, seed and MATH-500 ID. A single reviewer assigned the labels. No label changes the benchmark grade.

| First error | Credited | Uncredited | Rule |
|---|---:|---:|---|
| Reasoning | 4 | 15 | Invalid premise, rule or inference |
| Calculation | 4 | 6 | Arithmetic or local symbolic error within a valid method |
| Omission | 0 | 1 | Missing factor, term or case |
| Reporting | 0 | 2 | Selected the wrong output after obtaining the requested result |
| No error identified | 16 | 0 | No substantive fault found in the written solution |
| Total | 24 | 24 | Four wins per model and seed |

The review counts errors in additional steps, including explanations after the decisive calculation. For instance, case 09B derived the correct hyperbola and then misstated one squared semiaxis. The 8 flagged responses among 24 credited answers describe this balanced sample of disagreements. The test accuracy still measures final-answer credit on all 500 questions.

### Examples

- **A shared sign error, cases 23A and 23B.** Both models factored `x² + 2x − 288` as `(x + 16)(x − 18)`. The middle term of this product is `−2x`. The correct consecutive even integers are 16 and 18. Free reported 18 after treating it as the smaller number. Matched added two and returned 20.
- **A rejected root, case 07B.** Free substituted both candidates into the original equation and accepted 5, then boxed the invalid candidate 1.
- **One extra operation, case 18B.** Free correctly summed the proper divisors of 284 to obtain 220 and repeated the calculation to obtain 284. It applied the operation a third time and boxed 220.

### Reproduction

From the project or extracted package root with the [audit dependencies](README.md#cpu-verification) installed, run the commands below. The first creates a fresh masked sheet, the second verifies text hashes and the saved analysis, and the third emits the case key and statistics.

```bash
.venv/bin/python experiment-record-retained-free/review.py --masked > cases.jsonl
.venv/bin/python experiment-record-retained-free/review.py
.venv/bin/python experiment-record-retained-free/review.py --json > review-recomputed.json
```

## Interpretation

On the full training set, shortening long solutions yielded 286 additional correct answers on pairs where only one model finished and a loss of 45 on jointly completed pairs. On the retained set, the longer of the two rewrites gained 51 correct answers on joint completions and lost six on pairs with one completion. Matching changed the prompt, retries, content and supervision budget together. The 3.00-point gain compares the two strategies on the 78.2% of training examples that passed the length filter.

The [paper](../final-report/final-report-Junyi-He.pdf) reports paired completion counts in Table 2, retained results and contrasts in Tables 3 and 4, review counts in Table 5, seed sensitivity in Table 6 and all outcome rates in Table 7. Figure 2 and Table 8 report the [output budget replay](../final-report/budget_replay.py). Appendix D describes compute and AI assistance.
