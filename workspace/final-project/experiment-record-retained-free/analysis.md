# What changes when rewrites are trained on the same questions?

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

The new models answered 213, 229 and 229 test questions correctly. Their sample standard deviation was 1.85 points. Development scores were 64.5%, 59.5% and 58.0%. Seed 1 ranked first on development and last on test. The matched advantage was 6.2, 0.0 and 2.8 points by seed. It depended most on seed 1 and did not improve every run. Raising the scoring cap recovered one more correct matched response and no additional correct responses for the retained free-length models.

### Paired estimates

We sampled 500 question IDs with replacement 10,000 times using NumPy seed 20261203. Each draw carries all paired predictions and training seeds for every sampled ID. The table gives percentage-point differences and percentile intervals conditional on these trained models. The study was proposed after inspection of the earlier results. The first row was specified as the primary comparison in the [follow-up plan](../gpu-plan.md). Other contrasts and decompositions are exploratory, without multiplicity adjustment.

| First arm minus second arm | Test 3,072 [95% CI] | Test 8,192 [95% CI] |
|---|---:|---:|
| Matched − free | +3.00 [0.27, 5.73] | +3.07 [0.33, 5.80] |
| Public − free | +5.33 [2.53, 8.07] | +5.33 [2.53, 8.07] |
| Free − full free rewrite | −0.20 [−2.33, 2.00] | −0.20 [−2.33, 2.00] |
| Public − matched | +2.33 [−0.27, 4.93] | +2.27 [−0.33, 4.80] |

Here public, matched and free refer to the retained records. Public short led matched rewrites on each seed, but the interval for their mean difference includes zero. This reproduces the earlier comparison with its sign expressed as the public lead. On development data, the matched advantage over free was 2.83 points [−2.50, 8.17] at either limit.

### How much of the change in gaps could reflect filtering?

The public lead over free rewrites was 5.40 points [2.60, 8.20] on the full set and 5.33 on the retained set. Public accuracy fell by 0.27 points and free accuracy fell by 0.20. Using the same bootstrap draw for all terms, we can partition the observed 3.07-point narrowing of the public lead.

| Change in the public lead at 3,072 | Estimate | Paired 95% CI |
|---|---:|---:|
| Restrict both arms to the retained set, keeping the original rewrites | +0.07 | [−2.87, 2.87] |
| Replace free with matched rewrites on the retained set | +3.00 | [0.27, 5.73] |
| Total narrowing from 5.40 to 2.33 | +3.07 | [−0.33, 6.47] |

The point estimates attribute nearly all the narrowing to the second comparison. The first term bundles question selection with fewer updates, fewer tokens and changes to the shuffled batches. Its interval permits effects in either direction. The total interval also crosses zero. A causal fraction attributable to filtering cannot be estimated from these data. In particular, a positive interval for matched versus free on retained IDs can coexist with uncertainty about the total change across training sets.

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

We examined short disagreements in both directions. For each direction among jointly finished pairs, the example minimizes the problem's character count plus the first 500 characters of each response counted by length. These examples illustrate possible errors without estimating their frequency.

- On `test/number_theory/132.json` (seed 1), free incorrectly multiplied 12 by 167 to obtain 1,964 and reported remainder 4 for 2,004 divided by 12. Matched returned 0 in 86 tokens, fewer than the free model's 155.
- On `test/prealgebra/1924.json` (seed 2), free combined the coefficients of −k and 3k correctly and returned 2k + 2 in 73 tokens. Matched replaced the coefficient 3 with 1 when combining terms and returned 2 after 169 tokens.

## Implications for the paper

The original long-to-free comparison on 5,180 questions remains intact. Rewriting increased accuracy by 16.07 points, with 286 net additional correct answers on one-sided completions and 45 fewer on joint completions. Within the shorter supervision regimes examined here, the direction of the completion contribution reverses. The most concise rewrite yields fewer truncations and lower accuracy than either alternative on the same retained IDs. The evidence supports a completion benefit from shortening very long solutions and cautions against assuming that further compression always improves accuracy.

For the next revision, add the retained free row to the matched table and report the direct 3.00-point contrast before discussing the change in gaps. Pair the two completion decompositions and distinguish their denominators. Keep the original 3,072-token limit, the exploratory designation and the confidence interval for the total change. Update the experiment count to 27 trained adapters and 19,600 development and test predictions including the base model. Add the [measured incremental compute](README.md), disclose AI assistance in running and checking this follow-up, and revise the packaging allowlist when integrating the paper.

## Limitations and possible next checks

The matched prompt, retries, chosen reasoning steps and token exposure changed together. An answer-based verifier does not establish the validity of intermediate steps. The matched result applies to the 78.2% of the pool that passed the length filter. The original whitespace-normalized development/training duplicate (`train-02947` and `train-03041`) and one internal training duplicate (`train-03081` and `train-03226`) remain. No normalized test question matched a training or development statement. This screen cannot exclude paraphrases or pretraining exposure. The cap and splits were left unchanged.

The intervals describe variation over test questions conditional on three seeds, one student and one benchmark. A blinded audit of paired reasoning errors could assess step validity using saved text at zero additional GPU cost. If training-seed uncertainty becomes central, two more paired seeds would cost approximately 20 GPU-hours at observed rates, with considerable variation from long generations. Additional seeds would improve the stability estimate while leaving length and content confounded. No additional GPU runs were made.
