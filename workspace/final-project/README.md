# Output Budgets Can Reverse the Ranking of Math Distillation Targets

Junyi He · Fudan University · NLP and LLMs · Fall 2026

[Read the paper](final-report/final-report-Junyi-He.pdf) · [Experiment record](final-report/experiment-record.md) · [Check the results](SUBMISSION.md) · [LaTeX source](final-report/final-report.tex)

**The preferred rewrite changes with the output limit.** At 512 tokens the student trained on shorter rewrites led by 5.27 percentage points. At the development-selected limit of 3,072 the student trained on length-matched rewrites led by 3.00 points. Relaxing the limit admitted 154 more correct responses for Matched and 30 for Free, an 8.27-point change in the gap (paired 95% interval 6.33 to 10.34).

[![MATH-500 accuracy by output limit and paired differences for the two rewrites](final-report/output-budgets.png)](final-report/output-budgets.pdf)

## Comparing the same training problems

All three conditions below use the same 4,051 training questions and 254 updates. Within each seed the same questions enter each optimizer step. Free rewrites leave length open. Matched rewrites target the length of a second teacher's solution. Public short uses that teacher's solutions directly.

| Output limit | Free | Matched | Public short | Matched minus Free |
|---|---:|---:|---:|---:|
| 512 | **42.73%** | 37.47% | 39.73% | −5.27 points |
| 1,024 | 44.73% | 46.40% | **49.67%** | +1.67 points |
| 3,072 (primary) | 44.73% | 47.73% | **50.07%** | +3.00 points |
| 8,192 | 44.73% | 47.80% | **50.07%** | +3.07 points |

Each cell averages three training seeds on all 500 MATH-500 questions. The [budget analysis](final-report/budget_replay.py) rescores archived greedy responses under a common completion and grading rule. The multi-limit comparison is exploratory. It holds the generated answers fixed and measures when each correct completion becomes available.

A separate check holds the primary training budget at 1,469,392 supervised response tokens per epoch. Public short trailed Free by 2.87 points at 512 and led by 5.93 points at 3,072. The ranking changed for each seed. The source and training coverage differ in this comparison, so it cannot isolate the effect of rewrite length.

## How the study developed

1. On all 5,180 training problems, Free improved accuracy from 28.87% to 44.93% over the long teacher solutions. Most of the gain came from finishing more answers. Free also led by 15.33 points at equal supervised tokens. See the [training comparisons](final-report/training-design.pdf) and [primary study](experiment-record-2026-12-05/README.md).
2. Public short scored higher despite more truncations. I matched its target lengths and then trained a [retained Free control](experiment-record-retained-free/README.md) to remove the difference in training IDs. At 3,072 tokens, Matched gained 51 correct answers on joint completions and lost six elsewhere.
3. The [masked review](experiment-record-retained-free/analysis.md#masked-review-of-completed-responses) documents why final-answer credit can hide reasoning errors. A [paired analysis](experiment-record-retained-free/analysis.md) checks the effect of omitting each seed.

The [proposal](../projects/proposal-何俊懿-26210980043.pdf) and [progress report](progress-2026-11-25/progress-report-Junyi-He.pdf) record the initial hypotheses and pilot. The [GPU protocol](gpu-plan.md) describes the retained control. The [verification guide](SUBMISSION.md) covers all 19,600 archived predictions, the three figures, the eight tables and the eLearning package.
