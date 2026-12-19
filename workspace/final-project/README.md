# Shorter Math Solutions Help a Small Model Finish Its Answers

**Junyi He · CS40008.01 · Fall 2026**

[Paper](final-report/final-report-Junyi-He.pdf) · [Experiment record](final-report/experiment-record.md) · [Submission ZIP](final-report/final-project-Junyi-He.zip) · [Evidence index](experiment-record-2026-12-05/README.md)

At the same training example count, Qwen3-0.6B-Base gained 16.07 MATH-500 accuracy points with rewritten solutions. The gain was concentrated in responses that only one student finished. The paper separates the original comparison, the length-matched follow-up and the subsequent analysis of saved predictions.

## Completed without further GPU work

The December 18 revision includes paired completion counts, selection using two other seeds, a duplicate check with cap sensitivity, a joint interval for the change in gaps and a new training-budget figure. The [audit](experiment-record-2026-12-05/audit.py) checks all 17,500 development and test records across the base and 24 adapters. The paper and ZIP contain measured results through this revision.

## Retained-question control completed on December 19, 2026

On the same 4,051 training questions, free-length rewrites scored **44.73%**, length-matched rewrites **47.73%** and public short solutions **50.07%**. The matched advantage over free was 3.00 points (paired 95% interval 0.27 to 5.73). Matched gained 51 correct answers on jointly completed pairs and lost six on one-sided completions. The comparison holds questions and optimizer steps fixed while changing the rewrite instructions and supervision budget.

[Analysis](experiment-record-retained-free/analysis.md) · [Evidence and offline audit](experiment-record-retained-free/README.md) · [GPU protocol](gpu-plan.md)

The follow-up is archived separately. The December 18 paper and submission ZIP remain unchanged.

## Offline reproduction

From this directory, run `python3 experiment-record-2026-12-05/audit.py` for the original study. For the control, install the [audit dependencies](experiment-record-retained-free/README.md#cpu-verification) and run `python3 experiment-record-retained-free/audit.py`. For regrading, bootstrap intervals, PDF compilation and the original ROCm runs, see the [experiment record](final-report/experiment-record.md). Rebuild a clean submission with `python3 final-report/build_submission.py` after compiling the paper. The packager uses an explicit file list and excludes the separate retained-question study.

[Original proposal](../projects/proposal-何俊懿-26210980043.pdf) · [Progress report](progress-2026-11-25/progress-report-Junyi-He.pdf) · [Reviewer guide](SUBMISSION.md)
