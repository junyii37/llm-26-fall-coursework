# Shorter Math Solutions Help a Small Model Finish Its Answers

**Junyi He · CS40008.01 · Fall 2026**

[Paper](final-report/final-report-Junyi-He.pdf) · [Experiment record](final-report/experiment-record.md) · [Submission ZIP](final-report/final-project-Junyi-He.zip) · [Evidence index](experiment-record-2026-12-05/README.md)

At the same training example count, Qwen3-0.6B-Base gained 16.07 MATH-500 accuracy points with rewritten solutions. The gain was concentrated in responses that only one student finished. The paper separates the original comparison, the length-matched follow-up and the subsequent analysis of saved predictions.

## Completed without further GPU work

The December 18 revision includes paired completion counts, selection using two other seeds, a duplicate check with cap sensitivity, a joint interval for the change in gaps and a new training-budget figure. The [audit](experiment-record-2026-12-05/audit.py) checks all 17,500 development and test records across the base and 24 adapters. The paper and ZIP contain measured results through this revision.

## Remaining GPU experiment

**Pending.** Train three fresh adapters on the original free-length rewrites of exactly the same 4,051 records as the length-matched comparison. [Server plan and acceptance checks](gpu-plan.md) describes the archived inputs, command sequence and paired contrasts. No new teacher calls are needed. From this directory on the company ROCm server, with one allocated GPU and the original environment:

```bash
bash server/run_retained_free.sh prepare
bash server/run_retained_free.sh smoke
bash server/run_retained_free.sh run
```

The new experiment stays in `outputs/retained-free/`. It is separate from the December 5 evidence. Keep the new results separate until they pass validation and the paper has been revised.

## Offline reproduction

From this directory, run `python3 experiment-record-2026-12-05/audit.py`. For regrading, bootstrap intervals, PDF compilation and the original ROCm runs, see the [experiment record](final-report/experiment-record.md). Rebuild a clean submission with `python3 final-report/build_submission.py` after compiling the paper. The packager uses an explicit file list and excludes the pending study.

[Original proposal](../projects/proposal-何俊懿-26210980043.pdf) · [Progress report](progress-2026-11-25/progress-report-Junyi-He.pdf) · [Reviewer guide](SUBMISSION.md)
