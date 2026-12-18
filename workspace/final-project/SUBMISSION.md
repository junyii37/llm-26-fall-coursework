# Shorter Math Solutions Help a Small Model Finish Its Answers

Junyi He · Fudan University · CS40008.01 · Fall 2026

Start with the [five-page paper](final-report/final-report-Junyi-He.pdf). The [experiment record](final-report/experiment-record.md) gives the model revisions, training settings, computation and commands. The [evidence index](experiment-record-2026-12-05/README.md) maps each result to a file.

## Verify the findings offline

From the extracted ZIP root, run the following with Python 3.10 or newer. The default check uses the standard library and saved grades. It does not load a model.

```bash
python3 experiment-record-2026-12-05/audit.py > audit.json
```

Expected values include 17,500 predictions, a 3,072-token scoring limit, and 241 additional correct responses for the same-question rewrite condition. The paired counts are under `test → 3072 → long_to_rewrite`. For text regrading and question bootstrap intervals, follow the [full check](final-report/experiment-record.md#offline-check).

| Paper item | Supporting files |
|---|---|
| Table 1 and Figure 1 | [Runs](experiment-record-2026-12-05/main_runs.csv), [paired comparisons](experiment-record-2026-12-05/main_paired_results.json), [plot script](final-report/plot_budget.py) |
| Table 2 and Appendix A | [Completion and split audit](experiment-record-2026-12-05/audit.py) |
| Table 3 and paired examples | [Matched estimates](experiment-record-2026-12-05/length_matched_results.json), [audit and case IDs](experiment-record-2026-12-05/error_audit.json) |
| Training and evaluation | [Source](fp/), [ROCm scripts](server/rocm_dec03/), [prepared inputs](data/), [predictions and training logs](experiment-record-2026-12-05/report-evidence.tar.gz) |
| Earlier checkpoints | [Proposal](../projects/proposal-何俊懿-26210980043.pdf), [progress report](progress-2026-11-25/progress-report-Junyi-He.pdf) |

The package contains evidence for one base model and 24 completed LoRA runs. Model weights and adapters are unnecessary for the offline checks. New training requires an external GPU environment.
