# Output Budgets Can Reverse the Ranking of Math Distillation Targets

Junyi He · Fudan University · CS40008.01 · Fall 2026 · Student ID 26210980043

Start with the [paper](final-report/final-report-Junyi-He.pdf). The main text ends on page 6. References and appendices follow. The [experiment record](final-report/experiment-record.md) documents the data, models, commands, costs, checks and AI assistance. The archive includes code and evidence for the untuned base and 27 LoRA runs. It excludes model weights.

## Reproduce the results

From the repository’s `workspace/final-project/` directory, use Python 3.12 and install the audit dependencies once. After installation the checks run offline on CPU.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r final-report/submission/requirements.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python final-report/budget_replay.py
.venv/bin/python experiment-record-2026-12-05/audit.py --regrade > original-audit.json
.venv/bin/python experiment-record-retained-free/audit.py
.venv/bin/python experiment-record-retained-free/review.py
```

The first audit checks 17,500 original predictions and both sets of teacher rewrites. The second verifies 2,100 additional predictions, all 762 optimizer steps in the new control, 69 timed shards and the paired contrasts. It also reads earlier predictions for pairing. The total of 19,600 excludes the November pilot and GPU smoke tests. The last command checks the masked sample, links the 48 annotations to the saved text and recalculates the seed sensitivity estimates.

| Paper item | Evidence |
|---|---|
| Section 3, evaluation pilot | [Saved cap comparisons](progress-2026-11-25/evidence/cap_comparison_4096.json) and [pilot code](progress-2026-11-25/compare_caps.py) |
| Table 1 and Figure 3 | [Per-run CSV](experiment-record-2026-12-05/main_runs.csv), [paired estimates](experiment-record-2026-12-05/main_paired_results.json), [plot script](final-report/plot_budget.py) |
| Table 2, completion | [Original audit](experiment-record-2026-12-05/audit.py) under `test → 3072 → long_to_rewrite` and [retained analysis](experiment-record-retained-free/paired-analysis.json) under `scores → test-3072 → transitions → matched_minus_free` |
| Tables 3 and 4, paired contrasts | [Results](experiment-record-retained-free/results.json), [change in gaps](experiment-record-retained-free/paired-analysis.json), [analysis](experiment-record-retained-free/analysis.md) |
| Table 5 and Appendix C, error review | [Method and cases](experiment-record-retained-free/analysis.md#masked-review-of-completed-responses), [annotations](experiment-record-retained-free/review-labels.csv), [case key](experiment-record-retained-free/review-summary.json) |
| Table 6, sensitivity to seed | [Analysis script](experiment-record-retained-free/review.py) and [results](experiment-record-retained-free/review-summary.json) under `seed_sensitivity_pp` |
| Table 7 and Appendices A and D | [Table checks](tests/test_report_tables.py), [original evidence](experiment-record-2026-12-05/README.md), [retained evidence](experiment-record-retained-free/README.md) |
| Figures 1 and 2, Table 8, Section 8 and Appendix B | [Plot code](final-report/plot_comparisons.py), [replay and resampling](final-report/budget_replay.py), [verification](tests/test_budget_replay.py) |
| Training and evaluation | [Training code](fp/), [ROCm scripts](server/rocm_dec03/), [retained control](server/retained_free.py), [inputs](data/), [GPU protocol](gpu-plan.md) |
| Earlier checkpoints | [Proposal](../projects/proposal-何俊懿-26210980043.pdf) and [progress report](progress-2026-11-25/progress-report-Junyi-He.pdf) |

The two prediction archives are [report-evidence.tar.gz](experiment-record-2026-12-05/report-evidence.tar.gz) and [retained-free-evidence.tar.gz](experiment-record-retained-free/retained-free-evidence.tar.gz). The audit scripts read the compressed files directly. The [paper source](final-report/final-report.tex), bibliography, ACL style and three vector figures are included.

## Build the eLearning package

After any source changes, [recompile the paper](final-report/experiment-record.md#rebuild-the-paper). From `workspace/final-project/`, run the following with the environment above.

```bash
.venv/bin/python final-report/build_submission.py
.venv/bin/python -m zipfile -e outputs/project-26210980043.zip outputs/review
.venv/bin/python outputs/review/code/verify.py --full
```

The package contains `report/report.pdf`, `code/README.md`, `code/requirements.txt`, source files, `experiments/experiment_record.md`, settings, logs and results. The builder verifies each file and keeps the ZIP under the ignored `outputs/` directory. It includes no model weights. The [offline guide](final-report/submission/README.md) describes commands for the extracted ZIP. Use eLearning for formal submission.
