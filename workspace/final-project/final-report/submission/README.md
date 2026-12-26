# Verifying the math distillation study

[GitHub repository](https://github.com/junyii37/llm-26-fall-coursework) · [Final project directory](https://github.com/junyii37/llm-26-fall-coursework/tree/main/workspace/final-project)

The paper is in `report/report.pdf`. Start with `experiments/experiment_record.md` for the protocol, key results and evidence locations. All paths below are relative to the extracted ZIP root. Keep `code/`, `experiments/` and `report/` together.

## CPU verification

The saved record is sufficient to inspect the study. To reproduce the analysis, use Python 3.12 in a fresh environment. Only the installation step needs network access.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r code/requirements.txt
.venv/bin/python code/verify.py
.venv/bin/python code/verify.py --full
```

The first check runs the tests, including the eight paper tables, and rebuilds the complete budget replay from the two compressed prediction archives. The full check includes these steps, regrades 19,600 predictions, checks the training and timing records, and reconstructs the masked review sample. It ends with `Full offline audit passed for all 19,600 predictions.` Both commands use a temporary working directory. They need neither model weights nor a GPU.

## Inspect or reproduce an individual result

Use a fresh directory name. The following command combines code and evidence under their original relative paths.

```bash
.venv/bin/python code/verify.py --prepare study
cd study
../.venv/bin/python final-report/budget_replay.py --output replay.json
../.venv/bin/python experiment-record-retained-free/review.py --masked > masked.jsonl
../.venv/bin/python final-report/plot_comparisons.py
../.venv/bin/python final-report/plot_budget.py
```

The two plot scripts recreate Figures 1 and 2 and Figure 3, respectively. From `study/final-report/`, run `latexmk -pdf -halt-on-error final-report.tex` with TeX Live, BibTeX and the Times and Courier fonts. The source, ACL style and bibliography are included. The PDF in the report directory is already compiled.

| Source under `study/` | Purpose |
|---|---|
| `fp/` | Data preparation, rewriting, dataset allocation, supervised fine-tuning and grading |
| `server/rocm_dec03/` | ROCm generation, cap selection, main study and length-control pilots |
| `server/retained_free.py` | Reconstruct and train the retained Free control |
| `experiment-record-2026-12-05/audit.py` | Original 24 adapters, untuned baseline, split overlap and scoring cap |
| `experiment-record-retained-free/audit.py` and `review.py` | Final three adapters, paired comparisons, review and seed sensitivity |
| `final-report/budget_replay.py` | Nine scoring limits, the paired change in Figure 2 and Table 8, and the equal-token check in Section 8 |
| `tests/` | Numerical checks and failure cases |

## Original GPU procedure

The CPU requirements cover verification. The recorded training stack and model identifiers are in the experiment record. Repeating training also requires Linux, the recorded ROCm stack, Bash, flock, the two local model snapshots and an allocated GPU node. Use a separate fresh `study/` directory. These scripts write outputs and start training. The original launchers assume eight dedicated devices indexed 0 through 7, with one worker per device.

Set `FP_RUNTIME` to a writable absolute path containing `models/Qwen3-0.6B-Base` and `models/Qwen3-8B`. Alternatively, set `FP_STUDENT` and `FP_REWRITER` to the snapshot directories. The scripts run offline. In `study/`, run the following stages in order.

```bash
bash server/rocm_dec03/parallel.sh
bash server/rocm_dec03/evaluate.sh
bash server/rocm_dec03/length-match-dec05-v2/launch.sh
```

The first two stages train the primary adapters and freeze the scoring limit on development data. Confirm that a fresh run selects 3,072 before using the archived follow-up protocol. The last command launches the revised pilot and, on acceptance, the length-matched study.

To reconstruct the retained Free comparison from the submitted evidence, prepare a fresh copy and run these stages on one assigned device. The script uses the saved rewrite data. Generated text can vary with hardware and software.

```bash
bash server/run_retained_free.sh prepare
bash server/run_retained_free.sh smoke
bash server/run_retained_free.sh run
bash server/run_retained_free.sh export
```
