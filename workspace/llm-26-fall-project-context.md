# Fudan NLP and LLMs project context

Historical course notes from November 14, 2026 (Asia/Shanghai). For the current project design, measured results and first steps on the company GPU server, start with the [current paper and GPU handoff](final-project/README.md). The [private workspace guide](README.md) describes how assignments and project files are now shared between computers.

## Course and workspace

This project supports Adrian's coursework for Fudan University's Fall 2026
NLP and LLMs course (CS40008.01), taught by Baojian Zhou. Class meets on
Wednesdays from 13:30 to 16:10 in HGX103 on the Handan campus, with the final
class on December 23. Lectures are in Chinese and course materials are in
English.

- [Public course repository](https://github.com/baojian/llm-26-fall) and
  [course website](https://baojian.github.io/llm-26-fall/).
- The outer Git checkout contains public course materials. The ignored
  `workspace/` directory contains Adrian's private work. Start with
  [workspace guidance](README.md), [course README](../README.md), and
  [repository instructions](../AGENTS.md).
- `workspace/assignments/` contains private A1 and A2 working copies.
  `workspace/notes/` contains quiz notes. `workspace/projects/` contains the
  written project proposal. `workspace/final-project/` contains the experiment
  implementation and local data. See the assignment handoff below for A1
  and A2.
- The imported `CLAUDE.md` has historical implementation notes. Its lecture
  inventory and early Lecture 01 merge cutoff are stale. The checkout has
  `pipeline/` and an existing pytest suite in `tests/`. Common commands are
  `uv sync`, `uv run python scripts/slides.py serve`, and
  `uv run python -m pytest`.

## Coursework and deadlines

Grades are split across quizzes (10%), three assignments (15% each), and the
individual project (45%). Undergraduate and master's students share the same
requirements and scoring. Submit graded work privately through eLearning.
Optional GitHub exercises follow the repository's post-deadline,
one-batch-per-task merge rules.

All submission deadlines below are 23:59 Asia/Shanghai.

| Item | Date or deadline | Details |
| --- | --- | --- |
| Individual project proposal | October 21 | One page. A local proposal PDF exists. |
| [A3: SFT, Reward Modeling, and PPO](https://github.com/baojian/llm-26-fall/blob/main/assignments/a3-sft-rm-ppo/README.md) | December 4 | Released November 13 (r2). GPT-2 post-training pipeline with an independent evaluation of reward optimization. |
| Individual project progress update | November 25 | Up to two pages. Include a working baseline, inspected examples, initial measurements, a controlled comparison, and the next experiment. |
| Final individual project submission | December 30 | ACL template, up to six main-text pages, unlimited references and appendices, code, and a concise experiment record. |

The local checkout predates the A3 release. Use the
[published schedule](https://github.com/baojian/llm-26-fall/blob/main/docs/schedule.md)
and released handout for dates and materials. The local schedule still has the
earlier December 2 A3 deadline.

## Assignment handoff

- **A1 report review.** The local submission ZIP has four report sections
  corresponding to the grading feedback. The design-choice section cites
  an ablation from a supplemental file outside the ZIP. The final values
  also appear in the packaged `results.json`, but the uniform-weight
  baselines needed to verify the comparison are missing. The handout asks
  for at least two numbers from `results.json`. The embeddings section
  gives little detail on how shared features help with unseen n-grams.
  These were the likely issues behind the two deductions. The imported
  conversation did not include the grader's rationale.
- **Future reports.** Match the current handout line by line, including its
  requested comparisons, evidence, limits, and disclosure. Use numbers from
  the required submitted results file when the handout specifies it. Explain
  the mechanism and tie it to an example or measurement from the run. Label
  instructor-provided and exploratory evidence, and describe AI assistance
  and personal checks based on what actually happened.
- **A2 finalization.** The [local results](assignments/a2-build-a-small-lm/results.json)
  record the October 24 held-out evaluation. Baseline loss was 3.7090 and
  deduplicated loss was 3.7103, so the small development-set gain did not
  carry over. Keep development results as the basis for decisions and
  preserve the existing final evaluation. The local ZIP passed its integrity
  check and all eight entries match their local files. It contains five
  Python files, the results, the [report](assignments/a2-build-a-small-lm/report.md)
  with AI-use disclosure, and `evidence/comparison.png`. The late-October
  [handout update](../assignments/a2-build-a-small-lm/README.md) allows up to
  20 MiB of optional evidence. Students who had already submitted could
  keep their existing submission. A2 upload remains unverified.
- **A2 diagnostics.** The fresh-process restart test historically passed
  with `OMP_NUM_THREADS=1` and failed by approximately `4.7e-10` with default
  threading. The [exploratory findings](assignments/a2-build-a-small-lm/outputs/extra/a2-exploration-findings.md)
  preserve the post-norm plateau and warmup probes, document repetition
  checks, and the longer-budget EOS check. Use the required runs for the
  assigned comparisons.

## Study notes

- The local notes cover Lectures 1–2 for [Quiz 1](notes/quiz-1-knowledge-guide.md),
  3–4 for [Quiz 2](notes/quiz-2-knowledge-guide.md), and 5–6 for
  [Quiz 3](notes/quiz-3-notes.md). When official coverage is unavailable, use
  the previous quiz's lecture through the lecture before the next quiz as a
  working estimate and label it as inferred.
- For private review notes, explain the topic from first principles in
  natural Chinese, starting with the intuition and then the formula and
  worked example. Read the slides and speaker notes, recompute numerical
  examples, and prioritize hand calculations and the conclusions supported
  by paper results. Use LaTeX for all math, including inline formulas, and
  basic commands when sharing in chat. Use short Python examples that show
  the execution order and omit setup details. Add material from follow-up
  chats when Adrian asks.
- The Quiz 3 practice set models a 15-minute quiz with four open questions.
  Keep a question's subparts together and put their combined solution
  immediately afterward. Include a formula reference and common mistakes.

## Adrian's individual project

**Do Longer Teaching Traces Make a Better Small Model?** The project asks
whether a Qwen3-0.6B-Base student learns more from longer mathematical
reasoning traces and whether shorter, verified traces improve accuracy at a
fixed response-token budget. The implementation uses LoRA supervised
fine-tuning with loss on response tokens.

- The four training conditions use long QwQ traces, public short Qwen2.5
  traces, verified shorter rewrites of the same long solutions, and final
  answers only. The untuned student is the baseline.
- Compare all four conditions on the same questions at equal example counts.
  Compare the three trace conditions under a common response-token budget.
  The long-versus-rewritten comparison controls the original solution source,
  while the rewrite can also change wording and reasoning details.
- The plan uses an independent development split to select the decoding limit
  and MATH-500 for held-out accuracy. It tracks generated length and distinct
  error types, including truncation and malformed answers.
- [Data preparation statistics](final-project/data/prepare_stats.json) record
  5,383 raw paired problems, 5,380 retained after filtering, a 200-problem
  development split, a 5,180-problem training pool, and a 500-problem test set.
- [Experiment README](final-project/README.md) documents data preparation,
  rewriting, training, evaluation, analysis, and the A100 workflow.
  Scripts and prepared data are present locally. The imported October 31
  handoff reports a two-problem rewrite, a check of dataset construction and
  response-only loss masking, one tiny LoRA training run, and a grader check
  on the 500 official answers. The training smoke test used the instruction
  model Qwen3-0.6B. The Base model run, full evaluation, analysis, and server
  scripts were still untested at the handoff. No completed run or evaluation
  artifacts were found in the local project directory.
- The October 31 session paused after Adrian reported the A100 was
  unavailable. Current availability is unverified. Once available, use the
  project scripts to stage data and code under `/root/fp`, set up the
  environment, and pilot Base-model training and evaluation on a small
  subset. Time the pilot before committing to the full run, then pull
  outputs before shutdown because this server path is ephemeral. The
  proposal estimates six GPU-hours on one GPU. The later session guessed
  three GPU-hours. Both figures are planning estimates.

## Remote workflow

- Edit source on the Mac and sync selected changes to the server. Keep local
  checks lightweight. Adrian specifically asked to stop running models on
  the Mac after the final-project smoke test made it too slow to use. Load,
  train, and evaluate those models on the server.
- The [A100 assignment workflow](remote/a100/README.md) describes the
  persistent course snapshot, environment checks, and result transfers.
  The final-project scripts use their own ephemeral `/root/fp` directory.
- The October VPN troubleshooting session restored `ssh fdu-a100-80g` with
  SakuraCat still connected by routing aTrust gateway and tunnel traffic
  through the physical network interface. The existing
  `~/Desktop/fix-vpn-routes.sh` reads the current physical gateway and has
  a `--dry-run` option. The historical procedure was to run the script
  before starting or signing back in to aTrust. Rebooting or changing
  networks can remove the static routes. A reset before the SSH banner was
  a network symptom during this incident. Current connectivity is unverified.

