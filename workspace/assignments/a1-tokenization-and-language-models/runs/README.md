# A1 run records

The assignment implementation, fixed data, public tests, and private edge-case
tests remain in the copied handout directory. `results.json` is written beside
`a1/` by the required evaluation entry point. Dated run folders keep the
environment record and console logs separate from the submission files.

The compute copy runs in a temporary directory on `fdu-llm`; completed logs,
results, supplemental experiments, and the selected neural checkpoint are
copied back into this ignored local workspace. The provider instance is stopped
after the copy and integrity checks. The submission packager uses an explicit
allowlist and excludes these run records and model weights.

`2026-09-30/runtime-baseline.json` and `baseline-results.json` preserve the
original three-epoch run. The extended run record, full output, tests, and
supplemental results document the EM ablation, context-matched order-4 model,
dev-set sparsity, fixed-seed trigram samples, and the early-stopped neural run.

The final audit corrected floor-only MLE scoring for unseen histories and
short-history slicing. `final-audit.json` and `final-audit.log` record a fresh
evaluation of both corpora, all 17,631 document round trips, reproduced samples,
and the saved neural checkpoint. `tests-final.log` records 25 passing tests,
including three additional regression tests; `checkpoint-dev-validation.json`
checks that the saved weights reproduce the minimum development loss.
`submission-ready-checks.json` records the seven required files, official
schema/report checks, and hashes matched between the server and local copies.
`before-final-audit-results.json` and `before-final-audit-report.md` preserve
the preceding values; the root `results.json` and `report.md` contain the
corrected final results. The official packager created `a1-26210980043.zip`; integrity and all seven
archived files were verified. An identical copy is in the local Downloads
folder for the student to upload manually to eLearning.
