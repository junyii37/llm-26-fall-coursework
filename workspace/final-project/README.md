# Solution Length, Completion, and Accuracy in Math Distillation

**Junyi He · CS40008.01 · Fall 2026**

[Paper](final-report/final-report-Junyi-He.pdf) · [Submission ZIP](final-report/final-project-Junyi-He.zip) · [Experiment record](final-report/experiment-record.md) · [Reviewer guide](SUBMISSION.md)

On the same 5,180 training questions, free rewrites improved MATH-500 accuracy by **16.07 points** over long solutions. The student finished many more answers. On 4,051 retained questions, a longer, length-matched rewrite improved accuracy by **3.00 points** over the free rewrite (paired 95% interval 0.27 to 5.73). It finished fewer answers, yet gained 51 correct responses on jointly completed pairs and lost six on pairs with one completion.

The paper and ZIP include the base model, all 27 trained adapters' results and 19,600 predictions. The main analysis holds training questions or supervised tokens fixed. The two follow-ups investigate the rewrite strategy and selection of training questions. The retained comparison keeps question order and optimizer steps fixed while changing instructions, content and the number of supervised tokens.

## Evidence

- [Primary study and length-matched follow-up](experiment-record-2026-12-05/README.md) cover 17,500 predictions and the development-based scoring limit.
- [Retained-question control](experiment-record-retained-free/README.md) adds 2,100 predictions, 69 timed batches and a [paired analysis](experiment-record-retained-free/analysis.md). The [GPU protocol](gpu-plan.md) preserves the run sequence.
- [Masked review and seed sensitivity](experiment-record-retained-free/analysis.md#masked-review-of-completed-responses) link 48 judgments to the saved responses and compare the results after omitting each training seed.
- The [proposal](../projects/proposal-何俊懿-26210980043.pdf) and [progress report](progress-2026-11-25/progress-report-Junyi-He.pdf) document the initial hypotheses and evaluation pilot.

## Verification and packaging

Follow the [offline checks](final-report/experiment-record.md#offline-check) from this directory or an extracted submission. No model weights or server connection are needed for regrading. To update the submission from a repository checkout, [rebuild the paper](final-report/experiment-record.md#rebuild-the-paper), then run `python3 final-report/build_submission.py` here. The packager uses an explicit file list and verifies the resulting archive against the sources.
