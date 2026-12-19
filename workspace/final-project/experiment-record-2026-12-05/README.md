# Evidence for the MATH-500 experiments

[Paper](../final-report/final-report-Junyi-He.pdf) · [Experiment record](../final-report/experiment-record.md) · [Case notes](experimental-results.md) · [Prediction archive](report-evidence.tar.gz)

This archive covers the base, the 18 primary adapters and the six public and matched follow-up adapters. The [retained free control](../experiment-record-retained-free/README.md) adds three adapters in a separate archive.

## Recompute the main results

Run `python3 experiment-record-2026-12-05/audit.py` from the project or extracted submission root. The default check reads saved grades with Python 3.10+. With NumPy installed the command also computes paired intervals. Add `--regrade` with Math-Verify 0.9.0 to score the text again and verify the final answers in both rewrite sets. The original scoring rule accepts the last boxed answer on a completed response.

- [Primary paired estimates](main_paired_results.json) include accuracy by seed and uncertainty conditional on the trained models. [Per-run CSV](main_runs.csv) also includes response-token budgets and output lengths. [Figure](acc_vs_tokens.pdf) uses these rows.
- [Length-matched estimates](length_matched_results.json) use **matched minus public**. The paper reports the public lead with the sign and interval endpoints reversed.
- [Error analysis](analyze_errors.py) produces [counts and deterministic case IDs](error_audit.json). The [extended audit](audit.py) adds completion counts, held-out seeds, split sensitivity and the change between paired gaps. In its cells, the first letter denotes the left model and the second denotes the right. C means correct, W means finished without credit and T means unfinished or over the scoring cap. Differences in the completion analysis use right minus left.

## Trace a question in the archive

The [prepared problems](../data/problems.jsonl) contain the long and public short solutions. The [test questions](../data/test.jsonl) have their own references. All paths below are relative to the extracted evidence tarball.

| Evidence | Location |
|---|---|
| Base and primary predictions | `evaluation/eval/<run>/{dev,test}.jsonl` |
| Training allocation and frozen development rule | `evaluation/manifest.json`, `evaluation/dev_limit_frozen.json` |
| Free rewrites | `main/data/rewrites.jsonl` |
| Retained IDs, responses and exclusions | `length-match-dec05-v2/data/sets/matched.jsonl`, `length-match-dec05-v2/excluded.jsonl` |
| Follow-up predictions | `length-match-dec05-v2/eval/<split>/<public or matched>-s<seed>/<batch>.jsonl` |
| Length-control attempts | Both `pilot/` directories and `length-match-dec05-v2/formal/` |
| Training logs | `main/outputs/runs/` and `length-match-dec05-v2/outputs/runs/` |

Each prediction includes the ID, reference answer, generated text, token count, completion flag and grade. A correct output longer than 3,072 receives no credit at the primary limit. The original generations extend to 8,192 tokens.
