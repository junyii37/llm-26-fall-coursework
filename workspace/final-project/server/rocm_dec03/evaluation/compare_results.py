import collections
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
protocol = json.loads((root / "dev_limit_frozen.json").read_text())
limit = int(protocol["chosen"])
manifest = json.loads((root / "manifest.json").read_text())
runs = sorted(p.parent.name for p in (root / "eval").glob("*/test.jsonl"))
assert len(runs) == 19
results = {}
grade_counts = {}
for split, count in (("dev", 200), ("test", 500)):
    data = {}
    question_ids = None
    for run in runs:
        rows = [json.loads(line) for line in (root / "eval" / run / (split + ".jsonl")).read_text().splitlines()]
        ids = [row["id"] for row in rows]
        assert len(set(ids)) == len(ids) == count
        if question_ids is None:
            question_ids = ids
        assert question_ids == ids
        grades = ["truncated" if not r["finished"] or r["n_tokens"] > limit else r["grade"] for r in rows]
        data[run] = np.array([g == "correct" for g in grades], dtype=float)
        if split == "test":
            grade_counts[run] = collections.Counter(grades)
    results[split] = data

def keys(regime, condition):
    if condition == "base":
        return ["base"] * 3
    if regime == "eqtok" and condition == manifest["budget_condition"]:
        regime = "eqex"
    return [f"{regime}-{condition}-s{s}" for s in (1,2,3)]

def matrix(regime, condition, split):
    return np.stack([results[split][k] for k in keys(regime, condition)])

# Resample the same test questions for every condition and seed. This interval
# conditions on the three trained seeds, retaining dependencies across their predictions.
rng = np.random.default_rng(20261203)
indices = rng.integers(0,500,(10000,500),dtype=np.int16)
comparisons = {}
for regime in ("eqex","eqtok"):
    for left,right in (("rewrite","long"),("rewrite","short"),("short","long"),("long","base"),("short","base"),("rewrite","base")):
        diffs = matrix(regime,left,"test") - matrix(regime,right,"test")
        per_q = diffs.mean(axis=0)
        boot = per_q[indices].mean(axis=1)*100
        comparisons[f"{regime}:{left}-{right}"] = dict(
            difference_pp=round(per_q.mean()*100,3),
            paired_question_bootstrap_95_pp=np.percentile(boot,[2.5,97.5]).round(3).tolist(),
            seed_differences_pp=(diffs.mean(axis=1)*100).round(2).tolist())
groups = {}
for regime in ("eqex","eqtok"):
    for cond in (("long","short","rewrite","answer","base") if regime=="eqex" else ("long","short","rewrite")):
        preds = matrix(regime,cond,"test")
        counts = [grade_counts[k] for k in keys(regime,cond)]
        groups[f"{regime}:{cond}"] = dict(
            test_seed_accuracy_pct=(100*preds.mean(axis=1)).round(2).tolist(),
            test_mean_pct=round(100*preds.mean(),3),
            test_seed_sd_pp=round(100*preds.mean(axis=1).std(ddof=1),3),
            dev_mean_pct=round(100*matrix(regime,cond,"dev").mean(),3),
            truncated_pct=round(sum(c["truncated"] for c in counts)/15,3),
            malformed_pct=round(sum(c["malformed"] for c in counts)/15,3))
payload=dict(chosen=limit,groups=groups,comparisons=comparisons,interval_method="paired question bootstrap; 10000 draws over 500 questions; conditional on the three seeds")
(root/"paired_comparisons.json").write_text(json.dumps(payload,indent=2)+"\n")
print(json.dumps(payload))
