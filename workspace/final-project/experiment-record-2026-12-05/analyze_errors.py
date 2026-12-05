"""Reproduce the final paired audit from the saved dec03 runtime and project data."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


def rows(files):
    return [json.loads(line) for f in files for line in f.read_text().splitlines() if line]


def grade(row, cap):
    if not row["finished"] or row["n_tokens"] > cap:
        return "truncated"
    return row["grade"]


def sample(ids, label, n):
    return sorted(ids, key=lambda i: hashlib.sha256(f"20261205/{label}/{i}".encode()).digest())[:n]


def load_run(files, refs):
    records = rows(files)
    assert [(r["id"], r["answer"]) for r in records] == [(r["id"], r["answer"]) for r in refs]
    return {r["id"]: r for r in records}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runtime", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    refs = rows([args.data / "test.jsonl"])
    ids = [r["id"] for r in refs]
    assert len(set(ids)) == len(refs) == 500
    addon = args.runtime / "length-match-dec05-v2"
    old = args.runtime / "evaluation"
    runs = {}
    for p in sorted((old / "eval").glob("*/test.jsonl")):
        runs[p.parent.name] = load_run([p], refs)
    assert len(runs) == 19
    for arm in ("public", "matched"):
        for seed in (1, 2, 3):
            name = f"{arm}-s{seed}"
            runs[name] = load_run(sorted((addon / "eval/test" / name).glob("*.jsonl")), refs)
    metrics = {}
    for name, run in runs.items():
        metrics[name] = {cap:dict(Counter(grade(r, cap) for r in run.values())) for cap in (3072,8192)}
        metrics[name]["mean_generated_tokens_at_3072"] = round(mean(min(r["n_tokens"],3072) for r in run.values()),1)
    pair_counts, majority_counts = Counter(), Counter()
    stable = {"public_only":[], "matched_only":[]}
    for i in ids:
        wins = Counter()
        for seed in (1,2,3):
            correct = {arm:grade(runs[f"{arm}-s{seed}"][i],3072)=="correct" for arm in ("public","matched")}
            wins.update(arm for arm, c in correct.items() if c)
            pair_counts[paired(correct["public"],correct["matched"])] += 1
        majority_counts[paired(wins["public"]>=2,wins["matched"]>=2)] += 1
        for arm, other in (("public","matched"),("matched","public")):
            if wins[arm]==3 and wins[other]==0:
                stable[arm+"_only"].append(i)
    assert sum(pair_counts.values())==1500 and sum(majority_counts.values())==500
    for arm in ("matched","public"):
        recorded = json.loads((addon / "results.json").read_text())["test-3072"]["seed_accuracy_pct"][arm]
        for seed, value in enumerate(recorded,1):
            assert abs(metrics[f"{arm}-s{seed}"][3072]["correct"]/5-value)<1e-8
    long_run = runs["eqex-long-s1"]
    truncated = [i for i in ids if grade(long_run[i],8192)=="truncated"]
    pool = {r["id"]:r for r in rows([args.data/"problems.jsonl"]) if r["split"]=="pool"}
    retained = [r["id"] for r in rows([addon/"data/sets/matched.jsonl"])]
    excluded = [r["id"] for r in rows([addon/"excluded.jsonl"])]
    assert len(retained)==len(set(retained)) and len(excluded)==len(set(excluded))
    assert set(retained).isdisjoint(excluded) and set(retained)|set(excluded)==set(pool)
    repetition = Counter()
    for seed in (1,2,3):
        for r in runs[f"eqex-long-s{seed}"].values():
            state = "finished" if r["finished"] else "truncated"
            lines = Counter(l.strip() for l in r["text"].splitlines() if len(l.strip()) >= 40)
            repetition[state] += 1
            if max(lines.values(), default=0) >= 5:
                repetition[state+"_with_repeated_line"] += 1
    keep = set(retained)
    ordered = sorted(pool, key=lambda i:(pool[i]["tokens"]["short"], i))
    bins = []
    for start in range(0,len(ordered),1295):
        chunk = ordered[start:start+1295]
        bins.append(dict(min_tokens=pool[chunk[0]]["tokens"]["short"],max_tokens=pool[chunk[-1]]["tokens"]["short"],
                         n=len(chunk),retained=sum(i in keep for i in chunk)))
    audit = dict(long_output_repetition_at_8192=repetition, retention_by_target_length_quartile=bins, primary_cap=3072, metrics_by_run=metrics, paired_question_seed_counts=pair_counts,
                 paired_majority_correct_question_counts=majority_counts,
                 unanimous_discordance_counts={k:len(v) for k,v in stable.items()},
                 case_ids={k:sample(v,k,3) for k,v in stable.items()},
                 truncated_long_seed1_case_ids=sample(truncated,"long_at_8192",3),
                 training_case_ids=sample(retained,"retained_training",2),
                 target_tokens_median={k:median(pool[i]["tokens"]["short"] for i in subset)
                                       for k,subset in (("retained",retained),("excluded",excluded))})
    args.output.write_text(json.dumps(audit,indent=2,sort_keys=False,ensure_ascii=False)+"\n")


def paired(public, matched):
    if public and matched:
        return "both_correct"
    if public:
        return "public_only"
    return "matched_only" if matched else "both_incorrect"


if __name__ == "__main__":
    main()
