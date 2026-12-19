"""Reconstruct masked case sheets and check the follow-up analysis on CPU."""
import argparse
import csv
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAP = 3072
SEEDS = (1, 2, 3)
ARMS = ("free", "matched")
SEEN = {"test/number_theory/132.json", "test/prealgebra/1924.json"}
LABELS = ("calculation", "reasoning", "omission", "reporting", "sound", "unclear")


def digest(*items):
    return hashlib.sha256("|".join(map(str, items)).encode()).hexdigest()


def load():
    problems = {r["id"]: r["problem"] for r in map(json.loads, (ROOT / "data/test.jsonl").read_text().splitlines())}
    paths = {
        "free": (HERE / "retained-free-evidence.tar.gz", "runs/free-s{}/eval/test/"),
        "matched": (ROOT / "experiment-record-2026-12-05/report-evidence.tar.gz",
                    "length-match-dec05-v2/eval/test/matched-s{}/"),
    }
    runs = {}
    for arm, (path, prefix) in paths.items():
        groups = {s: {} for s in SEEDS}
        with tarfile.open(path, "r|gz") as tar:
            for entry in tar:
                if not entry.isfile() or not entry.name.endswith(".jsonl"):
                    continue
                for s, group in groups.items():
                    if entry.name.startswith(prefix.format(s)):
                        for line in tar.extractfile(entry):
                            row = json.loads(line)
                            if row["id"] in group:
                                raise ValueError("Duplicate prediction")
                            group[row["id"]] = row
        if len(problems) != 500 or any(set(g) != set(problems) for g in groups.values()):
            raise ValueError("Unexpected test coverage")
        runs[arm] = groups
    return problems, runs


def finished(row, cap):
    return row["finished"] and row["n_tokens"] <= cap


def select(problems, runs):
    """Draw four paired disagreements per seed and direction before masking."""
    selected = []
    for s in SEEDS:
        for winner in ARMS:
            eligible = []
            for q in problems:
                pair = {a: runs[a][s][q] for a in ARMS}
                if q in SEEN or not all(finished(r, CAP) for r in pair.values()):
                    continue
                if [a for a in ARMS if pair[a]["grade"] == "correct"] == [winner]:
                    eligible.append(q)
            if len(eligible) < 4:
                raise ValueError("Too few eligible pairs")
            selected.extend((s, q) for q in sorted(eligible, key=lambda q: digest("sample", s, q))[:4])
    for i, (s, q) in enumerate(sorted(selected, key=lambda t: digest("order", *t)), 1):
        order = sorted(ARMS, key=lambda a: digest("side", s, q, a))
        for side, arm in zip("AB", order):
            yield f"{i:02d}{side}", s, q, arm, runs[arm][s][q]


def masked(problems, selected):
    return [{"case": cid, "problem": problems[q], "response": row["text"]}
            for cid, _, q, _, row in selected]


def sensitivity(problems, runs, cap=CAP):
    scores = {}
    for a in ARMS:
        scores[a] = np.array([[int(finished(runs[a][s][q], cap) and runs[a][s][q]["grade"] == "correct")
                               for q in problems] for s in SEEDS])
    delta = scores["matched"] - scores["free"]
    draws = np.random.default_rng(20261203).integers(0, len(problems), size=(10000, len(problems)))
    output = []
    for omit in (None, *SEEDS):
        effect = delta[[s != omit for s in SEEDS]].mean(axis=0)
        low, high = np.percentile(effect[draws].mean(axis=1) * 100, [2.5, 97.5])
        output.append(dict(omit=omit, gain=round(float(effect.mean() * 100), 4),
                           low=round(float(low), 4), high=round(float(high), 4)))
    return output


def reviewed_cases(problems, cases, labels):
    """Link each judgment to the exact problem and response shown during masking."""
    if len(cases) != len(labels) or len({r["case"] for r in labels}) != len(labels):
        raise ValueError("Missing or repeated review label")
    linked = []
    for (cid, s, q, arm, row), label in zip(cases, labels):
        if label["case"] != cid or label["sha256"] != digest(problems[q], row["text"]):
            raise ValueError(f"Masked text mismatch in {cid}")
        if label["label"] not in LABELS or not label["check"].strip():
            raise ValueError(f"Invalid annotation in {cid}")
        linked.append(dict(case=cid, seed=s, question=q, condition=arm,
                           grade=row["grade"], label=label["label"]))
    return linked


def summarize(problems, runs, cases):
    with (HERE / "review-labels.csv").open(encoding="utf-8", newline="") as f:
        linked = reviewed_cases(problems, cases, list(csv.DictReader(f)))
    totals = {}
    for arm in (*ARMS, "both"):
        totals[arm] = {}
        for credit in (True, False):
            counts = Counter(r["label"] for r in linked
                             if (arm == "both" or r["condition"] == arm) and (r["grade"] == "correct") == credit)
            totals[arm]["credited" if credit else "uncredited"] = {k: counts[k] for k in LABELS}
    return {
        "distinct_questions": len({r["question"] for r in linked}),
        "pairs": len(linked) // 2,
        "labels_by_credit": totals,
        "seed_sensitivity_pp": {str(cap): sensitivity(problems, runs, cap) for cap in (CAP, 4096, 8192)},
        "key": linked,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--masked", action="store_true", help="Emit just the masked prompts and responses as JSONL")
    mode.add_argument("--json", action="store_true", help="Emit the reconstructed summary and key as JSON")
    args = cli.parse_args()
    problems, runs = load()
    cases = list(select(problems, runs))
    if args.masked:
        for item in masked(problems, cases):
            print(json.dumps(item, ensure_ascii=False))
    else:
        result = summarize(problems, runs, cases)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            if result != json.loads((HERE / "review-summary.json").read_text()):
                raise ValueError("Review summary differs from the evidence")
            print("Verified masked case identities, annotation counts and seed sensitivity at three limits.")
