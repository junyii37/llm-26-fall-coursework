"""Offline analysis of the submitted predictions. Reads a project directory or its ZIP.

Use Python 3.10+. NumPy is optional for the question bootstrap. Pass --regrade
with math-verify==0.9.0 to check the grades and both sets of rewrites from text.
The held-out-seed analysis and the difference of gaps are exploratory.
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import statistics
import tarfile
import zipfile
from contextlib import nullcontext
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

REC = "experiment-record-2026-12-05/"
MATCH = "length-match-dec05-v2/"
SEEDS = (1, 2, 3)
CAPS = (512, 1024, 1536, 2048, 3072, 4096, 6144, 8192)
ARMS = ("eqex-long", "eqex-rewrite", "eqex-short", "eqex-answer",
        "eqtok-long", "eqtok-short", "public", "matched")


def read_rows(data):
    return [json.loads(line) for line in data.decode("utf8").splitlines() if line]


def last_box(text):
    at = max(text.rfind(r"\boxed"), text.rfind(r"\fbox"))
    start = text.find("{", at) if at >= 0 else -1
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[start + 1:i]
    return None


@lru_cache(None)
def equivalent(gold, pred):
    if pred is None:
        return False
    if pred.strip() == gold.strip():
        return True
    from math_verify import parse, verify
    try:
        return bool(verify(parse(r"$\boxed{" + gold + "}$"), parse(r"$\boxed{" + pred + "}$")))
    except Exception:
        return False


def grade(row):
    if not row["finished"]:
        return "truncated"
    pred = last_box(row["text"])
    if pred is None:
        return "malformed"
    return "correct" if equivalent(row["answer"], pred) else "wrong"


def state(row, cap):
    if not row["finished"] or row["n_tokens"] > cap:
        return "T"
    return "C" if row["grade"] == "correct" else "W"


def repeats(text):
    lines = Counter(s.strip() for s in text.splitlines() if len(s.strip()) >= 40)
    return max(lines.values(), default=0) >= 5


def pct(n, d):
    return round(100 * n / d, 5)


def bootstrap(per_question):
    """Resample questions, preserving seeds and conditions. Each entry is (numerator, denominator)."""
    try:
        import numpy as np
    except ImportError:
        return None
    a, b = np.asarray(per_question, dtype=np.int16).T
    rng = np.random.default_rng(20261203)
    ix = rng.integers(0, len(a), (10000, len(a)))
    est = a[ix].sum(1) / b[ix].sum(1)
    return (100 * np.quantile(est, [0.025, 0.975])).round(5).tolist()


def compare(runs, cap, left, right, ci=False):
    # C = correct, W = completed without credit, T = unfinished or over cap.
    # All differences use right minus left. Each test ID always contributes all seeds.
    table = Counter()
    by_seed = [Counter() for _ in SEEDS]
    held = [Counter() for _ in SEEDS]
    contributions = defaultdict(list)
    repeated_recoveries = 0
    for q in range(len(runs[left + "-s1"])):
        pairs = []
        for s in SEEDS:
            x, y = (runs[f"{k}-s{s}"][q] for k in (left, right))
            cell = state(x, cap) + state(y, cap)
            table[cell] += 1
            by_seed[s - 1][cell] += 1
            pairs.append(cell)
            if cap == 8192 and cell == "TC" and repeats(x["text"]):
                repeated_recoveries += 1
        selected = []
        for i, p in enumerate(pairs):
            if all("T" not in pairs[j] for j in range(3) if j != i):
                selected.append(p)
                held[i][p] += 1
        n = sum((p[1] == "C") - (p[0] == "C") for p in selected)
        contributions["held"].append((n, len(selected)))
        contributions["both"].append((pairs.count("WC") - pairs.count("CW"), 3))
        contributions["one"].append((pairs.count("TC") - pairs.count("CT"), 3))

    def counts(t):
        return dict(n=sum(t.values()), left_correct=sum(v for k, v in t.items() if k[0] == "C"),
                    right_correct=sum(v for k, v in t.items() if k[1] == "C"),
                    left_truncated=sum(v for k, v in t.items() if k[0] == "T"),
                    right_truncated=sum(v for k, v in t.items() if k[1] == "T"))

    both = counts({k: v for k, v in table.items() if "T" not in k})
    joint = table["WC"] - table["CW"]
    single = table["TC"] - table["CT"]
    total = counts(table)
    assert joint + single == total["right_correct"] - total["left_correct"]
    result = dict(left=left, right=right, cap=cap, cells=dict(sorted(table.items())),
                  overall=total, both_finished=both, overall_pp=pct(joint + single, total["n"]),
                  both_contribution_pp=pct(joint, total["n"]), single_contribution_pp=pct(single, total["n"]),
                  by_seed=[dict(both=t["WC"] - t["CW"], single=t["TC"] - t["CT"]) for t in by_seed])
    if cap == 8192:
        result["repeated_left_in_TC"] = repeated_recoveries
    if ci:
        result["held_out_seed"] = counts(sum(held, Counter()))
        result["held_out_by_seed"] = [counts(t) for t in held]
        result["distinct_held_out_questions"] = sum(d > 0 for _, d in contributions["held"])
        result["intervals_pp"] = {k: bootstrap(v) for k, v in contributions.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--regrade", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    out = {}
    packed = args.source.is_file()
    with (zipfile.ZipFile(args.source) if packed else nullcontext()) as z:
        if packed:
            assert z.testzip() is None and len(set(z.namelist())) == len(z.namelist())
            out["zip_sha256"] = hashlib.sha256(args.source.read_bytes()).hexdigest()
            out["zip_entries"] = len(z.namelist())

        def read(name):
            return z.read(name) if packed else (args.source / name).read_bytes()

        train = read_rows(read("data/problems.jsonl"))
        test = read_rows(read("data/test.jsonl"))
        clock = Counter()
        for item in csv.DictReader(io.StringIO(read("final-report/generation-timings.csv").decode())):
            clock[item["phase"]] += float(item["single_gpu_batch_seconds"]) / 3600
        with tarfile.open(fileobj=io.BytesIO(read(REC + "report-evidence.tar.gz")), mode="r:gz") as arc:
            files = {m.name: arc.extractfile(m).read() for m in arc if m.isfile()}
        expected = json.loads(read(REC + "main_paired_results.json"))
        follow = json.loads(read(REC + "length_matched_results.json"))
    pool = {r["id"]: r for r in train if r["split"] == "pool"}
    dev = [r for r in train if r["split"] == "dev"]
    assert (len(pool), len(dev), len(test)) == (5180, 200, 500)
    norm = lambda r: "".join(r["problem"].split())
    ids = defaultdict(list)
    for r in train + test:
        ids[norm(r)].append([r.get("split", "test"), r["id"]])
    out["whitespace_duplicates"] = [v for v in ids.values() if len(v) > 1]
    pool_texts = set(map(norm, pool.values()))
    assert not set(map(norm, test)).intersection(map(norm, train))
    clean = [i for i, r in enumerate(dev) if norm(r) not in pool_texts]
    logs = [json.loads(v) for k, v in files.items() if k.endswith("/train_log.json")]
    assert len(logs) == 24
    manifest = json.loads(files["evaluation/manifest.json"])
    matched = json.loads(files[MATCH + "manifest.json"])
    for l in logs:
        k = l["args"]["set"]
        meta = manifest["sets"][k] if k in manifest["sets"] else {
            "n": matched["n"], "response_tokens": matched["tokens"][k]}
        assert l["n_examples"] == meta["n"] and l["trained_response_tokens"] == 2 * meta["response_tokens"]
        assert len(l["log"]) == l["steps"] == 2 * math.ceil(meta["n"] / 32)
        assert all(math.isfinite(x["loss"]) and math.isfinite(x["grad_norm"]) for x in l["log"])
    clock["sft"] = sum(l["wall_seconds"] for l in logs) / 3600
    out["gpu_hours"] = {k: round(v, 6) for k, v in clock.items()}
    out["total_gpu_hours"] = round(sum(clock.values()), 6)
    out["peak_GB"] = max(l["peak_mem_gb"] for l in logs)
    free = read_rows(files["main/data/rewrites.jsonl"])
    formal = [x for p, buf in files.items() if p.startswith(MATCH + "formal/") for x in read_rows(buf)]
    kept = [x for x in formal if x["rewrite"]]
    assert len(free) == len(formal) == len(pool) and len(kept) == matched["n"]
    for data in (free, formal):
        assert {x["id"] for x in data} == set(pool)
    for r in itertools.chain(free, kept):
        ref = pool[r["id"]]
        assert r["tokens"] < ref["tokens"]["long"]
        if args.regrade:
            assert equivalent(ref["answer"], last_box(r["rewrite"])), r["id"]
    for r in kept:
        assert r["target"] == pool[r["id"]]["tokens"]["short"]
        assert 85 * r["target"] <= 100 * r["tokens"] <= 115 * r["target"]
        assert r["attempts"][-1]["finished"]
    out["rewrites"] = dict(first_try=sum(x["attempts"] == 1 for x in free), kept=len(kept),
        infeasible=sum(x["low"] > x["high"] for x in formal), tokens=sum(x["tokens"] for x in kept),
        target=sum(x["target"] for x in kept), median_relative_error=statistics.median(
            abs(x["tokens"] - x["target"]) / x["target"] for x in kept))
    out["training_repetition"] = {k: sum(repeats(r[k]) for r in pool.values()) for k in ("long", "short")}
    out["training_repetition"]["rewrite"] = sum(repeats(r["rewrite"]) for r in free)

    checked = 0
    for split, refs in (("dev", dev), ("test", test)):
        runs = {name.split("/")[2]: read_rows(buf) for name, buf in files.items()
                if name.startswith("evaluation/eval/") and name.endswith("/" + split + ".jsonl")}
        primary = sorted(set(runs) - {"base"})
        assert len(primary) == 18
        for name in ("public", "matched"):
            for s in SEEDS:
                key = f"{name}-s{s}"
                prefix = MATCH + "eval/" + split + "/" + key + "/"
                runs[key] = [r for p in sorted(files) if p.startswith(prefix) for r in read_rows(files[p])]
        for k, data in runs.items():
            assert [(x["id"], x["answer"]) for x in data] == [(x["id"], x["answer"]) for x in refs], k
            assert all(r["finished"] == (r["grade"] != "truncated") for r in data)
            if args.regrade:
                for r in data:
                    assert grade(r) == r["grade"], (split, k, r["id"])
            checked += len(data)
        if split == "dev":
            frozen = json.loads(files["evaluation/dev_limit_frozen.json"])
            for k in primary:
                for cap in CAPS:
                    assert sum(state(r, cap) == "C" for r in runs[k]) == frozen["counts"][k][str(cap)]
            for label, keep in (("original", range(len(refs))), ("without_overlap", clean)):
                loss = {c: max(sum(runs[k][i]["grade"] == "correct" and runs[k][i]["n_tokens"] > c
                                   for i in keep) for k in primary) for c in CAPS}
                out[label] = dict(n=len(keep), max_dev_loss=loss,
                                  two_answers=min(c for c in CAPS if loss[c] <= 2),
                                  one_percent=min(c for c in CAPS if 100 * loss[c] <= len(keep)))
            assert out["original"]["two_answers"] == frozen["chosen"]
        out[split] = {}
        if split == "test":
            out["base_malformed"] = sum(r["grade"] == "malformed" and r["n_tokens"] <= 3072 for r in runs["base"])
            out["long_repetition_8192"] = sum(repeats(r["text"]) for s in SEEDS for r in runs[f"eqex-long-s{s}"])
        for cap in (3072, 4096, 8192):
            def scores(arm):
                return [[int(state(r, cap) == "C") for r in runs[f"{arm}-s{s}"]] for s in SEEDS]
            totals = {a: [sum(v) for v in scores(a)] for a in ARMS}
            means = {a: pct(sum(t), 3 * len(refs)) for a, t in totals.items()}
            means["base"] = pct(sum(state(r, cap) == "C" for r in runs["base"]), len(refs))
            if cap != 4096:
                sd = follow[f"{split}-{cap}"]["seed_accuracy_pct"]
                for a in ("matched", "public"):
                    assert all(abs(pct(n, len(refs)) - m) < 1e-7 for n, m in zip(totals[a], sd[a]))
            if split == "test" and cap == 3072:
                for a in ARMS[:-2]:
                    assert [pct(x, 500) for x in totals[a]] == expected["groups"][a.replace("-", ":")]["test_seed_accuracy_pct"]
            data = dict(accuracy_pct=means, counts=totals)
            if cap != 4096:
                data["long_to_rewrite"] = compare(runs, cap, "eqex-long", "eqex-rewrite", split == "test")
                data["equal_tokens_long_to_rewrite"] = compare(runs, cap, "eqtok-long", "eqex-rewrite")
                data["matched_to_public"] = compare(runs, cap, "matched", "public")
                if split == "test":
                    series = [scores(k) for k in ("eqex-short", "eqex-rewrite", "public", "matched")]
                    gap = [[sum(v[i] for v in arm) for arm in series] for i in range(len(refs))]
                    diff = [(a - b - c + d, 3) for a, b, c, d in gap]
                    data["gap_change"] = dict(full_gap_minus_retained_gap_pp=pct(sum(x for x, _ in diff), 1500),
                                              paired_95_pp=bootstrap(diff))
            out[split][cap] = data
    out["predictions_checked"] = checked
    out["math_verify_regraded"] = args.regrade
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
