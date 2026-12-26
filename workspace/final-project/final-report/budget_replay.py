"""Rescore archived completions under output limits. No decoding or model selection."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "experiment-record-2026-12-05/report-evidence.tar.gz"
CONTROL = ROOT / "experiment-record-retained-free/retained-free-evidence.tar.gz"
SOURCES = {
    ORIGINAL: "e518342d9b165c0f3abbe33f6601454726065dfcebaae2eccd9a3170667cafd1",
    CONTROL: "04629d66b4a6430c97bd2185e867acc405b8f5ebc5a44d1baa54f5f387ef3599",
}
ARMS = ("free", "matched", "public")
SEEDS = (1, 2, 3)
CAPS = (256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192)
DRAWS = 10_000
BOOT_SEED = 20261203


def matrices(group, ids):
    """Align by ID. Rows are training seeds, columns are evaluation questions."""
    if any(set(rows) != set(ids) for rows in group) or len(ids) != len(set(ids)):
        raise ValueError("Question sets differ")
    times = np.array([[g[q]["n_tokens"] for q in ids] for g in group])
    finished = np.array([[g[q]["finished"] for q in ids] for g in group])
    correct = np.array([[g[q]["grade"] == "correct" for q in ids] for g in group])
    if (not np.issubdtype(times.dtype, np.integer) or finished.dtype != bool
            or (times < 0).any() or (times > 8192).any() or (correct & ~finished).any()):
        raise ValueError("Inconsistent saved length, completion flag or grade")
    return times, finished, correct


def load():
    runs = {}
    for path, digest in SOURCES.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected evidence version: {path.name}")
        prefixes = {}
        for split in ("test", "dev"):
            for seed in SEEDS:
                for arm in (("free",) if path == CONTROL else ("matched", "public")):
                    name = f"{arm}-s{seed}"
                    folder = (f"runs/{name}/eval/{split}" if arm == "free"
                              else f"length-match-dec05-v2/eval/{split}/{name}")
                    prefixes[folder] = runs[split, arm, seed] = {}
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                folder, _, name = member.name.rpartition("/")
                if folder not in prefixes or not name.endswith(".jsonl"):
                    continue
                group = prefixes[folder]
                for line in archive.extractfile(member):
                    row = json.loads(line)
                    if row["id"] in group:
                        raise ValueError(f"Duplicate ID in {folder}")
                    group[row["id"]] = row
    result = {}
    for split, n in (("test", 500), ("dev", 200)):
        ids = sorted(runs[split, "free", 1])
        if len(ids) != n:
            raise ValueError(f"Expected {n} questions in {split}")
        result[split] = {arm: matrices([runs[split, arm, s] for s in SEEDS], ids) for arm in ARMS}
    return result


def score(data, cap):
    lengths, done, correct = data
    finished = done & (lengths <= cap)
    return finished, (finished & correct).astype(np.int8)


def estimate(delta, draws):
    """One draw of a question carries its three seeds at both limits in both arms."""
    grouped = delta.sum(axis=0, dtype=np.int16)
    paired = grouped[draws].sum(axis=1) * (100 / delta.size)
    ci = np.quantile(paired, [0.025, 0.975])
    return dict(net=int(delta.sum()), pp=round(float(delta.mean() * 100), 6),
                ci_pp=ci.round(6).tolist(), seed_net=delta.sum(axis=1).tolist())


def analyze(data):
    n = data["free"][0].shape[1]
    draws = np.random.default_rng(BOOT_SEED).integers(n, size=(DRAWS, n))
    rows, diffs = {}, {}
    for cap in CAPS:
        scored = {arm: score(data[arm], cap) for arm in ARMS}
        row = {}
        for arm, (done, correct) in scored.items():
            row[arm] = dict(finished=int(done.sum()), correct=int(correct.sum()),
                            accuracy=round(float(100 * correct.mean()), 6),
                            mean_tokens=round(float(np.where(done, data[arm][0], cap).mean()), 6))
        done_m, m = scored["matched"]
        done_f, f = scored["free"]
        delta = diffs[cap] = m - f
        row["matched_minus_free"] = dict(
            **estimate(delta, draws), both_net=int(delta[done_m & done_f].sum()),
            one_net=int(delta[done_m ^ done_f].sum()))
        rows[str(cap)] = row
    return dict(questions=n, caps=rows,
                change_512_to_3072=estimate(diffs[3072] - diffs[512], draws))


def rewrite_counts():
    """Count rejected targets that still produced at least one verified final answer."""
    with tarfile.open(ORIGINAL, "r|gz") as archive:
        rows = [row for member in archive if member.name.startswith("length-match-dec05-v2/formal/")
                and member.name.endswith(".jsonl")
                for row in map(json.loads, archive.extractfile(member))]
    if len({row["id"] for row in rows}) != len(rows) or len(rows) != 5180:
        raise ValueError("Expected one length-control record per training problem")
    kept = [row for row in rows if row["rewrite"]]
    first = sum(len(row["attempts"]) == 1 for row in kept)
    return dict(kept=len(kept), first=first, retries=len(kept) - first,
                infeasible=sum(row["low"] > row["high"] for row in rows),
                excluded_with_valid_answer=sum(
                    any(a["valid_answer"] for a in row["attempts"]) for row in rows if not row["rewrite"]))


def equal_token_check():
    """Compare the original Public short and Free runs under the primary token budget."""
    runs = {}
    sources = {"free": "eqex-rewrite", "public": "eqtok-short"}
    with tarfile.open(ORIGINAL, "r:gz") as archive:
        for arm, run in sources.items():
            for seed in SEEDS:
                name = f"evaluation/eval/{run}-s{seed}/test.jsonl"
                rows = {r["id"]: r for r in map(json.loads, archive.extractfile(name))}
                if len(rows) != 500:
                    raise ValueError(f"Missing primary test questions in {name}")
                runs[arm, seed] = rows
    ids = sorted(runs["free", 1])
    data = {arm: matrices([runs[arm, seed] for seed in SEEDS], ids) for arm in sources}
    draws = np.random.default_rng(BOOT_SEED).integers(len(ids), size=(DRAWS, len(ids)))
    caps, gaps = {}, {}
    for limit in (512, 3072):
        free = score(data["free"], limit)[1]
        public = score(data["public"], limit)[1]
        gaps[limit] = public - free
        caps[str(limit)] = dict(free_correct=int(free.sum()), public_correct=int(public.sum()),
                                public_minus_free=estimate(gaps[limit], draws))
    return dict(runs=sources, questions=len(ids), caps=caps,
                change_512_to_3072=estimate(gaps[3072] - gaps[512], draws))


def summarize(inputs):
    return dict(arms=list(ARMS), seeds=list(SEEDS), resampling_unit="question",
                draws=DRAWS, rng_seed=BOOT_SEED, selection=rewrite_counts(),
                ordering="lexicographic question ID", equal_token_test=equal_token_check(),
                **{split: analyze(data) for split, data in inputs.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save the complete numerical record as JSON")
    args = parser.parse_args()
    summary = summarize(load())
    if args.output:
        args.output.write_text(json.dumps(summary, indent=2) + "\n")
    else:
        print(json.dumps(summary, indent=2))
