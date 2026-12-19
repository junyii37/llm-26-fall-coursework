"""Verify the portable retained-ID study and recompute its paired analysis on CPU."""
import argparse
import csv
import gzip
import io
import json
import math
import random
import re
import runpy
import statistics
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "server"))
import retained_free as rf
from retained_free import CAPS, MATCH, SEEDS, check

OLD = runpy.run_path(str(rf.RECORD / "audit.py"))
SIZES = {"dev": 200, "test": 500}
CONTRASTS = (("matched", "free"), ("public", "free"), ("free", "full"), ("public", "matched"))
ARCHIVE = "retained-free-evidence.tar.gz"


def members():
    names = {"manifest.json", "results.json"}
    for s in SEEDS:
        base = f"runs/free-s{s}/"
        names.update(base + name for name in ("environment.json", "train_log.json", "adapter.sha256"))
        for split, size in SIZES.items():
            for i in range(0, size, 32):
                names.update(f"{base}eval/{split}/{i:04}.{suffix}" for suffix in ("jsonl", "time.json"))
    return names


def unpack(path):
    """Check the gzip CRC, member identities, types and multiplicities without extracting to disk."""
    allowed = members()
    contents = {}
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(path.read_bytes())), mode="r:") as tar:
        for m in tar:
            check(m.isfile() and m.name in allowed and m.name not in contents, f"Unexpected member {m.name}")
            contents[m.name] = tar.extractfile(m).read()
    check(set(contents) == allowed, "Missing archive member")
    return contents


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def verify_steps(rows, seed, tokens):
    """Reconstruct both shuffled epochs from archived response lengths including EOS."""
    total = previous_time = 0
    check(len(rows) == 254, "Step count")
    for epoch in range(2):
        order = list(range(len(tokens)))
        random.Random(seed * 1000 + epoch).shuffle(order)
        for i in range(0, len(tokens), 32):
            step = epoch * 127 + i // 32 + 1
            row = rows[step - 1]
            total += sum(tokens[j] for j in order[i:i+32])
            check((row["step"], row["epoch"], row["response_tokens"]) == (step, epoch, total),
                  f"Batch or token mismatch at step {step}")
            check(all(positive(row[k]) for k in ("loss", "grad_norm", "time"))
                  and row["time"] > previous_time and 0 <= row["lr"] <= 0.0002,
                  f"Invalid training statistics at step {step}")
            previous_time = row["time"]


def training(files, old, info, tokens):
    stats, times, signatures = {}, {}, set()
    for s in SEEDS:
        base = f"runs/free-s{s}/"
        env = json.loads(files[base + "environment.json"])
        check(env["seed"] == s and not env["smoke"] and env["train_sha256"] == rf.sha(ROOT / "fp/train.py")
              and env["data_sha256"] == info["data_sha256"] and env["model"] == "Qwen3-0.6B-Base"
              and env["gpu"] == "AMD Instinct MI308X", "Provenance")
        check(env["config_sha256"] == "504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59",
              "Snapshot configuration")
        if s == 1:
            versions = env["versions"]
        check(env["versions"] == versions and versions["math-verify"] == "0.9.0"
              and versions["transformers"] == "4.57.6" and versions["peft"] == "0.17.0", "Software versions")
        digest = files[base + "adapter.sha256"].decode().strip()
        check(re.fullmatch("[0-9a-f]{64}", digest) and digest not in signatures, "Adapter signature")
        signatures.add(digest)
        log = json.loads(files[base + "train_log.json"])
        rf.check_train(log, info, s)
        check(log["student"] == env["model"] and log["args"]["out"] == f"free-s{s}", "Run name")
        for arm in ("public", "matched"):
            archived = json.loads(old[f"{MATCH}outputs/runs/{arm}-s{s}/train_log.json"])
            check(log["args"] == dict(archived["args"], set="free-retained", out=f"free-s{s}")
                  and archived["steps"] == log["steps"] and archived["n_examples"] == log["n_examples"],
                  f"Training setup changed relative to {arm}")
        verify_steps(log["log"], s, tokens)
        check(positive(log["peak_mem_gb"]) and positive(log["wall_seconds"])
              and log["wall_seconds"] >= log["log"][-1]["time"], "Training timing or memory")
        losses = [row["loss"] for row in log["log"]]
        stats[str(s)] = dict(first_20_mean=statistics.mean(losses[:20]), last_20_mean=statistics.mean(losses[-20:]),
                             final_loss=losses[-1], peak_mem_gb=log["peak_mem_gb"],
                             max_grad_norm=max(r["grad_norm"] for r in log["log"]))
        times[str(s)] = {"train": log["wall_seconds"]}
    return stats, times


def load_runs(files, old, split, times):
    refs = rf.questions(split)
    check(len(refs) == SIZES[split], "Split size")
    runs = {}
    for s in SEEDS:
        new = []
        elapsed = 0
        for i in range(0, len(refs), 32):
            prefix = f"runs/free-s{s}/eval/{split}/{i:04}"
            seconds = json.loads(files[prefix + ".time.json"])["seconds"]
            check(positive(seconds), f"Invalid timing for {prefix}")
            elapsed += seconds
            rows = rf.lines(files[prefix + ".jsonl"])
            rf.validate(rows, refs[i:i+32])
            new.extend(rows)
        times[str(s)][split] = elapsed
        runs[f"free-s{s}"] = new
        for arm, name in (("full", "rewrite"), ("public_full", "short")):
            runs[f"{arm}-s{s}"] = rf.lines(old[f"evaluation/eval/eqex-{name}-s{s}/{split}.jsonl"])
        for arm in ("public", "matched"):
            prefix = f"{MATCH}eval/{split}/{arm}-s{s}/"
            runs[f"{arm}-s{s}"] = [r for p in sorted(old) if p.startswith(prefix) for r in rf.lines(old[p])]
    for key, rows in runs.items():
        rf.validate(rows, refs)
        for row in rows:
            check(type(row["n_tokens"]) is int and OLD["grade"](row) == row["grade"],
                  f"Regrade mismatch {key} {row['id']}")
    return runs


def duplicates(kept):
    groups = defaultdict(list)
    records = rf.read_jsonl(ROOT / "data/problems.jsonl") + rf.questions("test")
    for row in records:
        label = row.get("split", "test")
        if label == "pool":
            label = "retained" if row["id"] in kept else "excluded"
        groups["".join(row["problem"].split())].append([label, row["id"]])
    dupe = [group for group in groups.values() if len(group) > 1]
    check(not any(tag == "test" for group in dupe for tag, _ in group), "Test overlap")
    check(len(set(r["id"] for r in records)) == len(records), "Duplicate question ID")
    return dupe


def auxiliary(folder):
    smoke = json.loads((folder / "smoke-check.json").read_text())
    check((smoke["status"], smoke["n_examples"], smoke["steps"]) == (0, 32, 1)
          and positive(smoke["log"][0]["loss"]) and positive(smoke["log"][0]["grad_norm"])
          and re.fullmatch("[0-9a-f]{64}", smoke["adapter_sha256"]), "Smoke training")
    rf.validate(smoke["predictions"], rf.questions("dev")[:2])
    for r in smoke["predictions"]:
        check(r["n_tokens"] <= 128 and OLD["grade"](r) == r["grade"], "Smoke evaluation")
    with (folder / "telemetry.csv").open() as stream:
        observations = list(csv.DictReader(stream))
    previous = None
    counts = (0, 0)
    for row in observations:
        stamp = datetime.fromisoformat(row["timestamp"])
        now = int(row["training_logs"]), int(row["prediction_shards"])
        check((previous is None or stamp > previous) and all(a <= b for a, b in zip(counts, now))
              and now[1] == int(row["timings"]) and 0 <= int(row["gpu_busy_pct"]) <= 100,
              "Inconsistent device sample")
        previous, counts = stamp, now
    check(counts == (3, 69), "Incomplete device record")
    return dict(samples=len(observations), sampled_peak_vram_bytes=max(int(r["vram_used_bytes"]) for r in observations),
                smoke_seconds=smoke["wall_seconds"] + smoke["inference_seconds"])


def measure(runs, arm, cap):
    counts, correct = [], []
    for s in SEEDS:
        rows = runs[f"{arm}-s{s}"]
        labels = [r["grade"] if r["finished"] and r["n_tokens"] <= cap else "truncated" for r in rows]
        counts.append(dict(Counter(labels)))
        correct.append([int(x == "correct") for x in labels])
    y = np.array(correct)
    total = sum(map(Counter, counts), Counter())
    metrics = {("accuracy" if label == "correct" else label) + "_pct": 100 * total[label] / y.size
               for label in ("correct", "truncated", "wrong", "malformed")}
    metrics["seed_accuracy_pct"] = (y.mean(1) * 100).tolist()
    metrics["mean_capped_tokens"] = sum(min(r["n_tokens"], cap) for s in SEEDS
                                        for r in runs[f"{arm}-s{s}"]) / y.size
    return counts, metrics, y


def close(actual, expected, name):
    if isinstance(expected, dict):
        check(set(actual) == set(expected), f"Keys differ in {name}")
        for k, value in expected.items():
            close(actual[k], value, f"{name}/{k}")
    else:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8, err_msg=name)


def contrast(d, indices):
    draws = 100 * d.mean(axis=0)[indices].mean(axis=1)
    return dict(difference_pp=100 * float(d.mean()), seed_pp=(100 * d.mean(1)).tolist(),
                question_bootstrap_95_pp=np.quantile(draws, [.025, .975]).tolist())


def gap_terms(y):
    """Preserve question pairing across both sides of the change in gaps."""
    original = y["public_full"] - y["full"]
    retained = y["public"] - y["free"]
    final = y["public"] - y["matched"]
    return dict(original_gap=original, change_in_public=y["public"] - y["public_full"],
                filtering_and_exposure=original - retained, change_in_gap=original - final)


def analyze(runs, split, cap, expected, archived):
    counts, metrics, y, paired, contrasts = {}, {}, {}, {}, {}
    key = f"{split}-{cap}"
    for arm in ("free", "full", "matched", "public", "public_full"):
        counts[arm], metrics[arm], y[arm] = measure(runs, arm, cap)
    public_full = metrics.pop("public_full")
    close(metrics, expected["metrics"], key)
    for arm in ("matched", "public"):
        close(metrics[arm]["seed_accuracy_pct"], archived["seed_accuracy_pct"][arm], arm)
    indices = np.random.default_rng(20261203).integers(0, SIZES[split], (10000, SIZES[split]))
    for a, b in CONTRASTS:
        name = f"{a}_minus_{b}"
        contrasts[name] = contrast(y[a] - y[b], indices)
        table = OLD["compare"](runs, cap, b, a, ci=split == "test")
        both = table["both_finished"]
        table["within_both_pp"] = 100 * (both["right_correct"] - both["left_correct"]) / both["n"]
        check(abs(contrasts[name]["difference_pp"] - table["overall_pp"]) < 1e-5, "Transition table")
        paired[name] = table
    close(contrasts, expected["contrasts"], key)
    ref = contrasts["public_minus_matched"]
    close(ref["difference_pp"], -archived["difference_pp"], "Archived contrast")
    close(ref["question_bootstrap_95_pp"], [-x for x in reversed(archived["question_bootstrap_95_pp"])],
          "Archived CI")
    gaps = {k: contrast(v, indices) for k, v in gap_terms(y).items()}
    return dict(seed_counts=counts, public_full=public_full, gaps=gaps, transitions=paired)


def audit(folder):
    path = folder / ARCHIVE
    files = unpack(path)
    result = json.loads(files["results.json"])
    check(files["results.json"] == (folder / "results.json").read_bytes(), "External results differ")
    with tempfile.TemporaryDirectory() as tmp:
        info = rf.prepare(Path(tmp))
        ids = [r["id"] for r in rf.read_jsonl(Path(tmp) / "data/sets/free-retained.jsonl")]
    check(info == json.loads(files["manifest.json"]) == result["manifest"], "Training manifest")
    check((info["n"], info["tokens_per_epoch"], info["steps"]) == (4051, 1105594, 254), "Training design")
    check(rf.sha(rf.RECORD / "report-evidence.tar.gz") ==
          "e518342d9b165c0f3abbe33f6601454726065dfcebaae2eccd9a3170667cafd1", "Archive changed")
    old = rf.archive(("main/data/rewrites.jsonl", MATCH + "outputs/runs/", MATCH + "eval/",
                      "evaluation/eval/eqex-rewrite-s", "evaluation/eval/eqex-short-s"))
    lengths = {r["id"]: r["tokens"] for r in rf.lines(old["main/data/rewrites.jsonl"])}
    stats, times = training(files, old, info, [lengths[q] for q in ids])
    archived = json.loads((rf.RECORD / "length_matched_results.json").read_text())
    totals = dict(archive_sha256=rf.sha(path), members=len(files), training=stats, resources=auxiliary(folder),
                  whitespace_duplicates=duplicates(set(ids)), scores={})
    count = 0
    for split in SIZES:
        runs = load_runs(files, old, split, times)
        count += sum(len(runs[f"free-s{s}"]) for s in SEEDS)
        for cap in CAPS:
            key = f"{split}-{cap}"
            totals["scores"][key] = analyze(runs, split, cap, result["scores"][key], archived[key])
    check(count == result["n_predictions"] == 2100, "Prediction count")
    check(len(files) == 149 and sum(k.endswith(".time.json") for k in files) == 69, "Member count")
    close(times, result["timing_seconds"], "Timing")
    close(sum(sum(t.values()) for t in times.values()) / 3600, result["timed_gpu_hours"], "GPU hours")
    totals.update(n_predictions=count, timings=69, timed_gpu_hours=result["timed_gpu_hours"])
    return totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="write the analysis instead of verifying it")
    args = cli.parse_args()
    output = audit(HERE)
    summary = HERE / "paired-analysis.json"
    if args.write:
        summary.write_text(json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    else:
        check(json.loads(summary.read_text()) == output, "Paired analysis differs")
    print("Verified 3 adapters, 762 steps, 69 timed shards, 2,100 predictions and all paired contrasts.")
