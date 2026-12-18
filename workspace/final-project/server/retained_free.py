"""Run the free-length rewrite control on the 4,051 retained IDs. No teacher needed."""
import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "fp"), str(ROOT / "server/rocm_dec03")]
from common import STOP_STRINGS, STUDENT, grade, prompt, read_jsonl, write_json, write_jsonl

RECORD = ROOT / "experiment-record-2026-12-05"
WORK = Path(os.environ.get("FP_FREE_ROOT", ROOT / "outputs/retained-free")).resolve()
MATCH = "length-match-dec05-v2/"
SEEDS = (1, 2, 3)
CAPS = (3072, 8192)
BATCH = 32


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(raw):
    return [json.loads(line) for line in raw.decode().splitlines() if line]


def archive(prefixes):
    with tarfile.open(RECORD / "report-evidence.tar.gz", mode="r|gz") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar if m.isfile() and m.name.startswith(prefixes)}


def questions(split):
    if split == "test":
        return read_jsonl(ROOT / "data/test.jsonl")
    return [r for r in read_jsonl(ROOT / "data/problems.jsonl") if r["split"] == "dev"]


def build_set(pool, free, retained):
    by_id = {r["id"]: r for r in free}
    order = [r["id"] for r in retained]
    keep = set(order)
    check(len(by_id) == len(free) == len(pool) and set(by_id) == {r["id"] for r in pool}, "Free IDs")
    check(len(order) == len(keep) and order == [r["id"] for r in pool if r["id"] in keep], "Matched ID order")
    samples, tokens = [], 0
    for r, paired in zip((r for r in pool if r["id"] in keep), retained):
        qid = r["id"]
        response = by_id[qid]
        check(paired["prompt"] == prompt(r["problem"]), f"Prompt changed for {qid}")
        check(response["rewrite"] and 0 < response["tokens"] < r["tokens"]["long"], f"Bad rewrite {qid}")
        samples.append(dict(id=qid, prompt=paired["prompt"], response=response["rewrite"]))
        tokens += response["tokens"]
    return samples, tokens


def prepare(work):
    sources = {"data/problems.jsonl": "ee5e7b1755c061b526538cbc0ada5f9a962c57253c6c63b133c4edf9ef60bc32",
               "data/test.jsonl": "cd8dcd9e49d089ef1b7a654823c6976338fcfb44d4a2d9c9afb53b8437e29876"}
    for name, digest in sources.items():
        check(sha(ROOT / name) == digest, f"Input mismatch in {name}")
    pool = [r for r in read_jsonl(ROOT / "data/problems.jsonl") if r["split"] == "pool"]
    a, b = "main/data/rewrites.jsonl", MATCH + "data/sets/matched.jsonl"
    files = archive((a, b, "evaluation/dev_limit_frozen.json"))
    check(json.loads(files["evaluation/dev_limit_frozen.json"])["chosen"] == CAPS[0], "Scoring cap")
    rows, tokens = build_set(pool, lines(files[a]), lines(files[b]))
    check((len(pool), len(rows)) == (5180, 4051), "Unexpected data size")
    data = work / "data/sets/free-retained.jsonl"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    info = dict(n=len(rows), tokens_per_epoch=tokens, steps=2 * math.ceil(len(rows) / 32),
                data_sha256=hashlib.sha256(payload).hexdigest(), seeds=list(SEEDS), caps=list(CAPS))
    check(info["data_sha256"] == "bcf6f70ea36a0f9bbd8332a47ecbad2b1e4efd4dc81a328a7a565b37050ea5f6",
          "Retained set does not match the audited question and response sequence")
    manifest = work / "manifest.json"
    if manifest.exists():
        check(json.loads(manifest.read_text()) == info and data.is_file() and sha(data) == info["data_sha256"],
              "Existing workspace differs. Set FP_FREE_ROOT to a fresh directory.")
    else:
        check(not (work / "runs").exists(), "Unidentified runs in workspace")
        write_jsonl(data, rows)
        check(sha(data) == info["data_sha256"], "Training set checksum")
        write_json(manifest, info)
    return info


def validate(rows, refs):
    check(len(rows) == len(refs) and len({r["id"] for r in rows}) == len(refs), "Missing or duplicate predictions")
    for r, ref in zip(rows, refs):
        check((r["id"], r["answer"]) == (ref["id"], ref["answer"]), "Question order or reference changed")
        check(isinstance(r["text"], str) and isinstance(r["finished"], bool)
              and 0 <= r["n_tokens"] <= CAPS[-1] and r["grade"] in {"correct", "wrong", "malformed", "truncated"}
              and r["finished"] == (r["grade"] != "truncated"), f"Invalid prediction for {r['id']}")


def check_train(log, manifest, seed, smoke=False):
    n = 32 if smoke else manifest["n"]
    steps = 1 if smoke else manifest["steps"]
    check(log["args"]["seed"] == seed and log["args"]["set"] == "free-retained", "Training run mismatch")
    check(log["n_examples"] == n and log["steps"] == len(log["log"]) == steps, "Incomplete training")
    check(all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in log["log"]), "Nonfinite training")
    if not smoke:
        check(log["trained_response_tokens"] == 2 * manifest["tokens_per_epoch"], "Training token mismatch")


def run_seed(work, info, seed, smoke):
    from gpu import ROCmGenerator
    from eval_kv_heads import configure, store_heads
    from transformers.cache_utils import DynamicLayer
    from importlib.metadata import version
    import torch

    check(torch.cuda.is_available() and torch.version.hip, "Use the original ROCm environment")
    check((Path(STUDENT) / "config.json").is_file(), "Set FP_STUDENT to the local Qwen3-0.6B-Base snapshot")
    versions = {pkg: version(pkg) for pkg in ("transformers", "peft", "math-verify", "numpy", "torch")}
    for pkg, pin in [("transformers", "4.57.6"), ("peft", "0.17.0"), ("math-verify", "0.9.0")]:
        check(versions[pkg] == pin, f"Expected {pkg} {pin}, got {versions[pkg]}")
    run = work / "runs" / f"free-s{seed}"
    adapter = run / "adapter"
    log = run / "train_log.json"
    provenance = dict(seed=seed, versions=versions, gpu=torch.cuda.get_device_name(0),
                      model=Path(STUDENT).name, config_sha256=sha(Path(STUDENT) / "config.json"),
                      train_sha256=sha(ROOT / "fp/train.py"), data_sha256=info["data_sha256"], smoke=smoke)
    meta = run / "environment.json"
    if meta.exists():
        check(json.loads(meta.read_text()) == provenance, "Run environment changed. Use a new FP_FREE_ROOT.")
    else:
        check(not run.exists(), "Unknown pre-existing run directory")
        write_json(meta, provenance)
    if not log.exists():
        check(not (run / "eval").exists(), "Predictions found without training log")
        cmd = [sys.executable, str(ROOT / "fp/train.py"), "--seed", str(seed),
               "--out", str(run), "--set", "free-retained"]
        if smoke:
            cmd += ["--limit", "32", "--max-steps", "1"]
        subprocess.run(cmd, env=dict(os.environ, FP_ROOT=str(work)), check=True)
    check_train(json.loads(log.read_text()), info, seed, smoke)
    weights = adapter / "adapter_model.safetensors"
    check(weights.is_file() and weights.stat().st_size > 0, "Missing adapter")
    signature = run / "adapter.sha256"
    digest = sha(weights)
    if signature.exists():
        check(signature.read_text().strip() == digest, "Adapter changed")
    else:
        signature.write_text(digest + "\n")
    engine = None
    for split in (("dev",) if smoke else ("dev", "test")):
        refs = questions(split)[:2] if smoke else questions(split)
        for i in range(0, len(refs), BATCH):
            path = run / "eval" / split / f"{i:04}.jsonl"
            group = refs[i:i+BATCH]
            if not path.is_file():
                if engine is None:
                    engine = ROCmGenerator("rocm", STUDENT)
                    configure(engine.model, True)
                    DynamicLayer.update = store_heads
                started = time.monotonic()
                outputs = engine.generate([prompt(r["problem"]) for r in group], 128 if smoke else CAPS[-1],
                                          stop=STOP_STRINGS, adapter=str(adapter))
                seconds = time.monotonic() - started
                check(len(outputs) == len(group), "Incomplete generation")
                rows = [dict(id=r["id"], answer=r["answer"], **o,
                             grade=grade(r["answer"], o["text"], o["finished"])) for r, o in zip(group, outputs)]
                validate(rows, group)
                write_json(path.with_suffix(".time.json"), {"seconds": seconds})
                write_jsonl(path, rows)
            validate(read_jsonl(path), group)
            print("verified", seed, split, i, len(group), flush=True)


def score(runs, cap):
    """Keep the same three seeds and question indices together across every contrast."""
    import numpy as np

    correct, metrics = {}, {}
    for arm, group in runs.items():
        states = np.array([[r["grade"] if r["finished"] and r["n_tokens"] <= cap else "truncated"
                            for r in run] for run in group])
        y = (states == "correct").astype(float)
        correct[arm] = y
        metrics[arm] = dict(seed_accuracy_pct=(100 * y.mean(axis=1)).tolist(),
                            accuracy_pct=100 * float(y.mean()), truncated_pct=100 * float((states == "truncated").mean()),
                            wrong_pct=100 * float((states == "wrong").mean()),
                            malformed_pct=100 * float((states == "malformed").mean()),
                            mean_capped_tokens=float(np.mean([min(cap, r["n_tokens"]) for run in group for r in run])))
    n = correct["free"].shape[1]
    idx = np.random.default_rng(20261203).integers(0, n, (10000, n))
    contrasts = {}
    for a, b in (("matched", "free"), ("public", "free"), ("free", "full"), ("public", "matched")):
        d = correct[a] - correct[b]
        draws = 100 * d.mean(axis=0)[idx].mean(axis=1)
        contrasts[f"{a}_minus_{b}"] = dict(difference_pp=100 * float(d.mean()),
                                            seed_pp=(100 * d.mean(1)).tolist(),
                                            question_bootstrap_95_pp=np.quantile(draws, [.025, .975]).tolist())
    return dict(metrics=metrics, contrasts=contrasts)


def report(work, info):
    files = archive((MATCH + "eval/", "evaluation/eval/eqex-rewrite-s"))
    known = json.loads((RECORD / "length_matched_results.json").read_text())
    total = 0
    times = {}
    result = {"manifest": info, "timing_seconds": times, "scores": {}}
    for seed in SEEDS:
        run = work / "runs" / f"free-s{seed}"
        log = json.loads((run / "train_log.json").read_text())
        check_train(log, info, seed)
        times[seed] = dict(train=log["wall_seconds"], dev=0, test=0)
    for split, n in (("dev", 200), ("test", 500)):
        refs = questions(split)
        check(len(refs) == n, split)
        runs = {k: [] for k in ("free", "matched", "public", "full")}
        for seed in SEEDS:
            folder = work / "runs" / f"free-s{seed}" / "eval" / split
            paths = [folder / f"{i:04}.jsonl" for i in range(0, n, BATCH)]
            check(sorted(folder.glob("*.jsonl")) == paths, f"Missing or extra shards in {folder}")
            free = []
            for path in paths:
                free.extend(read_jsonl(path))
                times[seed][split] += json.loads(path.with_suffix(".time.json").read_text())["seconds"]
            validate(free, refs)
            for r in free:
                check(grade(r["answer"], r["text"], r["finished"]) == r["grade"], "Regrading failed")
            total += len(free)
            runs["free"].append(free)
            runs["full"].append(lines(files[f"evaluation/eval/eqex-rewrite-s{seed}/{split}.jsonl"]))
            for arm in ("matched", "public"):
                prefix = f"{MATCH}eval/{split}/{arm}-s{seed}/"
                runs[arm].append([r for p in sorted(files) if p.startswith(prefix) for r in lines(files[p])])
            for group in runs.values():
                validate(group[-1], refs)
        for cap in CAPS:
            key = f"{split}-{cap}"
            comparison = score(runs, cap)
            for arm, saved in known[key]["seed_accuracy_pct"].items():
                measured = comparison["metrics"][arm]["seed_accuracy_pct"]
                check(all(abs(x - y) < 1e-7 for x, y in zip(measured, saved)), f"Reference mismatch {key}-{arm}")
            result["scores"][key] = comparison
    check(total == 2100, "Expected 2,100 new predictions")
    result["n_predictions"] = total
    result["timed_gpu_hours"] = sum(sum(batch.values()) for batch in times.values()) / 3600
    write_json(work / "results.json", result)
    print(json.dumps(result["scores"]["test-3072"], indent=2))
    print("Validated", total, "predictions in", work / "results.json")


def export(work):
    """Export only validated records. Keep model files and local directory names private."""
    names = ["manifest.json", "results.json"]
    for seed in SEEDS:
        run = f"runs/free-s{seed}"
        names.extend(f"{run}/{f}" for f in ("environment.json", "train_log.json", "adapter.sha256"))
        for split in ("dev", "test"):
            for start in range(0, len(questions(split)), BATCH):
                names.extend(f"{run}/eval/{split}/{start:04}.{suffix}" for suffix in ("jsonl", "time.json"))
    dest = work / "retained-free-evidence.tar.gz"
    tmp = dest.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as out:
        for name in names:
            data = (work / name).read_bytes()
            if name.endswith("train_log.json"):
                log = json.loads(data)
                log["student"] = Path(log["student"]).name
                log["args"]["out"] = Path(log["args"]["out"]).name
                data = json.dumps(log, ensure_ascii=False).encode()
            item = tarfile.TarInfo(name)
            item.size = len(data)
            out.addfile(item, io.BytesIO(data))
    with tarfile.open(tmp) as check_tar:
        check(check_tar.getnames() == names, "Incomplete export")
    tmp.replace(dest)
    print("Evidence", dest, sha(dest))


def main():
    import fcntl

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "smoke", "run", "report", "export"])
    cli.add_argument("--seed", type=int, choices=SEEDS, help="Run only one seed. Use report after all three.")
    args = cli.parse_args()
    if args.seed and args.action != "run":
        cli.error("--seed is only valid for run")
    smoke = args.action == "smoke"
    work = WORK / "smoke" if smoke else WORK
    work.mkdir(exist_ok=True, parents=True)
    with (work / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        info = prepare(work)
    print(json.dumps(info), flush=True)
    if args.action == "prepare":
        return
    if args.action == "run" and args.seed is None:
        # Release all training and generation memory between seeds.
        for seed in SEEDS:
            subprocess.run([sys.executable, __file__, "run", "--seed", str(seed)], check=True)
    elif smoke or args.seed:
        seed = args.seed or 1
        with (work / f"seed-{seed}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_seed(work, info, seed, smoke)
        return
    report(work, info)
    if args.action == "export":
        export(work)


if __name__ == "__main__":
    main()
