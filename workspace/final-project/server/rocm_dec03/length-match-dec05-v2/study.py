"""Paired short-reference and matched-rewrite SFT, using the frozen original protocol."""
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

from common import DATA, OUT, STOP_STRINGS, STUDENT, grade, is_equiv, last_boxed, prompt, read_jsonl, write_json, write_jsonl
from rewrite_matched import HOME, SOURCE, bounds


def load_json(path):
    return json.loads(path.read_text())


def publish():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(STUDENT)
    pool = [r for r in read_jsonl(SOURCE / "data/problems.jsonl") if r["split"] == "pool"]
    generated = [r for p in sorted((HOME / "formal").glob("*.jsonl")) for r in read_jsonl(p)]
    by_id = {r["id"]: r for r in generated}
    assert len(by_id) == len(generated) == len(pool) == 5180
    sets = {"matched": [], "public": []}
    lengths, targets, misses = [], [], []
    for r in pool:
        rec = by_id[r["id"]]
        low, high = bounds(r)
        assert rec['target'] == r["tokens"]["short"] and (rec['low'], rec['high']) == (low, high)
        if rec["rewrite"] is None:
            misses.append(dict(id=r['id'], target=rec['target'], attempts=len(rec['attempts'])))
            continue
        n = len(tokenizer(rec["rewrite"]).input_ids) + 1
        assert low <= n == rec["tokens"] <= high and is_equiv(r["answer"], last_boxed(rec["rewrite"]))
        assert rec["attempts"][-1]["finished"]
        for name, response in (("matched", rec["rewrite"]), ("public", r["short"])):
            sets[name].append(dict(id=r["id"], prompt=prompt(r["problem"]), response=response))
        lengths.append(n)
        targets.append(rec['target'])
    assert lengths
    for name, rows in sets.items():
        write_jsonl(DATA / "sets" / (name + ".jsonl"), rows)
    write_jsonl(HOME / "excluded.jsonl", misses)
    totals = {"matched":sum(lengths), "public":sum(targets)}
    write_json(HOME / "manifest.json", dict(n=len(lengths), pool=len(pool), excluded=len(misses),
        tokens=totals, total_ratio=sum(lengths)/sum(targets),
        median_abs_relative_error=statistics.median(abs(n-t)/t for n,t in zip(lengths,targets)),
        tolerance=0.15, seeds=[1,2,3], frozen_cap=3072))
    print("paired training data", load_json(HOME / "manifest.json"), flush=True)


def jobs():
    return [(name, s) for name in ("matched","public") for s in (1,2,3)]


def run_dir(name, seed):
    return OUT / "runs" / f"{name}-s{seed}"


def train(gpu):
    manifest = load_json(HOME / "manifest.json")
    for name, seed in jobs()[gpu::8]:
        dst = run_dir(name, seed)
        if not (dst / "train_log.json").exists():
            subprocess.run([sys.executable, str(SOURCE / "fp/train.py"), "--set", name,
                            "--seed", str(seed), "--out", str(dst)], check=True)
        log = load_json(dst / "train_log.json")
        assert log["n_examples"] == manifest["n"] and log["steps"] == 2*math.ceil(manifest["n"]/32)
        assert log["trained_response_tokens"] == 2*manifest["tokens"][name]
        assert all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in log["log"])
        assert (dst / "adapter/adapter_model.safetensors").stat().st_size > 0


def questions(split):
    if split == "test":
        rows = read_jsonl(SOURCE / "data/test.jsonl")
    else:
        rows = [r for r in read_jsonl(SOURCE / "data/problems.jsonl") if r["split"] == "dev"]
    assert len(rows) == len({r["id"] for r in rows}) == (500 if split == "test" else 200)
    return rows


def part(split, name, seed, start):
    return HOME / "eval" / split / f"{name}-s{seed}" / f"{start:04}.jsonl"


def evaluate(gpu):
    from gpu import ROCmGenerator
    from transformers.cache_utils import DynamicLayer
    from eval_kv_heads import configure, store_heads

    engine = None
    idx = 0
    for split in ("dev","test"):
        rows = questions(split)
        for name, seed in jobs():
            for start in range(0,len(rows),32):
                idx += 1
                path = part(split,name,seed,start)
                if (idx-1)%8 != gpu or path.exists():
                    continue
                if engine is None:
                    engine = ROCmGenerator("rocm", STUDENT)
                    configure(engine.model,True)
                    DynamicLayer.update = store_heads
                batch = rows[start:start+32]
                outs = engine.generate([prompt(r["problem"]) for r in batch], 8192, stop=STOP_STRINGS,
                                       adapter=str(run_dir(name,seed)/"adapter"))
                assert len(outs) == len(batch)
                write_jsonl(path,[dict(id=r['id'],answer=r['answer'],**out,
                                       grade=grade(r['answer'],out['text'],out['finished']))
                                  for r,out in zip(batch,outs)])
                print("saved",split,name,seed,start,flush=True)


def report():
    import numpy as np
    results = {}
    for split in ("dev","test"):
        rows = questions(split)
        ids = [r['id'] for r in rows]
        metrics = {}
        for name, seed in jobs():
            data = [r for i in range(0,len(rows),32) for r in read_jsonl(part(split,name,seed,i))]
            assert [r['id'] for r in data] == ids and [r['answer'] for r in data] == [r['answer'] for r in rows]
            assert all(r['finished'] == (r['grade'] != 'truncated') for r in data)
            for cap in (3072,8192):
                metrics[name,seed,cap] = np.array([bool(r['finished'] and r['n_tokens'] <= cap and
                                                         r['grade']=='correct') for r in data], dtype=float)
        for cap in (3072,8192):
            arr = {name:np.stack([metrics[name,s,cap] for s in (1,2,3)]) for name in ("matched","public")}
            diff = (arr["matched"]-arr["public"]).mean(axis=0)
            rng = np.random.default_rng(20261203)
            draws = diff[rng.integers(0,len(ids),(10000,len(ids)))].mean(axis=1)
            results[f"{split}-{cap}"] = dict(seed_accuracy_pct={k:(100*v.mean(axis=1)).tolist() for k,v in arr.items()},
                difference_pp=float(100*diff.mean()), question_bootstrap_95_pp=(100*np.quantile(draws,[.025,.975])).tolist())
    write_json(HOME / "results.json",results)
    print(results,flush=True)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "publish":
        publish()
    elif action == "report":
        report()
    elif action in ("train","evaluate"):
        {"train":train,"evaluate":evaluate}[action](int(sys.argv[2]))
    else:
        raise ValueError(action)
