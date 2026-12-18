import argparse
import collections
import contextlib
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from common import DATA, OUT, is_equiv, last_boxed, read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parent
PROJECT = DATA.parent
PARTS = ROOT / "parallel-parts"
LOCKS = ROOT / "parallel-locks"
SIZE = 32

@contextlib.contextmanager
def claim(name):
    LOCKS.mkdir(exist_ok=True)
    with (LOCKS / name).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True

def get_pool():
    pool = [r for r in read_jsonl(DATA / "problems.jsonl") if r["split"] == "pool"]
    assert len(pool) == len({r["id"] for r in pool}) == 5180
    return pool

def rewrite_worker():
    import rewrite
    from gpu import ROCmGenerator
    pool = get_pool()
    engine = None
    def generator(backend, model, **kw):
        nonlocal engine
        if engine is None:
            engine = ROCmGenerator(backend, model, **kw)
        return engine
    rewrite.make_generator = generator
    for i in range(0,len(pool),SIZE):
        part = PARTS / str(i)
        if (part / "rewrite_stats.json").exists():
            continue
        with claim(f"rewrite-{i}") as acquired:
            if not acquired or (part / "rewrite_stats.json").exists():
                continue
            print("starting chunk", i, flush=True)
            write_jsonl(part / "problems.jsonl", pool[i:i+SIZE])
            rewrite.DATA = part
            sys.argv = ["rewrite"]
            rewrite.main()
            print("finished chunk", i, flush=True)

def publish():
    pool = get_pool()
    merged = []
    for i in range(0, len(pool), SIZE):
        part = PARTS / str(i)
        rows = read_jsonl(part / "rewrites.jsonl")
        stats = json.loads((part / "rewrite_stats.json").read_text())
        assert stats["problems"] == len(rows) and stats["accepted"] == sum(bool(x["rewrite"]) for x in rows)
        merged.extend(rows)
    assert [r["id"] for r in merged] == [r["id"] for r in pool]
    kept = []
    for p,r in zip(pool,merged):
        if r["rewrite"]:
            assert 0 < r["tokens"] < p["tokens"]["long"] and is_equiv(p["answer"],last_boxed(r["rewrite"]))
            kept.append(r)
    assert kept
    write_jsonl(DATA / "rewrites.jsonl", merged)
    stats=dict(model=Path(os.environ["FP_REWRITER"]).name, problems=len(pool),accepted=len(kept),
               accepted_first_try=sum(r["attempts"] == 1 for r in kept),
               mean_tokens=sum(r["tokens"] for r in kept)/len(kept),
               failures=dict(collections.Counter(r["fail"] for r in merged if not r["rewrite"])),
               engine="Transformers ROCm BF16 SDPA",batch_size=SIZE, chunk_size=SIZE)
    write_json(DATA / "rewrite_stats.json", stats)
    subprocess.run([sys.executable, str(PROJECT/"fp/make_sets.py"),"--seeds","1","2","3"],check=True)
    manifest=json.loads((DATA/"sets/manifest.json").read_text())
    kept_ids=[r["id"] for r in kept]
    by_id={p["id"]:p for p in pool}
    rw_tokens={r["id"]:r["tokens"] for r in kept}
    assert manifest["pool"] == len(kept_ids)
    for name, spec in manifest["sets"].items():
        ids=[r["id"] for r in read_jsonl(DATA/"sets"/(name+".jsonl"))]
        cond=spec["condition"]
        total=sum(rw_tokens[k] if cond=="rewrite" else by_id[k]["tokens"][cond] for k in ids)
        assert len(ids)==len(set(ids))==spec["n"] and ids and total == spec["response_tokens"]
        if name.startswith("eqex"):
            assert ids == kept_ids
        else:
            assert set(ids).issubset(rw_tokens) and total <= manifest["token_budget"]
    print("PUBLISHED", stats,flush=True)

def train_worker():
    manifest=json.loads((DATA/"sets/manifest.json").read_text())
    jobs=[]
    for k,v in manifest["sets"].items():
        seeds=[1,2,3] if k.startswith("eqex") else [int(k.split("-s")[-1])]
        for seed in seeds:
            name=k+f"-s{seed}" if k.startswith("eqex") else k
            jobs.append((-v["response_tokens"]-v["prompt_tokens"],name,k,seed))
    assert len(jobs)==18
    for _, name, dataset,seed in sorted(jobs):
        out=OUT/"runs"/name
        marker=out/"train_log.json"
        with claim(name) as acquired:
            if not acquired:
                continue
            if not marker.exists():
                print("training",name,flush=True)
                with (ROOT/"logs"/f"train-{name}.log").open("a") as log:
                    subprocess.run([sys.executable,str(PROJECT/"fp/train.py"),"--set",dataset,"--out",str(out),"--seed",str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True)
            d=json.loads(marker.read_text())
            v=manifest["sets"][dataset]
            assert d["steps"] == 2*math.ceil(v["n"]/32) and d["trained_response_tokens"] == 2*v["response_tokens"]
            assert d["n_examples"]==v["n"] and all(math.isfinite(p["loss"]) and math.isfinite(p["grad_norm"]) for p in d["log"])
            assert (out/"adapter/adapter_model.safetensors").stat().st_size>0
            print("verified",name,flush=True)

if __name__=="__main__":
    {"rewrite":rewrite_worker,"publish":publish,"train":train_worker}[sys.argv[1]]()
