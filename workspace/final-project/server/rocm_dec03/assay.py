import contextlib
import datetime
import fcntl
import json
import os
import sys
import time
from pathlib import Path

from common import DATA, OUT, STOP_STRINGS, STUDENT, grade, prompt, read_jsonl, write_json, write_jsonl
from analyze import CANDIDATES, at_limit

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "evaluation"
LOCK = WORK / "dev_limit_frozen.json"
BATCH = 32
MODELS = sorted(p.name for p in (OUT / "runs").iterdir() if (p / "train_log.json").is_file())
assert len(MODELS) == 18

def questions(split):
    if split == "dev":
        rows = [r for r in read_jsonl(DATA / "problems.jsonl") if r["split"] == "dev"]
    else:
        assert LOCK.is_file()
        rows = read_jsonl(DATA / "test.jsonl")
    assert len(rows) == len({r["id"] for r in rows}) == {"dev":200,"test":500}[split]
    return rows

def validate(rows, refs):
    assert len(rows) == len(refs)
    for row,ref in zip(rows,refs):
        assert row["id"] == ref["id"] and row["answer"] == ref["answer"]
        assert 0 <= row["n_tokens"] <= 8192 and row["grade"] in ("correct","wrong","malformed","truncated")
        assert row["finished"] == (row["grade"] != "truncated")

def names(split):
    return (["base"] if split == "test" else []) + sorted(MODELS,key=lambda n: ("-long-" not in n, n))

def part(split,name,i):
    return WORK / "parts" / split / name / f"{i:04}.jsonl"

@contextlib.contextmanager
def claim(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix(".lock").open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True

def worker(split):
    from gpu import ROCmGenerator
    rows=questions(split)
    engine=None
    for name in names(split):
        if (OUT/"eval"/name/(split+".jsonl")).exists(): continue
        for i in range(0,len(rows),BATCH):
            path=part(split,name,i)
            if path.is_file(): continue
            with claim(path) as got:
                if not got or path.is_file(): continue
                if engine is None:
                    engine=ROCmGenerator("rocm",STUDENT)
                group=rows[i:i+BATCH]
                print("begin",split,name,i,flush=True)
                target=None if name=="base" else str((OUT/"runs"/name/"adapter").resolve())
                outputs=engine.generate([prompt(r["problem"]) for r in group],8192,stop=STOP_STRINGS,adapter=target)
                completed=[dict(id=r["id"],answer=r["answer"],**o,grade=grade(r["answer"],o["text"],o["finished"])) for r,o in zip(group,outputs)]
                validate(completed,group)
                write_jsonl(path,completed)
                print("saved",split,name,i,len(completed),flush=True)

def collect(split):
    refs=questions(split)
    data={}
    for name in ["base"]+MODELS:
        path=OUT/"eval"/name/(split+".jsonl")
        if path.is_file():
            rows=read_jsonl(path)
        else:
            rows=[r for i in range(0,len(refs),BATCH) for r in read_jsonl(part(split,name,i))]
            validate(rows,refs)
            write_jsonl(path,rows)
        validate(rows,refs)
        data[name]=rows
        if not path.with_suffix(".meta.json").exists():
            write_json(path.with_suffix(".meta.json"),dict(run=name,split=split,n=len(rows),max_tokens=8192,accuracy_at_max=at_limit(rows,8192)["accuracy"],backend="Transformers bf16 ROCm SDPA",decoding="greedy"))
    return data

def freeze():
    data=collect("dev")
    by_run={n:{L:int(round(at_limit(v,L)["accuracy"]*len(v))) for L in CANDIDATES} for n,v in data.items()}
    limit=next(L for L in CANDIDATES if all(by_run[n][8192]-by_run[n][L]<=2 for n in MODELS))
    value={"chosen":limit,"n_dev":200,"n_trained":18,"rule":"smallest common cap losing at most two correct answers out of 200 against 8192, in every trained run","counts":by_run,"frozen_at":datetime.datetime.now().astimezone().isoformat()}
    if LOCK.exists():
        assert json.loads(LOCK.read_text())["chosen"]==limit
    else:
        tmp=LOCK.with_suffix(".tmp");write_json(tmp,value);tmp.replace(LOCK)
    print("FROZEN",limit,flush=True)

if __name__=="__main__":
    action=sys.argv[1]
    if action=="worker": worker(sys.argv[2])
    elif action=="freeze": freeze()
    elif action=="collect":
        # Any auxiliary workers must finish publishing before the original controller assembles results.
        with (WORK / "test-extra.lock").open("a") as aux:
            fcntl.flock(aux, fcntl.LOCK_SH)
            collect("test")
