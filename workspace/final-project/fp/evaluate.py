"""Greedy generation on dev/test for the untuned student and any trained adapters.

Outputs are generated once at a large limit. Because decoding is greedy, the output under
a smaller limit L is the prefix of this one, so analyze.py chooses L on dev and applies it
to test by truncation, without generating again.
"""
import argparse
import time
from pathlib import Path

from common import DATA, OUT, STOP_STRINGS, STUDENT, grade, prompt, read_jsonl, write_json, write_jsonl
from gen import make_generator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="'base' or run directories with adapter/")
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="first N problems per split (smoke test)")
    args = ap.parse_args()

    problems = {"dev": [r for r in read_jsonl(DATA / "problems.jsonl") if r["split"] == "dev"],
                "test": read_jsonl(DATA / "test.jsonl")}
    jobs = []
    for run in args.runs:
        name = "base" if run == "base" else Path(run).name
        adapter = None if run == "base" else str(Path(run).resolve() / "adapter")
        for split in args.splits:
            path = OUT / "eval" / name / f"{split}.jsonl"
            if not path.exists():
                jobs.append((name, adapter, split, path))
    if not jobs:
        print("nothing to do")
        return

    g = make_generator(args.backend, STUDENT, max_model_len=args.max_tokens + 2048, lora_rank=args.rank)
    for name, adapter, split, path in jobs:
        rows = problems[split][: args.limit or None]
        t0 = time.time()
        outs = g.generate([prompt(r["problem"]) for r in rows], args.max_tokens, stop=STOP_STRINGS, adapter=adapter)
        res = [{"id": r["id"], "answer": r["answer"], **o, "grade": grade(r["answer"], o["text"], o["finished"])}
               for r, o in zip(rows, outs)]
        write_jsonl(path, res)
        acc = sum(x["grade"] == "correct" for x in res) / len(res)
        write_json(path.with_suffix(".meta.json"), {"run": name, "adapter": adapter, "split": split,
                                                    "max_tokens": args.max_tokens, "n": len(res),
                                                    "seconds": time.time() - t0, "accuracy_at_max": acc})
        print(f"{name:24s} {split:5s} acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
