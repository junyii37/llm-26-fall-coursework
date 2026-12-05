"""Generate answer-checked, length-matched rewrites using the existing ROCm runner."""
import argparse
import os
from pathlib import Path

from common import REWRITER, STUDENT, is_equiv, last_boxed, read_jsonl, write_jsonl
from rewrite import INSTRUCTION

HOME = Path(__file__).resolve().parent
SOURCE = Path(os.environ["MATCH_PROJECT"])
ATTEMPTS = 5
BATCH = 16


def bounds(row):
    target = row["tokens"]["short"]
    return (85 * target + 99) // 100, min(115 * target // 100, row["tokens"]["long"] - 1)


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    write_jsonl(tmp, rows)
    tmp.replace(path)


def generate(rows, engine, tokenizer):
    records = {}
    for row in rows:
        target = row["tokens"]["short"]
        low, high = bounds(row)
        records[row["id"]] = dict(id=row["id"], target=target, low=low, high=high, attempts=[], rewrite=None)
    todo = [r for r in rows if records[r["id"]]["low"] <= records[r["id"]]["high"]]
    previous = {}
    for attempt in range(ATTEMPTS):
        if not todo:
            break
        prompts = []
        for r in todo:
            rec = records[r["id"]]
            target = min(rec['target'], rec['high'])
            extra = (f"Use about {target} tokens for the solution, with a permitted range of "
                     f"{rec['low']} to {rec['high']} tokens including the end token. "
                     "Use the available space for relevant intermediate reasoning and calculations.")
            if r['id'] in previous:
                n, draft = previous[r['id']]
                extra += (f" Your previous draft had {n} tokens. Revise its detail to meet the requested length "
                          "and check the final answer against the source solution.\nPrevious draft:\n" + draft)
            # Format the source template before injecting free-form draft text (LaTeX contains braces).
            base = INSTRUCTION.format(problem=r['problem'].strip(), long=r['long'].strip())
            prompts.append(base.replace("\nProblem:\n", "\n" + extra + "\n\nProblem:\n", 1))
        cap = min(2048, max(records[r['id']]['high'] for r in todo) + 32)
        outputs = engine.generate(prompts, cap, chat=True, temperature=0.0 if attempt == 0 else 0.7, seed=attempt)
        assert len(outputs) == len(todo)
        remaining = []
        for r, out in zip(todo, outputs):
            rec = records[r["id"]]
            draft = out["text"].strip()
            n = len(tokenizer(draft).input_ids) + 1
            valid = out["finished"] and is_equiv(r["answer"], last_boxed(draft))
            rec["attempts"].append(dict(tokens=n, finished=out["finished"], valid_answer=valid))
            if valid and rec["low"] <= n <= rec["high"]:
                rec.update(rewrite=draft, tokens=n)
            else:
                previous[r["id"]] = n, draft
                remaining.append(r)
        todo = remaining
    return list(records.values())


def main():
    from gpu import ROCmGenerator
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "formal"])
    ap.add_argument("device_index", type=int)
    ap.add_argument("devices", type=int)
    args = ap.parse_args()
    rows = [r for r in read_jsonl(SOURCE / "data/problems.jsonl") if r["split"] == "pool"]
    assert len(rows) == len({r['id'] for r in rows}) == 5180
    ordered = sorted(rows, key=lambda r: r['tokens']['short'])
    # Sample across the length distribution; pilot samples never use test data.
    pilot = [ordered[(2*i+1)*len(rows)//32] for i in range(16)]
    group_size = 2 if args.stage == "pilot" else BATCH
    if args.stage == "pilot":
        ordered = pilot
    engine = None
    for start in range(args.device_index*group_size, len(ordered), args.devices*group_size):
        path = HOME / args.stage / f"{start:05}.jsonl"
        if path.exists():
            continue
        if engine is None:
            engine = ROCmGenerator("rocm", REWRITER)
            tokenizer = AutoTokenizer.from_pretrained(STUDENT)
        out = generate(ordered[start:start+group_size], engine, tokenizer)
        save(path, out)
        print("saved", args.stage, start, sum(r['rewrite'] is not None for r in out), "/", len(out), flush=True)


if __name__ == "__main__":
    main()
