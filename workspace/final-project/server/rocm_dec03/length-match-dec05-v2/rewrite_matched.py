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
            # Put length feedback after the source, where the model begins writing.
            # The public reference contributes only its token count.
            extra = (f"Write a standalone worked solution of about {target} math tokens "
                     f"(accepted range {rec['low']} to {rec['high']}). "
                     f"Plan roughly {max(2, round(target/65))} substantive steps. "
                     "Explain the mathematical reason for each transformation and show intermediate "
                     "equations or arithmetic from the source. Use complete derivations without filler. ")
            if r['id'] in previous:
                n = previous[r['id']]
                if n < rec['low']:
                    extra += (f"The last version was only {n} tokens. You need approximately "
                              f"{target-n} ADDITIONAL tokens, or {target/max(n,1):.1f} times its length. "
                              "Develop the calculations omitted from that version and justify each step. ")
                elif n > rec['high']:
                    extra += (f"The last version used {n} tokens. Remove approximately {n-target} tokens "
                              "by combining repeated statements while retaining the essential steps. ")
                extra += "Recompute the final answer using the source. "
            base = INSTRUCTION.format(problem=r['problem'].strip(), long=r['long'].strip())
            prefix = base.rsplit("Concise solution:", 1)[0]
            prompts.append(prefix + extra + "End with the boxed answer. Output only the worked solution.")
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
                previous[r["id"]] = n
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
