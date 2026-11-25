"""Rewrite each long (QwQ) solution into a short one with a local instruct model.

A rewrite is kept only if its last \\boxed{} is equivalent to the gold answer and it is
shorter than the long solution. Failures are retried with sampling. Problems with no
accepted rewrite are excluded from every condition later (see make_sets.py).
"""
import argparse

from common import DATA, REWRITER, STUDENT, is_equiv, last_boxed, read_jsonl, write_json, write_jsonl
from gen import make_generator

INSTRUCTION = """Below is a math problem and a long, exploratory solution to it. Rewrite the solution as a concise solution.

Rules:
- Keep the same method and the key steps and calculations needed to reach the answer.
- Remove repetition, self-checks, false starts, hesitation and digressions.
- Do not introduce a different method, and do not mention that this is a rewrite.
- Keep the original voice; use plain sentences and LaTeX, with no Markdown headings, bold text or horizontal rules.
- End with the final answer written as \\boxed{{...}}.

Problem:
{problem}

Long solution:
{long}

Concise solution:"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--model", default=REWRITER)
    ap.add_argument("--limit", type=int, default=0, help="only the first N pool problems (smoke test)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()

    rows = [r for r in read_jsonl(DATA / "problems.jsonl") if r["split"] == "pool"]
    if args.limit:
        rows = rows[: args.limit]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(STUDENT)
    g = make_generator(args.backend, args.model, max_model_len=10240)
    prompts = {r["id"]: INSTRUCTION.format(problem=r["problem"].strip(), long=r["long"].strip()) for r in rows}
    result = {r["id"]: {"id": r["id"], "rewrite": None, "attempts": 0, "fail": None} for r in rows}
    todo = rows
    for attempt in range(args.retries + 1):
        if not todo:
            break
        outs = g.generate([prompts[r["id"]] for r in todo], args.max_tokens, chat=True,
                          temperature=0.0 if attempt == 0 else 0.7, seed=attempt)
        nxt = []
        for r, o in zip(todo, outs):
            res, text = result[r["id"]], o["text"].strip()
            res["attempts"] = attempt + 1
            n = len(tok(text).input_ids) + 1
            if not o["finished"]:
                res["fail"] = "truncated"
            elif not is_equiv(r["answer"], last_boxed(text)):
                res["fail"] = "wrong_answer"
            elif n >= r["tokens"]["long"]:
                res["fail"] = "not_shorter"
            else:
                res.update(rewrite=text, tokens=n, fail=None)
                continue
            nxt.append(r)
        todo = nxt

    out = list(result.values())
    write_jsonl(DATA / "rewrites.jsonl", out)
    ok = [x for x in out if x["rewrite"]]
    stats = {"model": args.model, "problems": len(out), "accepted": len(ok),
             "accepted_first_try": sum(x["attempts"] == 1 for x in ok),
             "failures": {k: sum(x["fail"] == k for x in out) for k in ["truncated", "wrong_answer", "not_shorter"]},
             "mean_tokens": sum(x["tokens"] for x in ok) / max(len(ok), 1)}
    write_json(DATA / "rewrite_stats.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
