"""Write the training sets for every condition and comparison.

All sets draw from the same question pool: pool problems with an accepted rewrite.
- eqex-<cond>:        equal examples; every condition uses all N pool questions.
- eqtok-<cond>-s<k>:  equal training tokens; budget B = total response tokens of the
                      cheapest trace condition (short or rewrite) on the full pool. Each
                      other trace condition gets a seed-dependent random subset of
                      questions whose response tokens sum to at most B. Answer-only is
                      excluded (it cannot reach B without repeating questions).
"""
import argparse
import random

from common import CONDITIONS, DATA, answer_only, prompt, read_jsonl, write_json, write_jsonl


def response(r, cond):
    return {"long": r["long"], "short": r["short"], "rewrite": r.get("rewrite"),
            "answer": answer_only(r["answer"])}[cond]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n-train", type=int, default=0, help="cap the pool size (0 = all)")
    args = ap.parse_args()

    rw = {x["id"]: x for x in read_jsonl(DATA / "rewrites.jsonl") if x["rewrite"]}
    pool = []
    for r in read_jsonl(DATA / "problems.jsonl"):
        if r["split"] == "pool" and r["id"] in rw:
            r["rewrite"] = rw[r["id"]]["rewrite"]
            r["tokens"]["rewrite"] = rw[r["id"]]["tokens"]
            pool.append(r)
    if args.n_train:
        pool = random.Random(0).sample(pool, min(args.n_train, len(pool)))
        pool.sort(key=lambda r: r["id"])

    out = DATA / "sets"
    manifest = {}

    def emit(name, rows, cond):
        write_jsonl(out / f"{name}.jsonl", [{"id": r["id"], "prompt": prompt(r["problem"]),
                                             "response": response(r, cond)} for r in rows])
        manifest[name] = {"condition": cond, "n": len(rows),
                          "response_tokens": sum(r["tokens"][cond] for r in rows),
                          "prompt_tokens": sum(r["prompt_tokens"] for r in rows)}

    for cond in CONDITIONS:
        emit(f"eqex-{cond}", pool, cond)

    totals = {c: sum(r["tokens"][c] for r in pool) for c in ["long", "short", "rewrite"]}
    budget_cond = min(["short", "rewrite"], key=totals.get)
    budget = totals[budget_cond]
    for cond in ["long", "short", "rewrite"]:
        if cond == budget_cond:
            continue  # its eqtok set is the full pool, i.e. eqex-<cond>
        for s in args.seeds:
            rows, used = [], 0
            for r in random.Random(s).sample(pool, len(pool)):
                if used + r["tokens"][cond] <= budget:
                    rows.append(r)
                    used += r["tokens"][cond]
            emit(f"eqtok-{cond}-s{s}", rows, cond)

    write_json(out / "manifest.json", {"pool": len(pool), "budget_condition": budget_cond,
                                       "token_budget": budget, "totals": totals, "sets": manifest})
    for k, v in manifest.items():
        print(f"{k:22s} n={v['n']:5d} response_tokens={v['response_tokens']:,}")
    print("budget", budget_cond, budget)


if __name__ == "__main__":
    main()
