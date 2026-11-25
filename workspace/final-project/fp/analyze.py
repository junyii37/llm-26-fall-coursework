"""Pick the generation limit on dev, score test at that limit, aggregate seeds, plot.

Limit rule: the smallest candidate L at which every trained run's dev accuracy is within
TOL points of its accuracy at the largest limit. Outputs longer than L count as truncated
(scored wrong, reported separately).
"""
import argparse
import csv
import json
import random
import re
import statistics as st

from common import DATA, OUT, read_jsonl, write_json

CANDIDATES = [512, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
NAME = re.compile(r"^(eqex|eqtok)-(long|short|rewrite|answer)-s(\d+)$")


def at_limit(rows, L):
    c = {"correct": 0, "wrong": 0, "truncated": 0, "malformed": 0}
    lens = []
    for x in rows:
        g = "truncated" if x["n_tokens"] > L or not x["finished"] else x["grade"]
        c[g] += 1
        if g != "truncated":
            lens.append(x["n_tokens"])
    n = len(rows)
    return {"accuracy": c["correct"] / n, **{f"{k}_rate": v / n for k, v in c.items() if k != "correct"},
            "mean_gen_tokens_finished": st.mean(lens) if lens else None,
            "mean_gen_tokens_all": st.mean(min(x["n_tokens"], L) for x in rows)}


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=0, help="override the dev-chosen limit")
    args = ap.parse_args()

    ev = OUT / "eval"
    runs = sorted(p.name for p in ev.iterdir() if (p / "test.jsonl").exists())
    trained = [r for r in runs if NAME.match(r)]
    dev = {r: read_jsonl(ev / r / "dev.jsonl") for r in runs if (ev / r / "dev.jsonl").exists()}
    test = {r: read_jsonl(ev / r / "test.jsonl") for r in runs}
    res_dir = OUT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. generation limit from dev
    top = max(CANDIDATES)
    dev_curve = {r: {L: at_limit(dev[r], L)["accuracy"] for L in CANDIDATES} for r in dev}
    chosen = args.limit or next(L for L in CANDIDATES
                                if all(dev_curve[r][L] >= dev_curve[r][top] - args.tol for r in trained if r in dev))
    write_json(res_dir / "dev_limit.json", {"rule": f"smallest L with every trained run within {args.tol} of acc@{top}",
                                            "chosen": chosen, "dev_accuracy_by_limit": dev_curve})

    # 2. per-run test scores
    manifest = json.loads((DATA / "sets" / "manifest.json").read_text())
    per_run = []
    for r in runs:
        m = NAME.match(r)
        info = {"run": r, "regime": m[1] if m else "base", "condition": m[2] if m else "base",
                "seed": int(m[3]) if m else None, "trained_response_tokens": 0, "n_train": 0}
        log = OUT / "runs" / r / "train_log.json"
        if log.exists():
            t = json.loads(log.read_text())
            info.update(trained_response_tokens=t["trained_response_tokens"], n_train=t["n_examples"],
                        train_seconds=t["wall_seconds"])
        info.update({f"test_{k}": v for k, v in at_limit(test[r], chosen).items()})
        info["test_accuracy_at_max"] = at_limit(test[r], top)["accuracy"]
        if r in dev:
            info["dev_accuracy"] = dev_curve[r][chosen]
        per_run.append(info)
    with open(res_dir / "per_run.csv", "w", newline="") as f:
        keys = list(dict.fromkeys(k for x in per_run for k in x))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(per_run)

    # 3. aggregate over seeds; the budget condition's full-pool run also counts as its eqtok point
    groups = {}
    for x in per_run:
        groups.setdefault((x["regime"], x["condition"]), []).append(x)
        if x["regime"] == "eqex" and x["condition"] == manifest["budget_condition"]:
            groups.setdefault(("eqtok", x["condition"]), []).append(x)
    order = [("base", "base")] + [(g, c) for g in ["eqex", "eqtok"] for c in ["long", "short", "rewrite", "answer"]]
    summary = []
    for key in order:
        if key not in groups:
            continue
        xs = groups[key]
        row = {"regime": key[0], "condition": key[1], "seeds": len(xs),
               "n_train": xs[0]["n_train"], "trained_response_tokens": round(st.mean(x["trained_response_tokens"] for x in xs))}
        for k in ["test_accuracy", "test_truncated_rate", "test_malformed_rate", "test_wrong_rate",
                  "test_mean_gen_tokens_finished", "test_accuracy_at_max"]:
            row[k], row[k + "_sd"] = ms([x.get(k) for x in xs])
        summary.append(row)
    write_json(res_dir / "summary.json", {"limit": chosen, "token_budget": manifest["token_budget"],
                                          "budget_condition": manifest["budget_condition"], "rows": summary})

    lines = [f"Generation limit (chosen on dev): {chosen} tokens. Test = MATH-500, greedy decoding.", "",
             "| regime | condition | seeds | train questions | train resp. tokens | test acc (mean ± sd) | truncated | malformed | gen tokens |",
             "|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "-" if v is None else f"{100 * v:.1f}"
    for r in summary:
        lines.append(f"| {r['regime']} | {r['condition']} | {r['seeds']} | {r['n_train']} | {r['trained_response_tokens']:,} | "
                     f"{f(r['test_accuracy'])} ± {f(r['test_accuracy_sd'])} | {f(r['test_truncated_rate'])} | "
                     f"{f(r['test_malformed_rate'])} | {r['test_mean_gen_tokens_finished'] or 0:.0f} |")
    (res_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # 4. accuracy vs training tokens
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 3.4))
        colors = {"long": "C0", "short": "C1", "rewrite": "C2", "answer": "C3"}
        for r in summary:
            if r["regime"] == "base":
                ax.axhline(100 * r["test_accuracy"], color="gray", ls="--", lw=1, label="untuned")
                continue
            ax.errorbar(r["trained_response_tokens"], 100 * r["test_accuracy"], yerr=100 * (r["test_accuracy_sd"] or 0),
                        fmt="o" if r["regime"] == "eqex" else "s", color=colors[r["condition"]], capsize=3,
                        mfc="none" if r["regime"] == "eqtok" else colors[r["condition"]],
                        label=f"{r['condition']} ({'equal examples' if r['regime'] == 'eqex' else 'equal tokens'})")
        ax.set_xscale("log")
        ax.set_xlabel("training response tokens (incl. epochs)")
        ax.set_ylabel("MATH-500 accuracy (%)")
        ax.legend(fontsize=6, loc="best")
        fig.tight_layout()
        fig.savefig(res_dir / "acc_vs_tokens.png", dpi=200)
        fig.savefig(res_dir / "acc_vs_tokens.pdf")
    except ImportError:
        print("matplotlib missing; skipped plot")

    # 5. examples for hand inspection (seed-1 equal-example runs + base, same problems)
    show = ["base"] + [f"eqex-{c}-s1" for c in ["long", "short", "rewrite", "answer"] if f"eqex-{c}-s1" in test]
    probs = {r["id"]: r for r in read_jsonl(DATA / "test.jsonl")}
    ids = random.Random(0).sample(sorted(probs), min(12, len(probs)))
    md = [f"# Example outputs (illustrative, not measured results). Limit {chosen}.", ""]
    for i in ids:
        md += [f"## {i}", "", probs[i]["problem"], "", f"Gold: `{probs[i]['answer']}`", ""]
        for r in show:
            x = next((y for y in test[r] if y["id"] == i), None)
            if x:
                g = "truncated" if x["n_tokens"] > chosen or not x["finished"] else x["grade"]
                md += [f"### {r}: {g}, {x['n_tokens']} tokens", "", "```text", x["text"][:3000], "```", ""]
    (res_dir / "examples.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
