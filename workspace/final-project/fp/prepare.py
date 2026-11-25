"""Build problems.jsonl (train pool + dev) and test.jsonl from the raw downloads.

Gold answer = last \\boxed{} of the public short solution. Problems whose long and short
answers disagree, or whose long example exceeds MAX_LEN tokens, are dropped from every
condition. Dev = DEV_SIZE problems held out from training, used only to pick the
generation limit. Test = MATH-500 (MATH test split; no overlap with the training split).
"""
import argparse
import random
import urllib.request

import pyarrow.parquet as pq

from common import DATA, STUDENT, answer_only, is_equiv, last_boxed, prompt, read_jsonl, write_json, write_jsonl

URLS = {
    "long.parquet": "https://huggingface.co/api/datasets/UWNSL/MATH_training_split_long_cot/parquet/default/train/0.parquet",
    "short.parquet": "https://huggingface.co/api/datasets/UWNSL/MATH_training_split_short_cot/parquet/default/train/0.parquet",
    "math500.jsonl": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=4608, help="max prompt+response tokens for training")
    ap.add_argument("--dev-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        if not (raw / name).exists():
            urllib.request.urlretrieve(url, raw / name)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(STUDENT)
    ntok = lambda s: len(tok(s).input_ids)

    long_rows = pq.read_table(raw / "long.parquet").to_pylist()
    short_rows = pq.read_table(raw / "short.parquet").to_pylist()
    assert len(long_rows) == len(short_rows)
    rows, dropped = [], {"answer_mismatch": 0, "too_long": 0}
    for i, (lr, sr) in enumerate(zip(long_rows, short_rows)):
        assert lr["problem"] == sr["problem"], i
        gold, la = last_boxed(sr["solution"]), last_boxed(lr["solution"])
        if gold is None or not is_equiv(gold, la):
            dropped["answer_mismatch"] += 1
            continue
        if ntok(prompt(lr["problem"])) + ntok(lr["solution"]) + 1 > args.max_len:
            dropped["too_long"] += 1
            continue
        rows.append({"id": f"train-{i:05d}", "problem": lr["problem"], "answer": gold,
                     "long": lr["solution"], "short": sr["solution"]})

    random.Random(args.seed).shuffle(rows)
    for j, r in enumerate(rows):
        r["split"] = "dev" if j < args.dev_size else "pool"
        r["prompt_tokens"] = ntok(prompt(r["problem"]))
        # +1 for the EOS token appended during training
        r["tokens"] = {"long": ntok(r["long"]) + 1, "short": ntok(r["short"]) + 1,
                       "answer": ntok(answer_only(r["answer"])) + 1}
    rows.sort(key=lambda r: r["id"])
    write_jsonl(DATA / "problems.jsonl", rows)

    test = [{"id": r["unique_id"], "problem": r["problem"], "answer": r["answer"],
             "subject": r["subject"], "level": r["level"]} for r in read_jsonl(raw / "math500.jsonl")]
    overlap = {r["problem"] for r in test} & {r["problem"] for r in rows}
    assert not overlap, f"{len(overlap)} test problems appear in training data"
    write_jsonl(DATA / "test.jsonl", test)

    pool = [r for r in rows if r["split"] == "pool"]
    stats = {"raw": len(long_rows), "kept": len(rows), "dropped": dropped,
             "dev": len(rows) - len(pool), "pool": len(pool), "test": len(test),
             "max_len": args.max_len, "split_seed": args.seed,
             "pool_response_tokens": {c: sum(r["tokens"][c] for r in pool) for c in ["long", "short", "answer"]}}
    write_json(DATA / "prepare_stats.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
