"""Measure final-box positions on dev and whole-question coverage on the public training pool."""
from collections import Counter
from pathlib import Path
import random
import sys

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fp"))
from common import DATA, last_boxed, read_jsonl, write_json, write_jsonl

MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
CAPS = (512, 1024, 2048)


def final_box_end(text):
    start = max(text.rfind(r"\boxed"), text.rfind(r"\fbox"))
    if start < 0:
        raise ValueError("Reference lacks a boxed answer.")
    depth = 0
    for index in range(text.index("{", start), len(text)):
        depth += (text[index] == "{") - (text[index] == "}")
        if depth == 0:
            assert last_boxed(text[:index + 1]) == last_boxed(text)
            return index + 1
    raise ValueError("Unbalanced answer box.")


def main():
    tokenizer = Tokenizer.from_file(hf_hub_download(
        MODEL, "tokenizer.json", revision=REVISION, local_files_only=True))
    pairs = []
    rows = read_jsonl(DATA / "problems.jsonl")
    for row in rows:
        if row["split"] != "dev":
            continue
        ends = {}
        for condition in ("long", "short"):
            solution = row[condition]
            end = final_box_end(solution)
            encoding = tokenizer.encode(solution, add_special_tokens=False)
            assert len(encoding.ids) + 1 == row["tokens"][condition]
            ends[condition] = next(i for i, (_, hi) in enumerate(encoding.offsets, 1) if hi >= end)
        pairs.append(dict(id=row["id"], **ends))
    by_cap = {}
    for cap in CAPS:
        counts = Counter((r["long"] <= cap, r["short"] <= cap) for r in pairs)
        by_cap[cap] = dict(long=sum(r["long"] <= cap for r in pairs),
                           short=sum(r["short"] <= cap for r in pairs),
                           both=counts[True, True], neither=counts[False, False],
                           long_only=counts[True, False], short_only=counts[False, True])
    pool = [r for r in rows if r["split"] == "pool"]
    totals = {c: sum(r["tokens"][c] for r in pool) for c in ("long", "short", "answer")}
    # Same whole-example selection rule as fp/make_sets.py, before rewrite filtering.
    coverage = []
    for seed in (1, 2, 3):
        used = count = 0
        for row in random.Random(seed).sample(pool, len(pool)):
            length = row["tokens"]["long"]
            if used + length <= totals["short"]:
                used += length
                count += 1
        coverage.append(dict(seed=seed, long_questions=count, long_response_tokens=used))
    evidence = HERE / "evidence"
    evidence.mkdir(exist_ok=True)
    write_jsonl(evidence / "answer_positions.jsonl", pairs)
    write_json(evidence / "trace_summary.json", dict(dev_n=len(pairs), pool_n=len(pool),
               pool_response_tokens_including_eos=totals, retained_final_box=by_cap,
               whole_question_coverage=dict(short_questions=len(pool), budget=totals["short"],
                                            long_by_seed=coverage)))
    print(by_cap)


if __name__ == "__main__":
    main()
