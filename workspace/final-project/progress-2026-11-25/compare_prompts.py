"""Summarize the paired development pilot from saved outputs. No inference is run."""
import json
from collections import Counter
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent / "evidence"
GRADES = ("correct", "wrong", "malformed", "truncated")


def load_run(directory):
    protocol = json.loads((directory / "protocol.json").read_text())
    rows = [json.loads(line) for line in (directory / "baseline.jsonl").read_text().splitlines()]
    if [row["id"] for row in rows] != protocol["ids"] or len(set(protocol["ids"])) != len(rows):
        raise ValueError(f"Incomplete, repeated, or out-of-order problem IDs in {directory}")
    return protocol, rows


def compare(original, li):
    original_protocol, original_rows = original
    li_protocol, li_rows = li
    ignored = {"prompt_template", "prompt_source"}
    if {k: v for k, v in original_protocol.items() if k not in ignored} != {
        k: v for k, v in li_protocol.items() if k not in ignored
    }:
        raise ValueError("The runs differ in settings besides the prompt.")
    if original_protocol["prompt_template"] == li_protocol["prompt_template"]:
        raise ValueError("Expected two different prompt templates.")

    transitions = {grade: dict.fromkeys(GRADES, 0) for grade in GRADES}
    pairs = []
    for a, b in zip(original_rows, li_rows, strict=True):
        if any(a[key] != b[key] for key in ("id", "problem", "gold")):
            raise ValueError(f"Question or reference mismatch at {a['id']}")
        transitions[a["grade"]][b["grade"]] += 1
        pairs.append({"id": a["id"], "gold": a["gold"],
                      "original_grade": a["grade"], "li_grade": b["grade"],
                      "original_box": a["boxed"], "li_box": b["boxed"]})

    runs = {}
    for name, rows in (("original", original_rows), ("li", li_rows)):
        counts = Counter(row["grade"] for row in rows)
        runs[name] = {"grades": {g: counts[g] for g in GRADES},
                      "generated_tokens": sum(row["generated_tokens"] for row in rows),
                      "generation_seconds": round(sum(row["seconds"] for row in rows), 3)}
        if original_protocol.get("greedy"):
            by_cap = {}
            for cap in (256, 384, 512):
                if cap <= original_protocol["cap"]:
                    replay = Counter(row["grade"] if row["generated_tokens"] <= cap else "truncated"
                                     for row in rows)
                    by_cap[cap] = {g: replay[g] for g in GRADES}
            runs[name]["grades_by_output_cap"] = by_cap
    return {"n": len(pairs), "runs": runs, "transitions_original_to_li": transitions, "pairs": pairs}


if __name__ == "__main__":
    summary = compare(load_run(EVIDENCE), load_run(EVIDENCE / "li_prompt"))
    review = json.loads((EVIDENCE / "final_answer_review.json").read_text())
    for name in ("original", "li"):
        rejected = {row["id"] for row in summary["pairs"] if row[f"{name}_grade"] in ("wrong", "malformed")}
        if rejected != set(review[name]):
            raise ValueError(f"Final-answer review does not cover the completed rejections for {name}.")
        run = summary["runs"][name]
        run["post_hoc_final_answer_credit"] = run["grades"]["correct"] + sum(
            entry["matches"] for entry in review[name].values()
        )
    (EVIDENCE / "prompt_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
