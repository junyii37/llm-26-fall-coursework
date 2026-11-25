"""Merge selective cap reruns with the previously finished answers on the same 16 questions.

For each --prompt original/li, invoke pilot.py --extend-truncated-to 2048, then
pilot.py --from-cap 2048 --extend-truncated-to 4096 with the same prompt option.
Run compare_caps.py --cap 4096 after both prompt arms finish.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

from compare_prompts import EVIDENCE, GRADES, load_run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fp"))
from common import is_equiv, write_json


def summarize_arm(directory, cap):
    protocol, original = load_run(directory)
    base_cap = protocol["cap"]
    if cap <= base_cap:
        raise ValueError("Expected an extended output cap.")
    stages = []
    current_cap = cap
    while current_cap != base_cap:
        child, retries = load_run(directory / f"cap_{current_cap}")
        if (child["cap"] != current_cap or not base_cap <= child["parent_cap"] < current_cap
                or any(child.get(k) != v for k, v in protocol.items() if k not in ("ids", "cap"))):
            raise ValueError("Run settings differ beyond the cap and selected problems.")
        stages.append((child, retries))
        current_cap = child["parent_cap"]
    cohorts = {base_cap: original}
    rerun_counts = {}
    for child, retries in reversed(stages):
        parent_cap = child["parent_cap"]
        prior = cohorts[parent_cap]
        if child["ids"] != [r["id"] for r in prior if r["stop_reason"] == "limit"]:
            raise ValueError("Reruns must cover exactly the previously truncated answers.")
        replacements = {r["id"]: r for r in retries}
        for old in prior:
            if old["id"] in replacements:
                new = replacements[old["id"]]
                if (new["verified_parent_prefix_tokens"] != parent_cap or new["generated_tokens"] <= parent_cap
                        or (new["problem"], new["gold"]) != (old["problem"], old["gold"])):
                    raise ValueError(f"Invalid extended output for {old['id']}")
        cohorts[child["cap"]] = [replacements.get(r["id"], r) for r in prior]
        rerun_counts[child["cap"]] = len(retries)

    curve = {}
    combined = cohorts[cap]
    for limit in sorted(set(cohorts) | {1024, 1536}):
        if base_cap <= limit <= cap:
            counts = Counter(r["grade"] if r["generated_tokens"] <= limit else "truncated" for r in combined)
            curve[limit] = {g: counts[g] for g in GRADES}

    box_credit = {}
    for limit, rows in cohorts.items():
        if Counter(r["grade"] for r in rows) != Counter(curve[limit]):
            raise ValueError("The extended generations do not reproduce the earlier cap scores.")
        # Only the explicitly run caps have exact saved text for every question.
        box_credit[limit] = sum(is_equiv(r["gold"], r["boxed"]) for r in rows)
    reruns = [r for old, r in zip(original, combined, strict=True) if old["stop_reason"] == "limit"]
    return {"n": len(combined), "unchanged_finished": len(combined) - len(reruns), "rerun_counts": rerun_counts,
            "grades_by_cap": curve, "last_box_credit_ignoring_stop_reason": box_credit,
            "rerun_stops": dict(Counter(r["stop_reason"] for r in reruns)),
            "reruns": [{k: r[k] for k in ("id", "gold", "boxed", "generated_tokens", "stop_reason", "grade")}
                       for r in reruns]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=int, default=2048)
    cap = parser.parse_args().cap
    results = {name: summarize_arm(folder, cap) for name, folder in
               (("original", EVIDENCE), ("li", EVIDENCE / "li_prompt"))}
    write_json(EVIDENCE / f"cap_comparison_{cap}.json", results)
