import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_caps import summarize_arm


def save(directory, protocol, rows):
    directory.mkdir(exist_ok=True)
    (directory / "protocol.json").write_text(json.dumps(protocol))
    (directory / "baseline.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_selective_extensions_reconstruct_the_whole_cohort(tmp_path):
    protocol = {"cap": 512, "ids": ["a", "b", "c"], "greedy": True}
    a = dict(id="a", problem="a", gold="1", boxed="1", grade="correct", stop_reason="eos", generated_tokens=20)
    b = dict(a, id="b", problem="b", boxed=None, grade="truncated", stop_reason="limit", generated_tokens=512)
    c = dict(b, id="c", problem="c")
    save(tmp_path, protocol, [a, b, c])
    new = {**protocol, "cap": 2048, "parent_cap": 512, "ids": ["b", "c"]}
    b_retry = dict(b, boxed="1", grade="correct", stop_reason="next_problem",
                   generated_tokens=1024, verified_parent_prefix_tokens=512)
    c_retry = dict(c, boxed="1", generated_tokens=2048, verified_parent_prefix_tokens=512)
    folder = tmp_path / "cap_2048"
    save(folder, new, [b_retry, c_retry])
    summary = summarize_arm(tmp_path, 2048)
    assert summary["n"] == 3 and summary["unchanged_finished"] == 1
    assert summary["grades_by_cap"][512]["correct"] == 1
    assert summary["grades_by_cap"][1024]["correct"] == 2
    assert summary["grades_by_cap"][2048]["truncated"] == 1
    assert summary["last_box_credit_ignoring_stop_reason"] == {512: 1, 2048: 3}
    save(tmp_path / "cap_4096", {**new, "parent_cap": 2048, "cap": 4096, "ids": ["c"]},
         [dict(c_retry, stop_reason="eos", grade="correct", generated_tokens=2300,
               verified_parent_prefix_tokens=2048)])
    final = summarize_arm(tmp_path, 4096)
    assert final["rerun_counts"] == {2048: 2, 4096: 1}
    assert final["grades_by_cap"][2048] == summary["grades_by_cap"][2048]
    assert final["grades_by_cap"][4096]["correct"] == 3
    save(folder, {**new, "ids": ["b"]}, [b_retry])
    with pytest.raises(ValueError, match="exactly"):
        summarize_arm(tmp_path, 2048)
