import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_prompts import compare, load_run


def test_paired_gains_and_losses_are_kept_separately():
    ids = ["a", "b"]
    protocol = {"ids": ids, "prompt_template": "original", "cap": 512, "greedy": True}
    new_protocol = {**protocol, "prompt_template": "li"}
    rows = [{"id": i, "problem": i, "gold": "1", "grade": grade, "boxed": None,
             "generated_tokens": length, "seconds": 1}
            for i, grade, length in zip(ids, ("malformed", "correct"), (256, 384))]
    new_rows = [{**r, "grade": grade} for r, grade in zip(rows, ("correct", "wrong"))]
    result = compare((protocol, rows), (new_protocol, new_rows))
    assert result["runs"]["original"]["grades"]["correct"] == result["runs"]["li"]["grades"]["correct"] == 1
    assert result["transitions_original_to_li"]["malformed"]["correct"] == 1
    assert result["transitions_original_to_li"]["correct"]["wrong"] == 1
    replay = result["runs"]["original"]["grades_by_output_cap"]
    assert replay[256] == {"correct": 0, "wrong": 0, "malformed": 1, "truncated": 1}
    assert replay[384] == replay[512] == result["runs"]["original"]["grades"]
    with pytest.raises(ValueError, match="settings"):
        compare((protocol, rows), ({**new_protocol, "cap": 256}, new_rows))


def test_incomplete_run_is_not_summarized(tmp_path):
    (tmp_path / "protocol.json").write_text(json.dumps({"ids": ["a", "b"]}))
    (tmp_path / "baseline.jsonl").write_text('{"id":"a"}\n')
    with pytest.raises(ValueError, match="Incomplete"):
        load_run(tmp_path)
