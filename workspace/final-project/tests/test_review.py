"""Check the follow-up review without a GPU or a model checkpoint."""
import csv
import json
import runpy
from collections import Counter
from pathlib import Path

import pytest

DIR = Path(__file__).resolve().parents[1] / "experiment-record-retained-free"
review = runpy.run_path(str(DIR / "review.py"))


@pytest.fixture(scope="module")
def materials():
    problems, runs = review["load"]()
    cases = list(review["select"](problems, runs))
    return problems, runs, cases


def test_masked_cases_hide_condition_and_grade(materials):
    problems, runs, cases = materials
    masked = review["masked"](problems, cases)
    assert len(masked) == 48
    assert all(set(r) == {"case", "problem", "response"} for r in masked)
    assert len({item["problem"] for item in masked}) == 23
    wins = Counter()
    for a, b in zip(cases[::2], cases[1::2]):
        assert a[1:3] == b[1:3] and a[2] not in review["SEEN"]
        assert a[0][:-1] == b[0][:-1] and a[0][-1] == "A" and b[0][-1] == "B"
        assert {a[3], b[3]} == {"matched", "free"}
        assert a[4]["grade"] != b[4]["grade"]
        assert all(review["finished"](x[4], 3072) for x in (a, b))
        for _, seed, _, arm, row in (a, b):
            if row["grade"] == "correct":
                wins[seed, arm] += 1
    assert wins == {(s, a): 4 for s in (1, 2, 3) for a in ("matched", "free")}


def test_wrong_or_missing_case_fails(materials):
    problems, _, cases = materials
    with (DIR / "review-labels.csv").open() as f:
        labels = list(csv.DictReader(f))
    verify = review["reviewed_cases"]
    with pytest.raises(ValueError, match="Missing"):
        verify(problems, cases, labels[:-1])
    with pytest.raises(ValueError, match="mismatch"):
        verify(problems, cases, labels[::-1])
    with pytest.raises(ValueError, match="mismatch"):
        verify(problems, cases, [dict(labels[0], sha256="0" * 64), *labels[1:]])
    with pytest.raises(ValueError, match="annotation"):
        verify(problems, cases, [dict(labels[0], label="unknown"), *labels[1:]])


def test_scores_and_case_evidence(materials):
    result = review["summarize"](*materials)
    assert result == json.loads((DIR / "review-summary.json").read_text())
    direct = json.loads((DIR / "results.json").read_text())["scores"]["test-3072"]["contrasts"]["matched_minus_free"]
    base, *subsets = result["seed_sensitivity_pp"]["3072"]
    assert base["gain"] == pytest.approx(direct["difference_pp"])
    assert [base["low"], base["high"]] == pytest.approx(direct["question_bootstrap_95_pp"], abs=0.0001)
    gains = direct["seed_pp"]
    for item in subsets:
        assert item["gain"] == pytest.approx((sum(gains) - gains[item["omit"] - 1]) / 2)
    key = {row["case"]: row for row in result["key"]}
    assert key["23A"]["grade"] == "correct" and key["23A"]["condition"] == "free"
    assert key["23B"]["grade"] == "wrong" and key["23B"]["condition"] == "matched"
    assert key["23A"]["label"] == key["23B"]["label"] == "calculation"
    assert {k for k, v in key.items() if v["label"] == "reporting"} == {"07B", "18B"}


def test_limit_boundary():
    finished = review["finished"]
    assert finished({"finished": True, "n_tokens": 3072}, 3072)
    assert not finished({"finished": True, "n_tokens": 3073}, 3072)
    assert not finished({"finished": False, "n_tokens": 3040}, 3072)
