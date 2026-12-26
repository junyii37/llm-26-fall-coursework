"""Check boundaries, pairing, archived results and the change between scoring limits."""
import json
import runpy
import tarfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPLAY = runpy.run_path(str(ROOT / "final-report/budget_replay.py"))


@pytest.fixture(scope="module")
def record():
    return REPLAY["summarize"](REPLAY["load"]())


def test_finish_exactly_at_limit_and_exclude_unfinished():
    data = (np.array([[511, 512, 513, 512, 512]]),
            np.array([[True, True, True, False, True]]),
            np.array([[True, True, True, False, False]]))
    done, credit = REPLAY["score"](data, 512)
    assert done.tolist() == [[True, True, False, False, True]]
    assert credit.tolist() == [[1, 1, 0, 0, 0]]


def test_reject_unpaired_ids_or_impossible_grades():
    row = dict(n_tokens=50, grade="correct", finished=True)
    with pytest.raises(ValueError, match="sets differ"):
        REPLAY["matrices"]([{"a": row}, {"b": row}], ["a"])
    for invalid in (dict(finished=False), dict(n_tokens=-1), dict(n_tokens=8193)):
        with pytest.raises(ValueError, match="Inconsistent"):
            REPLAY["matrices"]([{"a": {**row, **invalid}}], ["a"])


def test_resampling_keeps_all_seeds_together():
    delta = np.array([[1, -1], [-1, 1], [0, 0]])
    draws = np.array([[0, 0], [1, 1], [0, 1]])
    assert REPLAY["estimate"](delta, draws)["ci_pp"] == [0.0, 0.0]


def test_replay_matches_original_evaluations(record):
    scores = json.loads((ROOT / "experiment-record-retained-free/results.json").read_text())["scores"]
    for split_cap, saved in scores.items():
        split, cap = split_cap.split("-")
        row = record[split]["caps"][cap]
        for arm in record["arms"]:
            expected = saved["metrics"][arm]
            assert row[arm]["accuracy"] == pytest.approx(expected["accuracy_pct"])
            assert row[arm]["mean_tokens"] == pytest.approx(expected["mean_capped_tokens"])
            n = record[split]["questions"] * len(record["seeds"])
            assert 100 * (1 - row[arm]["finished"] / n) == pytest.approx(expected["truncated_pct"])
        ref = saved["contrasts"]["matched_minus_free"]
        assert row["matched_minus_free"]["ci_pp"] == pytest.approx(ref["question_bootstrap_95_pp"], abs=1e-6)


def test_question_level_swing_and_recovery(record):
    rows = record["test"]["caps"]
    for row in rows.values():
        delta = row["matched_minus_free"]
        assert delta["net"] == delta["one_net"] + delta["both_net"] == sum(delta["seed_net"])
    for arm in record["arms"]:
        totals = [row[arm]["correct"] for row in rows.values()]
        assert totals == sorted(totals)
    assert [rows["3072"][arm]["correct"] - rows["512"][arm]["correct"]
            for arm in record["arms"]] == [30, 154, 155]
    change = record["test"]["change_512_to_3072"]
    assert change["net"] == 124 and change["seed_net"] == [41, 38, 45]
    assert change["ci_pp"] == pytest.approx([6.333333, 10.335])
    assert [round(rows["3072"][arm]["mean_tokens"]) for arm in record["arms"]] == [405, 698, 664]
    assert round(rows["1024"]["public"]["mean_tokens"]) == 513
    assert record["selection"] == dict(kept=4051, first=2153, retries=1898,
                                       infeasible=4, excluded_with_valid_answer=618)


def test_opening_example():
    for key, prefix, length, grade in [
        ("CONTROL", "runs/free-s1/eval/test/", 221, "wrong"),
        ("ORIGINAL", "length-match-dec05-v2/eval/test/matched-s1/", 559, "correct"),
    ]:
        with tarfile.open(REPLAY[key], "r|gz") as archive:
            matches = [row for member in archive if member.name.startswith(prefix)
                       and member.name.endswith(".jsonl") for row in map(json.loads, archive.extractfile(member))
                       if row["id"] == "test/algebra/1338.json"]
        row, = matches
        assert row["finished"] and (row["n_tokens"], row["grade"]) == (length, grade)
        assert row["answer"] == "66"


def test_primary_token_budget_comparison(record):
    check = record["equal_token_test"]
    assert check["runs"] == {"public": "eqtok-short", "free": "eqex-rewrite"}
    low, high = [check["caps"][cap] for cap in ("512", "3072")]
    assert (low["public_correct"], low["free_correct"]) == (601, 644)
    assert (high["public_correct"], high["free_correct"]) == (763, 674)
    assert low["public_minus_free"]["seed_net"] == [-3, -16, -24]
    assert high["public_minus_free"]["seed_net"] == [42, 32, 15]
    change = check["change_512_to_3072"]
    assert change["net"] == 132 and change["pp"] == 8.8
    assert change["ci_pp"] == pytest.approx([6.733333, 10.933333])
