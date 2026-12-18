import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import retained_free as rf


def inputs():
    pool = [dict(id=k, problem=k, tokens={"long": 12}) for k in ("a", "b", "c")]
    free = [dict(id=k, rewrite="free-" + k, tokens=3) for k in ("b", "c", "a")]
    kept = [dict(id=k, prompt=rf.prompt(k), response="matched-" + k) for k in ("a", "c")]
    return pool, free, kept


def test_reuse_free_responses_in_matched_order():
    rows, tokens = rf.build_set(*inputs())
    assert [r["response"] for r in rows] == ["free-a", "free-c"]
    assert tokens == 6


def test_reject_reordering_or_duplicate_id():
    pool, free, kept = inputs()
    with pytest.raises(ValueError, match="order"):
        rf.build_set(pool, free, kept[::-1])
    with pytest.raises(ValueError, match="Free IDs"):
        rf.build_set(pool, [free[0]] * 3, kept)


def test_missing_prediction_and_wrong_reference():
    refs = [dict(id="a", answer="1")]
    with pytest.raises(ValueError, match="Missing"):
        rf.validate([], refs)
    with pytest.raises(ValueError, match="reference"):
        rf.validate([dict(id="a", answer="2")], refs)


def test_cap_and_direction():
    pytest.importorskip("numpy")
    a = dict(grade="correct", finished=True, n_tokens=3072)
    b = dict(a, n_tokens=3073)
    runs = {k: [[a, a] if k == "matched" else [a, b] for _ in range(3)]
            for k in ("free", "public", "matched", "full")}
    small = rf.score(runs, 3072)
    assert small["metrics"]["free"]["truncated_pct"] == 50
    assert small["contrasts"]["matched_minus_free"]["difference_pp"] == 50
    assert rf.score(runs, 8192)["contrasts"]["matched_minus_free"]["difference_pp"] == 0


def test_prepare_rejects_stale_data(tmp_path):
    info = rf.prepare(tmp_path)
    assert info["n"] == 4051 and info["tokens_per_epoch"] == 1105594 and info["steps"] == 254
    assert info == rf.prepare(tmp_path)
    (tmp_path / "data/sets/free-retained.jsonl").write_text("")
    with pytest.raises(ValueError, match="Existing workspace"):
        rf.prepare(tmp_path)


def test_tampered_training_log():
    info = dict(n=32, steps=2, tokens_per_epoch=150)
    log = dict(args={"seed": 3, "set": "free-retained"}, n_examples=32, steps=2,
               trained_response_tokens=299, log=[dict(loss=0.5, grad_norm=0.1)] * 2)
    with pytest.raises(ValueError, match="token mismatch"):
        rf.check_train(log, info, 3)


def test_export_uses_explicit_members_and_scrubs_paths(tmp_path):
    import json
    import tarfile
    from unittest.mock import patch

    for name in ("results.json", "manifest.json"):
        rf.write_json(tmp_path / name, {})
    for seed in rf.SEEDS:
        path = tmp_path / "runs" / f"free-s{seed}"
        rf.write_json(path / "environment.json", {})
        rf.write_json(path / "train_log.json", {"student": "/local/model", "args": {"out": "/local/run"}})
        (path / "adapter.sha256").write_text("hash")
        (path / "private.safetensors").write_bytes(b"excluded")
        for split in ("dev", "test"):
            rf.write_jsonl(path / "eval" / split / "0000.jsonl", [])
            rf.write_json(path / "eval" / split / "0000.time.json", {})
    with patch.object(rf, "questions", return_value=[{}]):
        rf.export(tmp_path)
    with tarfile.open(tmp_path / "retained-free-evidence.tar.gz") as tar:
        assert not any(name.endswith("safetensors") for name in tar.getnames())
        log = json.load(tar.extractfile("runs/free-s1/train_log.json"))
        assert log["student"] == "model" and log["args"]["out"] == "run"
