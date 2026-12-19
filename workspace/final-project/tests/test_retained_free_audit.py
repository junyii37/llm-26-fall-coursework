import io
import runpy
import tarfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "experiment-record-retained-free/audit.py"))


def test_inventory_excludes_weights_and_unsafe_entries(tmp_path):
    expected = audit["members"]()
    assert len(expected) == 149 and sum(n.endswith(".time.json") for n in expected) == 69
    for names, error in ((["manifest.json"], "Missing"), (["manifest.json"] * 2, "Unexpected"),
                         (["../results.json"], "Unexpected"), (["adapter.safetensors"], "Unexpected")):
        path = tmp_path / "archive.tar.gz"
        with tarfile.open(path, "w:gz") as out:
            for name in names:
                out.addfile(tarfile.TarInfo(name), io.BytesIO(b""))
        with pytest.raises(ValueError, match=error):
            audit["unpack"](path)


def test_step_checks_include_partial_batch_and_timestamps():
    tokens = [1] * 4051
    rows = [dict(step=i + 1, epoch=i // 127, loss=0.5, grad_norm=1, time=i + 1, lr=1e-4,
                 response_tokens=4051 * (i // 127) + min(4051, 32 * (i % 127 + 1)))
            for i in range(254)]
    audit["verify_steps"](rows, 1, tokens)
    rows[126]["response_tokens"] += 1
    with pytest.raises(ValueError, match="Batch"):
        audit["verify_steps"](rows, 1, tokens)
    rows[126]["response_tokens"] -= 1
    rows[127]["time"] = rows[126]["time"]
    with pytest.raises(ValueError, match="statistics"):
        audit["verify_steps"](rows, 1, tokens)


def test_paired_gap_decomposition_preserves_signs():
    y = {k: np.asarray([v] * 3) for k, v in {
        "public_full": [1, 1], "full": [0, 0], "public": [1, 0],
        "matched": [1, 0], "free": [0, 0]}.items()}
    terms = audit["gap_terms"](y)
    np.testing.assert_array_equal(terms["filtering_and_exposure"], [[0, 1]] * 3)
    np.testing.assert_array_equal(terms["change_in_gap"], terms["filtering_and_exposure"] + y["matched"] - y["free"])
    idx = np.array([[0, 0], [1, 1], [0, 1]])
    assert audit["contrast"](terms["change_in_gap"], idx)["question_bootstrap_95_pp"] == [100, 100]


def test_four_outcomes_and_inclusive_cap():
    rows = [dict(grade=g, n_tokens=n, finished=True)
            for g, n in (("wrong", 2), ("malformed", 1), ("correct", 3), ("correct", 4))]
    counts, metrics, _ = audit["measure"]({f"a-s{s}": rows for s in range(1, 4)}, "a", 3)
    assert counts[1] == dict(wrong=1, malformed=1, correct=1, truncated=1)
    assert metrics["accuracy_pct"] == 25
    assert metrics["mean_capped_tokens"] == 2.25
