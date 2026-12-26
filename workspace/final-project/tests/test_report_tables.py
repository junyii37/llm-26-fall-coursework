"""Cross-check the seven original tables and the new budget table against the archived numerical evidence."""
import csv
import json
import re
import runpy
import statistics
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "experiment-record-2026-12-05"
NEW = ROOT / "experiment-record-retained-free"
PAPER = (ROOT / "final-report/final-report.tex").read_text()
SCORES = json.loads((NEW / "results.json").read_text())["scores"]
ANALYSIS = json.loads((NEW / "paired-analysis.json").read_text())["scores"]["test-3072"]


def rows(label, skip=1):
    """Read only data rows. Ignore textual labels and LaTeX formatting."""
    before, _ = PAPER.split(r"\label{tab:" + label + "}")
    table = before.rsplit(r"\begin{table", 1)[1]
    result = []
    for line in table.split(r"\midrule", 1)[1].splitlines():
        if "&" not in line or not line.endswith(r"\\"):
            continue
        fields = line.split("&")[skip:]
        if fields:
            result.append([float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?",
                                                        re.sub(r"(?<=\d),(?=\d{3}\b)", "", " ".join(fields)))])
    return result


def test_primary_accuracy_and_all_outcome_columns():
    with (OLD / "main_runs.csv").open() as stream:
        runs = list(csv.DictReader(stream))
    keys = ("dev_accuracy", "test_accuracy", "test_wrong_rate", "test_truncated_rate",
            "test_malformed_rate", "test_accuracy_at_max")
    conditions = ("base", "eqex-long", "eqex-rewrite", "eqex-short", "eqex-answer", "eqtok-long", "eqtok-short")
    rates = []
    for name in conditions:
        group = [r for r in runs if r["run"] == name or r["run"].startswith(name + "-s")]
        rates.append([round(100 * statistics.mean(float(r[k]) for r in group), 2) for k in keys])
    acc = [r[1] for r in rates]
    assert rows("main") == [[acc[3], acc[6]], [acc[2]] * 2, [acc[1], acc[5]], [acc[4]], [acc[0]] * 2]
    for arm in ("free", "matched", "public"):
        m = SCORES["test-3072"]["metrics"][arm]
        values = [SCORES["dev-3072"]["metrics"][arm]["accuracy_pct"], m["accuracy_pct"], m["wrong_pct"],
                  m["truncated_pct"], m["malformed_pct"], SCORES["test-8192"]["metrics"][arm]["accuracy_pct"]]
        rates.append([round(x, 2) for x in values])
    assert rows("rates", skip=2) == rates


def test_completion_pairs():
    original = runpy.run_path(str(OLD / "audit.py"))
    runs = {}
    with tarfile.open(OLD / "report-evidence.tar.gz") as tar:
        for item in tar:
            if re.fullmatch(r"evaluation/eval/eqex-(long|rewrite)-s[123]/test\.jsonl", item.name):
                runs[item.name.split("/")[2]] = original["read_rows"](tar.extractfile(item).read())
    primary = original["compare"](runs, 3072, "eqex-long", "eqex-rewrite")
    retained = ANALYSIS["transitions"]["matched_minus_free"]
    expected = []
    for result in (primary, retained):
        c = Counter(result["cells"])
        for group in ("both", "one", "neither", "all"):
            counts = Counter({k: v for k, v in c.items() if group == "all" or
                              ("both", "one", "neither")[k.count("T")] == group})
            wins = counts["WC"] + counts["TC"]
            losses = counts["CW"] + counts["CT"]
            expected.append([sum(counts.values()), wins, losses, wins - losses])
    assert rows("completion") == expected


def test_retained_seeds_and_paired_intervals():
    test = SCORES["test-3072"]
    expected = []
    for name in ("public", "matched", "free"):
        m = test["metrics"][name]
        expected.append([round(x, 2) for x in [*m["seed_accuracy_pct"], m["accuracy_pct"], m["truncated_pct"]]])
    assert rows("retained") == expected
    items = [test["contrasts"][k] for k in ("matched_minus_free", "public_minus_free",
                                            "public_minus_matched", "free_minus_full")]
    items += [ANALYSIS["gaps"][k] for k in ("filtering_and_exposure", "change_in_gap")]
    assert rows("contrasts") == [[round(x, 2) for x in [d["difference_pp"], *d["question_bootstrap_95_pp"]]]
                                  for d in items]


def test_masked_error_table_and_seed_sensitivity():
    review = json.loads((NEW / "review-summary.json").read_text())
    totals = review["labels_by_credit"]["both"]
    labels = ["reasoning", "calculation", "omission", "reporting", "sound"]
    counts = [[totals[name][label] for name in ("credited", "uncredited")] for label in labels]
    assert rows("review") == [*counts, list(map(sum, zip(*counts)))]
    credited = {row["case"] for row in review["key"]
                if row["grade"] == "correct" and row["label"] != "sound"}
    assert set(re.findall(r"\\item\[(\d\d[AB])\]", PAPER)) == credited
    stats = review["seed_sensitivity_pp"]["3072"]
    assert [entry["omit"] for entry in stats] == [None, 1, 2, 3]
    assert rows("seeds") == [[round(entry[k], 2) for k in ("gain", "low", "high")] for entry in stats]


def test_all_output_limits():
    replay = runpy.run_path(str(ROOT / "final-report/budget_replay.py"))
    counts = replay["analyze"](replay["load"]()["test"])["caps"]
    expected = []
    for cap, entry in counts.items():
        delta = entry["matched_minus_free"]
        values = [entry[name]["correct"] for name in ("free", "matched", "public")]
        effects = [delta["pp"], *delta["ci_pp"]]
        expected.append([int(cap), *values, delta["both_net"], delta["one_net"],
                         *[round(x, 2) for x in effects]])
    assert rows("limits", skip=0) == expected
