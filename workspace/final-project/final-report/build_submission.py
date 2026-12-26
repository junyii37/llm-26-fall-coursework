"""Build the public project archive from an explicit allowlist of paper, code and evidence files."""
import csv
import io
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import budget_replay

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "final-report"
DEST = ROOT / "outputs/project-junyii37.zip"
REC = "experiment-record-2026-12-05"
CONTROL = "experiment-record-retained-free"
PILOT = "progress-2026-11-25"
REQUIRED = {"report/report.pdf", "code/README.md", "code/requirements.txt",
            "code/verify.py", "experiments/experiment_record.md", "experiments/budget_replay.json"}


def inspection_files(replay):
    """Expose the archived configs and all adapter logs without requiring nested extraction."""
    configs = {
        "evaluation/dev_limit_frozen.json": "dev_limit_frozen.json",
        "evaluation/manifest.json": "primary.json",
        "length-match-dec05-v2/manifest.json": "length_control.json",
        "manifest.json": "retained_free.json",
    }
    runs = set()
    for source in (budget_replay.ORIGINAL, budget_replay.CONTROL):
        with tarfile.open(source, "r|gz") as tar:
            for entry in tar:
                if entry.name in configs:
                    yield "experiments/configs/" + configs.pop(entry.name), tar.extractfile(entry).read()
                elif entry.name.endswith("/train_log.json"):
                    run = Path(entry.name).parent.name
                    runs.add(run)
                    yield f"experiments/logs/{run}.json", tar.extractfile(entry).read()
    if configs or len(runs) != 27:
        raise ValueError("Expected four configuration files and 27 training logs")
    csv_text = io.StringIO()
    writer = csv.writer(csv_text)
    writer.writerow(["split", "cap", "free_correct", "matched_correct", "public_correct",
                     "both_net", "one_net", "matched_minus_free_pp", "low_pp", "high_pp"])
    for split in ("dev", "test"):
        for cap, row in replay[split]["caps"].items():
            delta = row["matched_minus_free"]
            writer.writerow([split, cap, *[row[k]["correct"] for k in replay["arms"]],
                             delta["both_net"], delta["one_net"], delta["pp"], *delta["ci_pp"]])
    yield "experiments/results/output_limits.csv", csv_text.getvalue().encode()


def members():
    yield "report/report.pdf", (REPORT / "final-report-junyii37.pdf").read_bytes()
    for name in ("README.md", "requirements.txt", "verify.py", "experiment_record.md"):
        area = "experiments/" if name == "experiment_record.md" else "code/"
        yield area + name, (REPORT / "submission" / name).read_bytes()
    replay = budget_replay.summarize(budget_replay.load())
    yield "experiments/budget_replay.json", (json.dumps(replay, indent=2) + "\n").encode()
    yield from inspection_files(replay)
    sources = {
        "data": "prepare_stats.json problems.jsonl test.jsonl",
        PILOT: "pilot.py compare_prompts.py compare_caps.py trace_check.py",
        PILOT + "/evidence": ("answer_positions.jsonl baseline_summary.json cap_comparison_2048.json "
                              "cap_comparison_4096.json final_answer_review.json li_training_window_audit.json "
                              "prompt_comparison.json trace_summary.json"),
        "final-report": ("final-report.tex references.bib acl.sty acl_natbib.bst generation-timings.csv "
                         "training-budget.pdf training-design.pdf output-budgets.pdf "
                         "plot_budget.py plot_comparisons.py budget_replay.py"),
        REC: ("analyze_errors.py audit.py error_audit.json "
              "length_matched_results.json main_paired_results.json main_runs.csv "
              "report-evidence.tar.gz"),
        CONTROL: ("audit.py paired-analysis.json results.json "
                  "retained-free-evidence.tar.gz smoke-check.json telemetry.csv "
                  "review.py review-labels.csv review-summary.json"),
        "tests": "test_retained_free.py test_retained_free_audit.py test_report_tables.py test_review.py test_budget_replay.py",
        "server": "retained_free.py run_retained_free.sh",
        "fp": "analyze.py common.py evaluate.py gen.py make_sets.py prepare.py rewrite.py train.py",
        "server/rocm_dec03": ("assay.py assay_fast.py env.sh eval_cache.py eval_kv_heads.py evaluate.sh "
                             "evaluation/compare_results.py gpu.py parallel.py parallel.sh "
                             "length-match-dec05/rewrite_matched.py"),
        "server/rocm_dec03/length-match-dec05-v2": ("check_pilot.py launch.sh recover.py rewrite_matched.py "
                                                   "run.sh study.py workers.sh"),
    }
    for prompt in ("", "li_prompt/"):
        for cap in ("", "cap_2048/", "cap_4096/"):
            for file in ("baseline.jsonl", "protocol.json"):
                key = f"{PILOT}/evidence/{prompt}{cap}{file}"
                yield "experiments/" + key, (ROOT / key).read_bytes()
    for folder, names in sources.items():
        for name in names.split():
            key = folder + "/" + name
            area = "code/" if name.endswith((".py", ".sh")) or (
                folder == "final-report" and not name.endswith(".csv")) else "experiments/"
            yield area + key, (ROOT / key).read_bytes()


def build():
    DEST.parent.mkdir(exist_ok=True)
    entries = list(members())
    names = {name for name, _ in entries}
    if len(entries) != len(names) or not REQUIRED.issubset(names):
        raise ValueError("Missing or duplicate submission files")
    with TemporaryDirectory(dir=DEST.parent) as folder:
        tmp = Path(folder) / DEST.name
        with ZipFile(tmp, "w") as out:
            for key, data in entries:
                if (not data or b"/home/tione/" in data or b"/Users/" in data
                        or Path(key).parts[0] not in ("report", "code", "experiments")
                        or ".." in Path(key).parts):
                    raise ValueError(key)
                info = ZipInfo(key)
                info.create_system = 3
                info.external_attr = (0o100755 if key.endswith(".sh") else 0o100644) << 16
                out.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(tmp) as check:
            if check.testzip() or names != set(check.namelist()):
                raise ValueError("ZIP integrity error")
            for key, data in entries:
                if data != check.read(key):
                    raise ValueError(key)
        tmp.replace(DEST)
    print(f"Verified {len(names)} files in {DEST} ({DEST.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()
