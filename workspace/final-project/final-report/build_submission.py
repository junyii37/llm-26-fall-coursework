"""Package only the completed study, with fixed metadata and no runtime directories."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "final-report/final-project-Junyi-He.zip"
REC = "experiment-record-2026-12-05"
CONTROL = "experiment-record-retained-free"
PILOT = "progress-2026-11-25"


def members():
    checkpoints = {
        "../projects/proposal-何俊懿-26210980043.pdf": "checkpoints/proposal-Junyi-He.pdf",
        "progress-2026-11-25/progress-report-Junyi-He.pdf": "checkpoints/progress-report-Junyi-He.pdf",
    }
    guide = (ROOT / "SUBMISSION.md").read_text()
    for src, name in checkpoints.items():
        guide = guide.replace(src, name)
        yield name, (ROOT / src).read_bytes()
    yield "README.md", guide.encode()
    yield "gpu-plan.md", (ROOT / "gpu-plan.md").read_bytes()
    sources = {
        "data": "prepare_stats.json problems.jsonl test.jsonl",
        PILOT: "pilot.py compare_prompts.py compare_caps.py trace_check.py",
        PILOT + "/evidence": ("answer_positions.jsonl baseline_summary.json cap_comparison_2048.json "
                              "cap_comparison_4096.json final_answer_review.json li_training_window_audit.json "
                              "prompt_comparison.json trace_summary.json"),
        "final-report": ("final-report-Junyi-He.pdf final-report.tex references.bib acl.sty "
                         "acl_natbib.bst training-budget.pdf plot_budget.py experiment-record.md generation-timings.csv"),
        REC: ("README.md acc_vs_tokens.pdf acc_vs_tokens.png analyze_errors.py audit.py error_audit.json "
              "experimental-results.md length_matched_results.json main_paired_results.json main_runs.csv "
              "report-evidence.tar.gz"),
        CONTROL: ("README.md analysis.md audit.py paired-analysis.json results.json "
                  "retained-free-evidence.tar.gz smoke-check.json telemetry.csv "
                  "review.py review-labels.csv review-summary.json"),
        "tests": "test_retained_free.py test_retained_free_audit.py test_report_tables.py test_review.py",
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
                yield key, (ROOT / key).read_bytes()
    for folder, names in sources.items():
        for name in names.split():
            key = folder + "/" + name
            yield key, (ROOT / key).read_bytes()


if __name__ == "__main__":
    tmp = DEST.with_suffix(".tmp")
    with ZipFile(tmp, "w") as out:
        for key, data in members():
            if not data or b"/home/tione/" in data or b"/Users/" in data:
                raise ValueError(key)
            info = ZipInfo(key)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            out.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(tmp) as check:
        if check.testzip() or len(check.namelist()) != len(set(check.namelist())):
            raise ValueError("ZIP integrity error")
        for name, data in members():
            if data != check.read(name):
                raise ValueError(name)
    tmp.replace(DEST)
    print(DEST, DEST.stat().st_size)
