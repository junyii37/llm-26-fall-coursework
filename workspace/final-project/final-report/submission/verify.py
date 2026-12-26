"""Reconstruct the analysis layout in a clean directory and verify an extracted submission."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CODE = Path(__file__).resolve().parent
BUNDLE = CODE.parent
EVIDENCE = BUNDLE / "experiments"
FOLDERS = ("data", "experiment-record-2026-12-05", "experiment-record-retained-free",
           "final-report", "fp", "progress-2026-11-25", "server", "tests")


def prepare(dest):
    if not (BUNDLE / "report/report.pdf").is_file() or not (EVIDENCE / "budget_replay.json").is_file():
        raise FileNotFoundError("Run from the extracted project ZIP, keeping all three folders together.")
    dest.mkdir(parents=True, exist_ok=False)
    for folder in FOLDERS:
        for base in (CODE, EVIDENCE):
            if (base / folder).is_dir():
                shutil.copytree(base / folder, dest / folder, dirs_exist_ok=True)
    shutil.copyfile(BUNDLE / "report/report.pdf", dest / "final-report/final-report-junyii37.pdf")


def verify(work, full):
    def run(*args, capture=False):
        return subprocess.run([sys.executable, *args], cwd=work, check=True, text=True,
                              stdout=subprocess.PIPE if capture else None).stdout

    run("-m", "pytest", "-q", "tests")
    actual = json.loads(run("final-report/budget_replay.py", capture=True))
    if actual != json.loads((EVIDENCE / "budget_replay.json").read_text()):
        raise ValueError("Replay differs from the submitted results")
    print("Verified nine output limits for both splits, the paired change and the equal-token comparison.", flush=True)
    if full:
        original = json.loads(run("experiment-record-2026-12-05/audit.py", "--regrade", capture=True))
        if original["predictions_checked"] != 17500 or not original["math_verify_regraded"]:
            raise ValueError("The primary archive was not fully regraded")
        print("Verified 17,500 original predictions and the development rule.", flush=True)
        run("experiment-record-retained-free/audit.py")
        run("experiment-record-retained-free/review.py")
        print("Full offline audit passed for all 19,600 predictions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--full", action="store_true", help="Also regrade the two archives and check the review.")
    action.add_argument("--prepare", type=Path, metavar="NEW_DIRECTORY",
                        help="Create a separate working tree for manual analysis, then exit.")
    args = parser.parse_args()
    if args.prepare is not None:
        prepare(args.prepare.resolve())
        print(args.prepare.resolve())
        return
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) / "study"
        prepare(work)
        verify(work, args.full)


if __name__ == "__main__":
    main()
