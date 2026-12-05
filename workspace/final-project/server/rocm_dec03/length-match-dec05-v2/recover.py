"""Resume this experiment after its controller exits, including exits without a status file."""
import fcntl
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"


def complete():
    try:
        result = json.loads((ROOT / "results.json").read_text())
        return all(
            len(result[f"{split}-{cap}"]["seed_accuracy_pct"][name]) == 3
            for split in ("dev", "test") for cap in (3072, 8192) for name in ("matched", "public")
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def saved_work():
    return tuple(sum(1 for _ in ROOT.glob(pattern)) for pattern in
                 ("formal/*.jsonl", "outputs/runs/*/train_log.json", "eval/*/*/*.jsonl"))


def monitor():
    prior = None
    failures = 0
    while True:
        # run.sh and its workers inherit the original controller lock. Also wait for
        # surviving workers when their parent dies before considering a restart.
        with (ROOT / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if complete():
                print("Verified final result for both splits, caps, arms and three seeds.", flush=True)
                return
        progress = saved_work()
        failures = failures + 1 if progress == prior else 0
        if failures >= 3:
            raise RuntimeError(f"Three recoveries without further output at {progress}; see controller.log")
        print(time.strftime("%F %T"), "resuming saved work", progress, "attempt", failures + 1, flush=True)
        prior = progress
        with (LOGS / "controller.log").open("a") as log:
            rc = subprocess.run(["bash", str(ROOT / "run.sh")], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT).returncode
        print("controller exit", rc, flush=True)
        if rc:
            time.sleep(15)


if __name__ == "__main__":
    with (ROOT / "recovery.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("Waiting for the current controller lock.", flush=True)
        monitor()
