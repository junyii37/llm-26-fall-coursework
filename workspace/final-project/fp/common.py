"""Shared constants and helpers: prompt format, answer extraction, grading, file IO."""
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("FP_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
OUT = ROOT / "outputs"
STUDENT = os.environ.get("FP_STUDENT", "Qwen/Qwen3-0.6B-Base")
REWRITER = os.environ.get("FP_REWRITER", "Qwen/Qwen3-8B")

CONDITIONS = ["long", "short", "rewrite", "answer"]
# Generated outputs that reach this text have started a new problem; treat as finished.
STOP_STRINGS = ["\n\nProblem:", "\nProblem:"]


def prompt(problem: str) -> str:
    return f"Problem: {problem.strip()}\n\nSolution:\n"


def answer_only(answer: str) -> str:
    return f"The final answer is $\\boxed{{{answer}}}$."


def last_boxed(text: str):
    """Content of the last \\boxed{...} (or \\fbox{...}), with balanced braces; None if absent."""
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k]
    return None


def is_equiv(gold: str, pred: str) -> bool:
    """Math-equivalence check (math_verify), with an exact-string shortcut."""
    if pred is None:
        return False
    if gold.strip() == pred.strip():
        return True
    from math_verify import parse, verify

    try:
        return bool(verify(parse(f"$\\boxed{{{gold}}}$"), parse(f"$\\boxed{{{pred}}}$")))
    except Exception:
        return False


def grade(gold: str, text: str, finished: bool) -> str:
    """One of correct / wrong / truncated / malformed (finished but no boxed answer)."""
    if not finished:
        return "truncated"
    pred = last_boxed(text)
    if pred is None:
        return "malformed"
    return "correct" if is_equiv(gold, pred) else "wrong"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
