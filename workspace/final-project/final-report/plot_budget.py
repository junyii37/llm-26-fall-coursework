"""Recreate the training-cost and accuracy comparison from the original runs."""
import csv
import statistics
from pathlib import Path

from plot_comparisons import BOLD, COLORS, FREE, Figure, GREY, INK, LABEL, NAMES, NUMBER, ROMAN, RULE, TICK, UNIT

ROOT = Path(__file__).resolve().parent
RECORD = ROOT.parent / "experiment-record-2026-12-05"


def draw(source, dest):
    with source.open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 19 or len({r["run"] for r in rows}) != 19:
        raise ValueError("Expected one baseline and 18 trained models")
    base = next(float(r["test_accuracy"]) * 100 for r in rows if r["run"] == "base")
    fig = Figure(dest, "Training cost and MATH-500 accuracy at 3,072 tokens", 180)
    fig.text(2, 168, "Training target", LABEL + .65, face=BOLD)
    fig.text(90, 168, "Supervised tokens (M)", LABEL + .65, face=BOLD)
    fig.text(260, 168, "MATH-500 accuracy (%)", LABEL + .65, face=BOLD)
    fig.rule(2, 160, 468, 160, RULE, 0.5)

    def x(pct):
        return 260 + 3.7 * (pct - 10)

    for tick in (10, 20, 30, 40, 50):
        fig.text(x(tick), 2.8, str(tick), TICK, GREY, "mid")
        if tick != 20:
            fig.rule(x(tick), 13, x(tick), 141)
    fig.setDash(2, 2)
    fig.rule(x(base), 13, x(base), 142, GREY, .62)
    fig.setDash()
    fig.text(x(base), 147, f"Untuned  {base:.1f}%", TICK, GREY, "mid", UNIT)
    fig.text(2, 147, "Fixed questions", LABEL, INK, face=BOLD)
    fig.rule(2, 73, 235, 73, RULE)
    fig.text(2, 61, "Fixed token budget", LABEL, INK, face=BOLD)

    for regime, condition, y in [
        ("eqex", "long", 134), ("eqex", "short", 118), ("eqex", "rewrite", 102),
        ("eqex", "answer", 86), ("eqtok", "long", 48), ("eqtok", "short", 32),
        ("eqex", "rewrite", 16),
    ]:
        group = [r for r in rows if r["regime"] == regime and r["condition"] == condition]
        if sorted(r["seed"] for r in group) != ["1", "2", "3"]:
            raise ValueError(f"Missing seeds for {regime}-{condition}")
        scores = [float(r["test_accuracy"]) * 100 for r in group]
        tokens = statistics.mean(int(r["trained_response_tokens"]) for r in group) / 1e6
        avg, std = statistics.mean(scores), statistics.stdev(scores)
        arm = {"short": "public", "rewrite": "free"}.get(condition, condition)
        color = COLORS[arm]
        emphasis = arm == "free"
        label = FREE if emphasis else INK
        fig.text(10, y-3, NAMES[arm], LABEL, label)
        fig.bar(90, y, 108 * tokens / 15, arm)
        fig.text(231, y-3, f"{tokens:.2f}", NUMBER, label, "right")
        lo, hi = x(avg - std), x(avg + std)
        fig.rule(lo, y, hi, y, color, .88)
        for end in (lo, hi):
            fig.rule(end, y-3, end, y+3, color, .8)
        fig.point(x(avg), y, arm, 2.4)
        fig.text(468, y-3, f"{avg:.2f}", NUMBER, label, "right", BOLD if emphasis else ROMAN)
    fig.save()


if __name__ == "__main__":
    draw(RECORD / "main_runs.csv", ROOT / "training-budget.pdf")
