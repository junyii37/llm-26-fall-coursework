"""Recreate the paper's vector figure from the archived per-run results."""
import csv
import math
import statistics
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
RECORD = ROOT.parent / "experiment-record-2026-12-05"


def draw(source, dest):
    with source.open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 19 or len({r["run"] for r in rows}) != 19:
        raise ValueError("Expected one baseline and 18 trained models")
    ink, gray, grid = "#192C3A", "#516477", "#DBE3EA"
    blue, green, plum = "#28559A", "#007561", "#843E65"
    canvas = Canvas(str(dest), pagesize=(470, 171), invariant=True)
    canvas.setTitle("MATH-500 accuracy and supervised response tokens")
    canvas.setAuthor("Junyi He")

    def x(tokens):
        return 34 + 411 * math.log10(tokens / 1e5) / math.log10(200)

    def y(acc):
        return 31 + (acc - 10) * 2.62

    def line(x1, y1, x2, y2, color, w=0.55):
        canvas.setLineWidth(w)
        canvas.setStrokeColor(HexColor(color))
        canvas.line(x1, y1, x2, y2)

    def label(left, bottom, msg, color=gray, size=9, align="left", bold=False):
        canvas.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        canvas.setFillColor(HexColor(color))
        method = {"center": canvas.drawCentredString, "left": canvas.drawString, "right": canvas.drawRightString}
        method[align](left, bottom, msg)

    for acc in range(10, 51, 10):
        line(34, y(acc), 445, y(acc), grid)
        label(27, y(acc) - 3, str(acc), align="right")
    for t in (0.1, 0.3, 1, 3, 10, 20):
        line(x(t * 1e6), 31, x(t * 1e6), 28, gray)
        label(x(t * 1e6), 17, str(t), align="center")
    label(34, 157, "MATH-500 accuracy (%)", ink, 10, bold=True)
    label(239, 3, "Supervised response tokens across two epochs (millions, log scale)", ink, 9, "center")
    base = next(float(r["test_accuracy"]) * 100 for r in rows if r["run"] == "base")
    canvas.setDash(3, 2)
    line(34, y(base), 445, y(base), gray, 0.8)
    canvas.setDash()
    label(442, y(base) + 4, f"Untuned  {base:.1f}%", align="right")
    for regime, condition, text, color, dx, dy, align in [
        ("eqex", "answer", "Answer only", gray, 9, -3, "left"),
        ("eqtok", "short", "Public short", green, -10, -3, "right"),
        ("eqex", "short", "Public short", green, 10, -3, "left"),
        ("eqex", "rewrite", "Rewrite (shared)", plum, -10, -3, "right"),
        ("eqtok", "long", "Long", blue, -10, -3, "right"),
        ("eqex", "long", "Long", blue, -9, -3, "right"),
    ]:
        group = [r for r in rows if r["regime"] == regime and r["condition"] == condition]
        if sorted(r["seed"] for r in group) != ["1", "2", "3"]:
            raise ValueError(f"Missing seeds for {regime}-{condition}")
        scores = [float(r["test_accuracy"]) * 100 for r in group]
        px = x(statistics.mean(int(r["trained_response_tokens"]) for r in group))
        avg = statistics.mean(scores)
        py = y(avg)
        err = statistics.stdev(scores) * 2.62
        line(px, py - err, px, py + err, color, 1.1)
        for h in (py - err, py + err):
            line(px - 3, h, px + 3, h, color, 1.1)
        canvas.setFillColor(HexColor(color if regime == "eqex" else "#FFFFFF"))
        if regime == "eqex":
            canvas.circle(px, py, 2.75, stroke=1, fill=1)
        else:
            canvas.rect(px - 2.7, py - 2.7, 5.4, 5.4, stroke=1, fill=1)
        caption = f"{text}  {avg:.2f}"
        width = canvas.stringWidth(caption, "Helvetica-Bold", 9)
        canvas.setFillColor(HexColor("#FFFFFF"))
        canvas.rect(px + dx - (width if align == "right" else 0) - 1, py + dy - 2,
                    width + 2, 11, stroke=0, fill=1)
        label(px + dx, py + dy, caption, color, 9, align, True)
    line(34, 31, 445, 31, gray)
    canvas.setFillColor(HexColor(ink))
    canvas.circle(240, 160, 2.8, stroke=0, fill=1)
    label(248, 157, "Same questions", ink)
    canvas.setStrokeColor(HexColor(ink))
    canvas.setLineWidth(1)
    canvas.rect(341, 157.3, 5.4, 5.4, stroke=1, fill=0)
    label(352, 157, "Same token budget", ink)
    canvas.save()


if __name__ == "__main__":
    draw(RECORD / "main_runs.csv", ROOT / "training-budget.pdf")
