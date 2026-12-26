"""Generate the two main vector figures from the original training and prediction records."""
import json
import math
import tarfile
from pathlib import Path
from statistics import mean

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

from budget_replay import ARMS, CAPS, ORIGINAL, ROOT, analyze, load

HERE = Path(__file__).resolve().parent
INK, GREY, RULE = "#172D41", "#465B70", "#CBD6E0"
BLUE, RUST, TEAL = "#1B5CAE", "#AB4615", "#007563"
COLORS = dict(free=BLUE, matched=RUST, public=TEAL, long="#48556C", answer="#758697")
NAMES = dict(free="Free", matched="Matched", public="Public short", long="Long", answer="Answer only")


class Figure(Canvas):
    def __init__(self, filename, title, height):
        super().__init__(str(HERE / filename), pagesize=(470, height), invariant=True)
        self.setTitle(title)
        self.setAuthor("Junyi He")

    def text(self, x, y, label, size=9, color=INK, align="left", bold=False):
        self.setFillColor(HexColor(color))
        self.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        {"left": self.drawString, "mid": self.drawCentredString,
         "right": self.drawRightString}[align](x, y, str(label))

    def rule(self, x, y, u, v, color=RULE, width=0.55):
        self.setStrokeColor(HexColor(color))
        self.setLineWidth(width)
        self.line(x, y, u, v)

    def block(self, x, y, w, h, color):
        self.setFillColor(HexColor(color))
        self.rect(x, y, w, h, stroke=0, fill=1)

    def point(self, x, y, arm, r=2.7):
        self.setFillColor(HexColor(COLORS[arm]))
        self.setStrokeColor(HexColor("#FFFFFF"))
        self.setLineWidth(0.6)
        if arm == "matched":
            self.rect(x-r, y-r, r*2, r*2, fill=1, stroke=1)
        elif arm == "public":
            p = self.beginPath()
            p.moveTo(x, y+r*1.43)
            p.lineTo(x-r*1.28, y-r)
            p.lineTo(x+r*1.28, y-r)
            p.close()
            self.drawPath(p, fill=1, stroke=1)
        else:
            self.circle(x, y, r, fill=1, stroke=1)


def design():
    with tarfile.open(ORIGINAL) as archive:
        manifest = json.load(archive.extractfile("evaluation/manifest.json"))
        kept = [row for member in archive if member.name.startswith("length-match-dec05-v2/formal/")
                and member.name.endswith(".jsonl") for row in map(json.loads, archive.extractfile(member))
                if row["rewrite"]]
    free = json.loads((ROOT / "experiment-record-retained-free/results.json").read_text())["manifest"]
    if len(kept) != free["n"]:
        raise ValueError("Mismatched retained sets")
    targets = {"free": free["tokens_per_epoch"] / len(kept),
               "public": mean(r["target"] for r in kept), "matched": mean(r["tokens"] for r in kept)}
    sets = manifest["sets"]
    fig = Figure("training-design.pdf", "Training comparisons and data allocation", 130)
    for x, title, subtitle in [(3, "Training target", "Response source"),
                               (87, "A   Same questions", "Tokens per epoch (M)"),
                               (219, "B   Same token budget", "Questions per seed"),
                               (353, "C   Retained subset", "Mean target length")]:
        fig.text(x, 118, title, 9.8, bold=True)
        fig.text(x, 105, subtitle, 8.9, GREY)
    fig.rule(2, 99, 468, 99, INK, 0.85)
    for x in (79, 210, 345):
        fig.rule(x, 7, x, 127)
    for i, arm in enumerate(("long", "public", "free", "matched", "answer")):
        y = 88 - 18*i
        color = COLORS[arm]
        fig.text(3, y-3, NAMES[arm], 9.3, color, bold=True)
        for start in [87, 219, 353]:
            fig.rule(start, y, start+65, y, "#E8EDF2", 5.5)
        def bar(start, fraction, right, label):
            fig.block(start, y-2.75, max(0.9, 65*fraction), 5.5, color)
            fig.text(right, y-3, label, 9, INK, "right")
        def omit(start):
            fig.block(start, y-3, 66, 6, "#FFFFFF")
            fig.text(start, y-3, "—", 9, GREY)
        raw = {"free": "rewrite", "public": "short"}.get(arm, arm)
        if arm != "matched":
            n = sets[f"eqex-{raw}"]["response_tokens"]
            bar(87, n/7_500_000, 196, f"{n/1e6:.2f}")
        else:
            omit(87)
        if arm in ("long", "free", "public"):
            counts = ([manifest["pool"]] if arm == "free" else
                      [sets[f"eqtok-{raw}-s{s}"]["n"] for s in (1, 2, 3)])
            label = f"{min(counts):,}–{max(counts):,}" if len(counts) > 1 else f"{counts[0]:,}"
            bar(219, mean(counts)/manifest["pool"], 338, label)
        else:
            omit(219)
        if arm in targets:
            bar(353, targets[arm]/450, 455, f"{targets[arm]:.0f}")
        else:
            omit(353)
    fig.rule(2, 5, 468, 5, INK, 0.85)
    fig.save()


def curve(data):
    stats = analyze(data)["caps"]
    fig = Figure("output-budgets.pdf", "Accuracy and paired effects by output limit", 189)
    fig.text(2, 178, "A   MATH-500 accuracy (%)", 10.4, bold=True)
    fig.text(260, 178, "B   Matched minus Free (points)", 10.4, bold=True)
    fig.rule(249, 3, 249, 187)
    for x0, arm in zip((8, 59, 131), ARMS):
        fig.point(x0, 162, arm)
        fig.text(x0+7, 159, NAMES[arm], 9.2, COLORS[arm], bold=True)
    fig.text(260, 159, "Limit", 8.6, GREY)
    fig.text(378, 159, "Paired 95% interval", 8.6, GREY, "mid")
    fig.text(468, 159, "Gap", 8.6, GREY, "right")

    def x(cap):
        return 22 + 41*math.log2(cap/256)

    def y(pct):
        return 30 + (pct-10)*2.63

    for tick in (10, 20, 30, 40, 50):
        fig.rule(22, y(tick), 227, y(tick))
        fig.text(16, y(tick)-3, tick, 8.7, GREY, "right")
    for cap in (256, 512, 1024, 2048, 4096, 8192):
        fig.text(x(cap), 17, f"{cap:,}", 8.7, GREY, "mid")
        fig.rule(x(cap), 26, x(cap), 30, GREY)
    for cap in (512, 3072):
        fig.setDash(2, 2)
        fig.rule(x(cap), 30, x(cap), 144, "#8296A7", 0.85)
        fig.setDash()
    for arm in ARMS:
        length, finished, correct = data[arm]
        counts = np.bincount(length[finished & correct], minlength=8193).cumsum()
        points = fig.beginPath()
        points.moveTo(x(256), y(100*counts[256]/length.size))
        for length_i in np.flatnonzero(np.diff(counts)) + 1:
            if length_i > 256:
                points.lineTo(x(length_i), y(100*counts[length_i-1]/length.size))
                points.lineTo(x(length_i), y(100*counts[length_i]/length.size))
        points.lineTo(x(8192), y(100*counts[8192]/length.size))
        fig.setStrokeColor(HexColor(COLORS[arm]))
        fig.setLineWidth(1.45)
        fig.drawPath(points)
        for c in (256, 512, 1024, 3072, 8192):
            fig.point(x(c), y(stats[str(c)][arm]["accuracy"]), arm)
    fig.rule(22, 30, 227, 30, GREY)
    fig.text(123, 3, "Output limit in tokens (log scale)", 9.1, INK, "mid")

    def axis(diff):
        return 298 + (diff + 17)*5.36

    for i, cap in enumerate(CAPS):
        if cap in (512, 3072):
            fig.block(257, 138-13.25*i, 213, 13, "#EEF4FA")
    for tick in (-15, -10, -5, 0, 5):
        fig.rule(axis(tick), 30, axis(tick), 151, INK if tick==0 else RULE, 0.95 if tick==0 else 0.5)
        fig.text(axis(tick), 17, str(tick).replace("-", "−"), 8.7, GREY, "mid")
    for i, cap in enumerate(CAPS):
        yy = 144-13.25*i
        result = stats[str(cap)]["matched_minus_free"]
        lo, hi = map(axis, result["ci_pp"])
        diff = result["pp"]
        color = BLUE if diff < 0 else RUST
        fig.text(283, yy-3, f"{cap:,}", 8.9, INK, "right", cap in (512, 3072))
        fig.text(468, yy-3, f"{diff:+.2f}".replace("-", "−"), 8.9, color, "right", True)
        fig.rule(lo, yy, hi, yy, color, 1.15)
        for end in (lo, hi):
            fig.rule(end, yy-2, end, yy+2, color, 0.85)
        fig.point(axis(diff), yy, "free" if diff < 0 else "matched", 2.6)
    fig.text(308, 3, "Free leads", 8.8, BLUE, "left", True)
    fig.text(446, 3, "Matched leads", 8.8, RUST, "right", True)
    fig.save()


if __name__ == "__main__":
    design()
    curve(load()["test"])
