"""Generate the two main vector figures from the original training and prediction records."""
import json
import math
import tarfile
from pathlib import Path
from statistics import mean

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

from budget_replay import CAPS, ORIGINAL, ROOT, analyze, load

HERE = Path(__file__).resolve().parent
INK, GREY, RULE = "#242433", "#5A606E", "#C1CDD1"
FREE, MATCH, PUBLIC = "#107570", "#805487", "#69737D"
SECONDARY, FAINT, TRACE = "#646C7E", "#747C82", "#63667B"
NEGATIVE, POSITIVE = "#DFF2ED", "#EFE5F4"
BARS = dict(long="#A9B4C3", public="#C1C9CF", answer="#B6BFCE",
            matched="#BD9FC8", free="#6DBEB3")
ROMAN, BOLD, ITALIC = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
UNIT, NUMFACE = ROMAN, ROMAN
LABEL, NUMBER, TICK, SCORE = 9.1, 9.35, 8.55, 10.0
COLORS = dict(free=FREE, matched=MATCH, public=PUBLIC, long=SECONDARY, answer=FAINT)
NAMES = dict(free="Free", matched="Matched", public="Public short", long="Long", answer="Answer only")


class Figure(Canvas):
    """Typeset the figures at their final print size."""
    def __init__(self, filename, title, height):
        super().__init__(str(HERE / filename), pagesize=(470, height), invariant=True)
        self.setTitle(title)
        self.setAuthor("Junyi He")
        self.setLineJoin(1)

    def text(self, x, y, label, size=9.4, color=INK, align="left", face=ROMAN):
        self.setFillColor(HexColor(color))
        self.setFont(face, size)
        {"left": self.drawString, "mid": self.drawCentredString,
         "right": self.drawRightString}[align](x, y, str(label))

    def rule(self, x, y, u, v, color=RULE, width=.4):
        self.setStrokeColor(HexColor(color))
        self.setLineWidth(width)
        self.line(x, y, u, v)

    def point(self, x, y, arm, r=2.55):
        color = COLORS[arm]
        self.setFillColor(HexColor(color if arm != "free" else "#FFFFFF"))
        self.setStrokeColor(HexColor("#FFFFFF" if arm != "free" else color))
        self.setLineWidth(.6 if arm != "free" else 1.12)
        if arm == "public":
            p = self.beginPath()
            d = r * 1.25
            p.moveTo(x - d, y)
            p.lineTo(x, y + d)
            p.lineTo(x + d, y)
            p.lineTo(x, y - d)
            p.close()
            self.drawPath(p, fill=1, stroke=1)
        else:
            self.circle(x, y, r if arm != "free" else r-.45, stroke=1, fill=1)

    def panel(self, x, y, letter, heading, width):
        self.text(x, y, letter, 10, FREE, face=BOLD)
        self.text(x+15, y, heading, 10.15, INK, face=BOLD)
        self.rule(x, y-5.5, x+width, y-5.5, RULE, .48)

    def bar(self, x, y, length, arm):
        self.setFillColor(HexColor(BARS[arm]))
        self.roundRect(x, y-3.1, length, 6.2, min(1.2, length/2), stroke=0, fill=1)
        self.rule(x+length, y-3.1, x+length, y+3.1, COLORS[arm], .85)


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
    raw = {"free": "rewrite", "public": "short", "answer": "answer", "long": "long"}
    millions = {a: sets[f"eqex-{key}"]["response_tokens"] / 1e6 for a, key in raw.items()}
    coverage = {"free": manifest["pool"]}
    for arm in ("long", "public"):
        coverage[arm] = mean(sets[f"eqtok-{raw[arm]}-s{s}"]["n"] for s in (1, 2, 3))

    fig = Figure("training-design.pdf", "Training questions, token budgets and rewrite lengths", 125)
    panels = [
        ("A", "Fixed questions", "Response tokens per epoch (M)", millions,
         ("long", "public", "free", "answer"), ".2f"),
        ("B", "Fixed token budget", "Training questions per run", coverage,
         ("long", "public", "free"), ",.0f"),
        ("C", "Retained questions", "Mean tokens per solution", targets,
         ("public", "matched", "free"), ".0f"),
    ]
    for col, (letter, title, units, values, order, fmt) in enumerate(panels):
        left = 3 + 161*col
        fig.panel(left, 113, letter, title, 142)
        fig.text(left, 95, units, TICK, GREY, face=UNIT)
        for i, arm in enumerate(order):
            y = 87 - (i+.5) * 83 / len(order)
            fig.text(left, y-3, NAMES[arm], LABEL, INK)
            fig.bar(left+60, y, 48 * values[arm]/max(values.values()), arm)
            fig.text(left+142, y-3, format(values[arm], fmt), NUMBER, INK, "right")
    fig.save()


def curve(data):
    stats = analyze(data)
    caps = stats["caps"]
    fig = Figure("output-budgets.pdf", "The output limit changes the ranking on MATH-500", 184)
    fig.panel(3, 172, "A", "MATH-500 accuracy (%)", 214)
    fig.panel(240, 172, "B", "Matched minus Free (pp)", 226)
    x1, x2 = 43, 142
    for x, cap in ((x1, 512), (x2, 3072)):
        fig.text(x, 149, f"{cap:,} tokens", LABEL, GREY, "mid", UNIT)
        fig.rule(x, 30, x, 143, RULE, .55)

    def height(accuracy):
        return 34 + (accuracy - 37) * 7.8

    for arm in ("public", "free", "matched"):
        a, b = [caps[str(limit)][arm]["accuracy"] for limit in (512, 3072)]
        left, right = height(a), height(b)
        color = COLORS[arm]
        if arm == "public":
            fig.setDash(2.4, 2.2)
        fig.rule(x1, left, x2, right, color, .95 if arm == "public" else 1.45)
        fig.setDash()
        for x, y in ((x1, left), (x2, right)):
            fig.point(x, y, arm, 3.0)
        fig.text(x1-9, left-3.25, f"{a:.2f}", SCORE, color, "right", NUMFACE)
        fig.text(x2+8, right-3.25, f"{b:.2f}", SCORE, color, "left", NUMFACE)
        fig.text(x2+37.5, right-3.1, NAMES[arm], LABEL, color)
    change = stats["change_512_to_3072"]
    low, high = change["ci_pp"]
    fig.text(6, 6.2, "Change in gap", LABEL, GREY, face=UNIT)
    fig.text(77, 6.2, f"+{change['pp']:.2f} pp", SCORE, INK, face=BOLD)
    fig.text(133, 6.2, f"95% CI  [{low:.2f}, {high:.2f}]", TICK, GREY)

    def x_at(cap):
        return 266 + math.log2(cap/256) * 37.25

    def y_at(diff):
        return 109 + 4.8 * diff

    def cumulative(arm):
        lengths, finished, correct = data[arm]
        counts = np.bincount(lengths[finished & correct], minlength=8193)
        return counts.cumsum()

    # The line follows the observed completions, including ties and reversals.
    difference = cumulative("matched") - cumulative("free")
    gap = difference * (100 / data["free"][0].size)
    pts = [(x_at(256), y_at(gap[256]))]
    for t in np.flatnonzero(np.diff(difference)) + 1:
        if t > 256:
            pts += [(x_at(t), y_at(gap[t-1])), (x_at(t), y_at(gap[t]))]
    pts.append((x_at(8192), y_at(gap[8192])))

    def path(fill=False):
        line = fig.beginPath()
        line.moveTo(*pts[0])
        for xy in pts[1:]:
            line.lineTo(*xy)
        if fill:
            line.lineTo(x_at(8192), y_at(0))
            line.lineTo(x_at(256), y_at(0))
            line.close()
        return line

    for bottom, top, shade in ((0, y_at(0), NEGATIVE), (y_at(0), 164, POSITIVE)):
        fig.saveState()
        box = fig.beginPath()
        box.rect(255, bottom, 210, top-bottom)
        fig.clipPath(box, stroke=0, fill=0)
        fig.setFillColor(HexColor(shade))
        fig.drawPath(path(True), stroke=0, fill=1)
        fig.restoreState()

    for tick in (-15, -10, -5, 0, 5):
        y = y_at(tick)
        if tick != 0:
            fig.setDash(1.1, 1.65)
        fig.rule(261, y, 461, y, GREY if tick == 0 else RULE, .55 if tick == 0 else .35)
        fig.setDash()
        fig.text(255, y-3, str(tick).replace("-", "−"), TICK, GREY, "right")
    fig.setStrokeColor(HexColor(TRACE))
    fig.setLineWidth(.88)
    fig.drawPath(path())

    for cap in CAPS:
        x = x_at(cap)
        effect = caps[str(cap)]["matched_minus_free"]
        delta = effect["pp"]
        if abs(gap[cap] - delta) > 1e-5:
            raise ValueError("Accuracy curve and paired estimates disagree")
        low, high = map(y_at, effect["ci_pp"])
        mark = cap in (512, 3072)
        arm = {512: "free", 3072: "matched"}.get(cap, "long")
        color = COLORS[arm]
        fig.rule(x, low, x, high, color, 1.05 if mark else .7)
        for y in low, high:
            fig.rule(x-2.25, y, x+2.25, y, color, .9 if mark else .65)
        fig.point(x, y_at(delta), arm, 3.05 if mark else 2.0)
        if mark:
            fig.text(x, low-21.25 if delta < 0 else high+6, f"{delta:+.2f}".replace("-", "−"),
                     SCORE, color, "mid", BOLD)
        if cap in (256, 512, 1024, 3072, 8192):
            fig.text(x, 17.5, f"{cap:,}", TICK, color if mark else GREY, "mid",
                     BOLD if mark else ROMAN)
    fig.text(360, 2.8, "Output limit in tokens (log scale)", TICK, GREY, "mid", UNIT)
    fig.save()


if __name__ == "__main__":
    design()
    curve(load()["test"])
