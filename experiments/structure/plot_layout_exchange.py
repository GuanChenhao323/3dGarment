"""Within-layout exchange effects and design-weighted intervals from sealed tables."""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "paper/layout_exchange.svg"
INK = "#132E41"
NOTE = "#425D6F"
HUES = ("#006d69", "#a24813")
LABELS = {
    "complete": "Complete assignment",
    "full_rule": "Correct commands",
    "verified": "Verified geometry",
    "joint": "Joint success",
    "iou_ppm": "Mean panel IoU",
    "f1_ppm": "Stitch F1",
}


def plot():
    with (ROOT / "reports/layout_exchange_intervals.csv").open(encoding="ascii") as f:
        rows = {
            (r["contrast"], r["metric"]): [
                int(r[k]) / 10000 for k in ("difference", "low", "high")
            ]
            for r in csv.DictReader(f)
            if r["metric"] in LABELS and r["contrast"] in ("geometry", "commands")
        }
    bounds = [v for vs in rows.values() for v in vs]
    step = next(
        u
        for u in (0.5, 1, 2, 2.5, 5, 10, 15, 20, 25, 50)
        if max(0, max(bounds)) - min(0, min(bounds)) <= u * 5
    )
    low = min(-1, math.floor(min(bounds) / step))
    high = max(1, math.ceil(max(bounds) / step))

    def x(v):
        return round(237 + 486 * (v / step - low) / (high - low), 2)

    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 560" width="1020" height="560" role="img" aria-labelledby="title desc">',
        '<title id="title">Image information within a fixed sewing layout</title>',
        '<desc id="desc">Each estimate compares the original design to replacing its drawing or instructions with another prediction of identical connectivity. Dots and diamonds show differences in percentage points. Lines show bootstrap intervals.</desc>',
        '<rect width="1020" height="560" fill="#fff"/><g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, s, c=INK, size=16, b=False, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{c}" text-anchor="{align}" font-size="{size}" font-weight="{700 if b else 400}">{s}</text>'
        )

    def line(a, b, c, d, h, w):
        out.append(f'<path d="M {a} {b} L {c} {d}" stroke="{h}" stroke-width="{w}"/>')

    def point(j, u, y):
        if j:
            out.append(f'<path d="M {u} {y - 6} l 6 6 -6 6 -6 -6 Z" fill="{HUES[j]}"/>')
        else:
            out.append(f'<circle cx="{u}" cy="{y}" r="5" fill="{HUES[j]}"/>')

    label(
        20,
        32,
        "What does the image add once the sewing layout is fixed?",
        size=24,
        b=True,
    )
    label(
        20,
        61,
        "Original minus replacement, in percentage points. Positive values favor the original prediction.",
        NOTE,
    )
    for j, name in enumerate(("Replace drawing", "Replace instructions")):
        u = 238 + j * 210
        point(j, u, 92)
        label(u + 14, 97, name, HUES[j], 16, True)
    label(1000, 97, "Difference [95% interval]", NOTE, 16, True, "end")
    for a in range(low, high + 1):
        u = x(a * step)
        line(u, 114, u, 477, "#7793a0" if not a else "#dae2e7", 1.6 if not a else 1)
        label(u, 497, f"{a * step:g}", NOTE, 14, False, "middle")
    for k, (key, name) in enumerate(LABELS.items()):
        y = 145 + 60 * k
        label(20, y + 5, name, INK, 16, key == "joint")
        if k:
            line(20, y - 30, 1000, y - 30, "#e4ebef", 1)
        for j, arm in enumerate(("geometry", "commands")):
            v, l, h = rows[arm, key]
            t = y - 10 + 20 * j
            line(x(l), t, x(h), t, HUES[j], 2)
            for u in (x(l), x(h)):
                line(u, t - 4, u, t + 4, HUES[j], 1.5)
            point(j, x(v), t)

            def fmt(n):
                return f"{n:+.2f}" if abs(n) >= 0.005 else "0.00"

            label(
                1000,
                t + 5,
                f"{fmt(v)}  [{fmt(l)}, {fmt(h)}]",
                HUES[j],
                16,
                key == "joint",
                "end",
            )
    label(
        20,
        528,
        "214 targets in 53 repeated layouts. Each target has equal weight after averaging all other members.",
        NOTE,
        15,
    )
    label(
        20,
        549,
        "Intervals use 10,000 resamples of whole layouts. IoU and F1 are expressed on a 0–100 scale.",
        NOTE,
        15,
    )
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    TARGET.write_text(plot(), encoding="utf8", newline="\n")
