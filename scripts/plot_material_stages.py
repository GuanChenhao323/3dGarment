"""Draw the material decision trade-off from two public, fixed-address tables."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]


def records(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def figure():
    counts = {r["method"]: r for r in records("mcount_scores")}
    pairs = {
        (r["support"], r["stage"]): r
        for r in records("mstage_pairs")
        if r["control"] == "median"
    }
    ink = "#162c40"
    muted = "#435e70"
    positive = "#00796e"
    negative = "#ba491f"
    grid = "#dce6ed"
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 394" width="1160" height="394" role="img" aria-labelledby="title desc">',
        '<title id="title">Choosing a seam command under uncertain gathering</title>',
        '<desc id="desc">On fixed stitch matches, Declared gains equal and ease passes but loses gather passes against Median. Holding the predicted gather count fixed does not recover all gather locations.</desc>',
        '<rect width="1160" height="394" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, msg, size=17, color=ink, weight=400, align="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{escape(str(msg))}</text>'
        )

    def bar(x, y, w, h, c):
        lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(16, 30, "A   Net change in passing seams", 23, ink, 700)
    text(16, 58, "Declared minus Median on 10,158 original matches", 17, muted)
    text(628, 30, "B   Correctly located gathers", 23, ink, 700)
    text(628, 58, "1,262 reference gathers on the same matches", 17, muted)
    bar(602, 12, 1, 346, grid)
    for i, (name, display) in enumerate(
        (("ideal", "Planned"), ("closed", "Closed"), ("final", "Projected"))
    ):
        text(198 + 151 * i, 104, display, 17, muted, 600, "middle")
    for x, s in [(16, 565), (628, 516)]:
        bar(x, 119, s, 1, grid)
    for j, (kind, label) in enumerate(
        (
            ("seam_equal", "Equal"),
            ("ease", "Ease"),
            ("gather", "Gather"),
            ("all", "Total"),
        )
    ):
        y = 152 + 55 * j
        text(16, y + 6, label, 18, ink, 700 if j == 3 else 400)
        if j == 3:
            bar(16, y - 29, 565, 1, grid)
        for i, stage in enumerate(("ideal", "closed", "final")):
            z = pairs[kind, stage]
            n = int(z["gain"]) - int(z["loss"])
            color = positive if n > 0 else negative
            x = 198 + 151 * i
            bar(x - 1, y - 16, 2, 32, "#a4b8c8")
            width = round(0.47 * abs(n))
            bar(x if n > 0 else x - width, y - 9, width, 18, color)
            text(
                x + width + 6 if n > 0 else x - width - 6,
                y + 6,
                f"{n:+d}",
                17,
                color,
                700,
                "start" if n > 0 else "end",
            )
    text(628, 104, "Decision", 17, muted, 600)
    text(781, 104, "Correct sites", 17, muted, 600)
    text(1135, 104, "Length passes", 17, muted, 600, "end")
    for j, name in enumerate(("median", "fixed", "count", "declared")):
        y = 152 + 55 * j
        r = counts[name]
        hits = int(r["hits"])
        text(628, y + 6, name.title(), 18, ink, 700 if name == "declared" else 400)
        bar(728, y - 9, 212, 18, "#eaf0f4")
        bar(728, y - 9, round(212 * hits / int(r["gathers"])), 18, "#315f82")
        text(1001, y + 6, f"{hits:,}", 17, ink, 600, "end")
        text(1135, y + 6, f"{int(r['good']):,}", 18, ink, 600, "end")
    bar(16, 353, 1128, 1, grid)
    text(16, 380, "Positive values indicate more passes for Declared.", 16, muted)
    text(628, 380, "Length passes include all seam types before closure.", 16, muted)
    return "\n".join([*lines, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/material_stages.svg").write_bytes(figure().encode("utf-8"))
