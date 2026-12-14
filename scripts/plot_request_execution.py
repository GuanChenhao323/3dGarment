"""Diagram cumulative execution and independent garment checks from public totals."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
LABELS = (
    ("n", "Development images"),
    ("valid", "Drawing returned"),
    ("self", "All own requests met"),
    ("self_complete", "Also complete matching"),
    ("self_verified", "Also independently verified"),
    ("self_joint", "Also all rules recovered"),
)
INK = "#143247"
MUTED = "#486574"
COLORS = ("#456c92", "#09796e")


def plot():
    with (ROOT / "reports/drawn_requests.csv").open(encoding="utf8", newline="") as f:
        rows = {(r["support"], r["method"]): r for r in csv.DictReader(f)}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="452" viewBox="0 0 1100 452" role="img" aria-labelledby="title desc">',
        '<title id="title">Executing a predicted request and recovering the reference</title>',
        '<desc id="desc">On the same 388 images the early policy satisfies all predicted requests in 364 cases. Of these, 119 have complete matching, 75 verify and 41 also recover the rules. Only one unseen design verifies.</desc>',
        '<g font-family="Arial,sans-serif">',
    ]

    def rect(x, y, w, h, fill):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}"/>'
        )

    def text(x, y, s, size=16, color=INK, bold=False):
        weight = 700 if bold else 400
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1100, 452, "white")
    text(
        20,
        32,
        "Which drawings satisfy both their own rules and the reference?",
        23,
        bold=True,
    )
    text(
        20,
        60,
        "Each row retains only designs passing every check above it. Both policies start from the same predicted plans.",
        16,
        MUTED,
    )
    for j, label in enumerate(("Late projection", "Early closure")):
        rect(20 + j * 190, 81, 18, 12, COLORS[j])
        text(47 + j * 190, 93, label, 16)
    for x, w, tag, label in (
        (275, 454, "all", "All 388 images"),
        (825, 175, "unseen", "76 unseen graphs"),
    ):
        text(x, 126, label, 17, bold=True)
        for i, (key, name) in enumerate(LABELS):
            y = 143 + 46 * i
            if tag == "all":
                text(20, y + 19, name, 16, bold=i in (2, 5))
            for j, m in enumerate(("original", "closed")):
                r = rows[tag, m]
                value = int(r[key])
                length = w * value / int(r["n"])
                rect(x, y + 17 * j, w, 12, "#edf2f5")
                rect(x, y + 17 * j, length, 12, COLORS[j])
                text(x + w + 10, y + 12 + 17 * j, value, 15, COLORS[j], True)
    text(
        20,
        440,
        "Unseen means the unsigned cyclic graph was absent from the 10,000 training designs. Each panel uses its own denominator.",
        14,
        MUTED,
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/request_execution.svg").write_bytes(plot().encode("utf8"))
