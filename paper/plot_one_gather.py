"""Visualize the information provided by one ratio and its collateral effects."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
INK = "#163649"
MUTED = "#476478"
GOOD = "#007265"
BAD = "#a5461f"


def read(k):
    with (HERE.parent / "reports" / k).with_suffix(".csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def figure():
    scores = {
        r["method"]: {k: int(v) for k, v in r.items() if k not in ("group", "method")}
        for r in read("one_gather_scores")
        if r["group"] == "all"
    }
    h = scores["height"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="585" viewBox="0 0 1050 585" role="img" aria-labelledby="title desc">',
        '<title id="title">One simulated gather ratio per design</title>',
        '<desc id="desc">Out of 500 development designs, 154 received a ratio. Sharing with trained recipients preserves all correct unqueried stitches. Sending the ratio to every variable gather helps more designs but introduces errors.</desc>',
    ]

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x, y, s, size=17, c=INK, weight=400, a="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{a}" fill="{c}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1050, 585, "#fbfcfa")
    text(34, 46, "Where can a single gather ratio be reused?", 29, INK, 700)
    text(
        34,
        81,
        "A simulated respondent knows the design. The model must choose the seam before asking.",
        18,
        MUTED,
    )
    x = 34
    for n, k, c in [
        (h["designs"] - h["requested"], "No variable gather", "#e4ebee"),
        (h["requested"] - h["answered"], "Declined", "#cbdde3"),
        (h["answered"], "Answered", GOOD),
    ]:
        w = 982 * n / h["designs"]
        rect(x, 112, w - 2, 53, c)
        text(
            x + w / 2,
            145,
            f"{n}   {k}",
            19,
            "#ffffff" if c == GOOD else INK,
            700,
            "middle",
        )
        x += w
    text(34, 220, "Where the ratio goes", 19, INK, 700)
    text(378, 220, "Other seams", 19, INK, 700)
    text(779, 220, "Complete designs", 19, INK, 700)
    text(34, 248, "Fixed layout and pairing", 16, MUTED)
    text(378, 248, "Corrected", 16, GOOD, 700)
    text(655, 248, "New errors", 16, BAD, 700)
    text(779, 248, "Named instructions", 16, MUTED)
    rect(34, 263, 982, 1, "#ccd9de")
    for j, (k, label) in enumerate(
        [
            ("height", "Original prediction"),
            ("single", "Requested seam only"),
            ("tied", "Training-linked gathers"),
            ("all", "Every variable gather"),
            ("constant", "Fixed 1.50 on linked gathers"),
        ]
    ):
        r = scores[k]
        y = 299 + 45 * j
        if k in ("all", "tied"):
            rect(28, y - 27, 987, 39, "#ecf4f2")
        text(34, y, label, 18)
        rect(378, y - 13, r["other_gain"] * 0.50, 13, GOOD)
        text(595, y, r["other_gain"], 18, GOOD, 700)
        text(682, y, r["other_loss"], 18, BAD if r["other_loss"] else MUTED, 700)
        text(779, y, f"{r['named']} / {h['designs']}", 19, INK, 700)
        d = r["named"] - h["named"]
        if d:
            text(914, y, f"({d:+d})", 18, GOOD if d > 0 else BAD, 700)
    rect(34, 501, 982, 1, "#ccd9de")
    text(
        34,
        535,
        "Other seams exclude the requested stitch. All changes are relative to the original prediction.",
        17,
        MUTED,
    )
    text(
        34,
        562,
        "A complete design requires every named instruction to match within 3 mm. Geometry is evaluated separately.",
        17,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "one_gather.svg").write_text(figure(), encoding="utf8", newline="\n")
