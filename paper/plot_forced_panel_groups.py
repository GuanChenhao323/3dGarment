"""Separate plan availability per design from the outcome per true insertion."""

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
        r["method"]: r for r in read("forced_panel_scores") if r["group"] == "novel"
    }
    cuts = next(
        r
        for r in read("forced_panel_causes")
        if r["group"] == "novel" and r["rank"] == "0" and r["suggestion"] == "true"
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="538" viewBox="0 0 1040 538" role="img" aria-labelledby="title desc">',
        '<title id="title">Recovering a panel group rarely recovers the entire graph</title>',
        '<desc id="desc">Correct graph and sewing order counts per design, then the first failed check per insertion of a truly missing group.</desc>',
    ]

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x, y, s, size=17, c=INK, weight=400, a="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{a}" fill="{c}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1040, 538, "#fafbf9")
    text(34, 44, "What changes when a missing group is restored?", 29, INK, 700)
    text(34, 86, "A    Correct designs among 42 unfamiliar multigraphs", 20, INK, 700)
    for x, label in ((366, "Graph"), (676, "Signed sewing order")):
        text(x, 122, label, 17, MUTED, 600)
    for i, (k, label, color) in enumerate(
        [
            ("height", "Original plan", INK),
            ("rank1", "Always insert the first group", BAD),
            ("union3", "Best available with reference", GOOD),
        ]
    ):
        y = 156 + i * 43
        text(34, y, label, 18)
        for x, m in ((366, "incidence"), (676, "oriented")):
            n = int(scores[k][m])
            rect(x, y - 16, 225, 17, "#e1e9eb")
            rect(x, y - 16, n * 18.75, 17, color)
            text(x + 237, y, n, 19, color, 700)
    text(
        34,
        282,
        "Bars share a 0–12 scale. The last row includes the original and three independent alternatives.",
        17,
        MUTED,
    )
    rect(34, 305, 969, 1, "#cbd7d8")
    text(
        34,
        345,
        "B    First failed check when the proposed group really was missing",
        20,
        INK,
        700,
    )
    counts = [
        int(cuts["panel_under"]) + int(cuts["panel_over"]),
        int(cuts["stitch_under"]) + int(cuts["stitch_over"]),
        int(cuts["signed"]),
    ]
    assert sum(counts) == int(cuts["attempts"])
    x = 35
    for n, c in zip(counts, (BAD, "#99620c", GOOD), strict=True):
        for _ in range(n):
            rect(x, 373, 49, 43, c)
            x += 56
    for x, c, n, label in zip(
        (35, 403, 754),
        (BAD, "#99620c", GOOD),
        counts,
        ("Wrong panel count", "Wrong stitch count", "Signed match"),
        strict=True,
    ):
        text(x, 455, f"{n}   {label}", 19, c, 700)
    text(
        34,
        503,
        "Each square is one forced insertion. A design can have several missing groups.",
        17,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "forced_panel_groups.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
