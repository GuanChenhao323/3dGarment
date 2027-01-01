"""Separate correction feasibility from model preference on retained pairs."""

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
    witness = {(r["group"], r["prior"]): r for r in read("retained_count_witnesses")}
    prefs = {
        r["method"]: r
        for r in read("cover_count_errors")
        if r["group"] == "all" and r["subset"] == "retained"
    }
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="600" viewBox="0 0 1080 600" role="img" aria-labelledby="title desc">',
        '<title id="title">Fixing counts on retained panels</title>',
        '<desc id="desc">The top chart shows repairs with access to target counts. The lower panel shows count probabilities computed without the target.</desc>',
    ]

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x, y, s, size=17, c=INK, weight=400, a="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{a}" fill="{c}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1080, 600, "#fbfcfa")
    text(
        34,
        46,
        "Can the existing panels carry the intended stitch counts?",
        28,
        INK,
        700,
    )
    text(
        34,
        89,
        "A    With reference counts, keeping every correct count fixed",
        20,
        INK,
        700,
    )
    text(
        34,
        122,
        "Each error is one unordered pair with the wrong number of stitches. Self seams count as pairs.",
        17,
        MUTED,
    )
    for i, (k, label) in enumerate(
        (
            ("all", "All 500 designs"),
            ("unseen", "111 unfamiliar contours"),
            ("novel", "42 unfamiliar graphs"),
            ("missing", "26 common count misses"),
        )
    ):
        z = witness[k, "all"]
        a, b = int(z["fixed"]), int(z["errors"])
        y = 161 + 40 * i
        text(34, y, label, 18)
        rect(310, y - 16, 490, 18, "#dfe9eb")
        rect(310, y - 16, 490 * a / b, 18, GOOD)
        text(825, y, f"{a} / {b}   ({100 * a / b:.1f}%)", 18, GOOD, 600)
    rect(34, 314, 1007, 1, "#c7d7dd")
    z = witness["all", "solved"]
    text(
        34,
        352,
        f"B    Without reference counts on the {z['n']} completed designs",
        20,
        INK,
        700,
    )
    text(
        34,
        385,
        f"For the {z['errors']} wrong pairs, how often did the model give the true count more weight than the original?",
        17,
        MUTED,
    )
    for i, (k, label, c) in enumerate(
        (
            ("local", "Independent pair scores", INK),
            ("cover", "After enforcing coverage", BAD),
        )
    ):
        y = 432 + i * 42
        hits = int(prefs[k]["prefers_truth"])
        text(34, y, label, 18)
        rect(310, y - 16, 490, 18, "#dfe9eb")
        rect(310, y - 16, 490 * hits / int(z["errors"]), 18, c)
        text(825, y, f"{hits} / {z['errors']}", 18, c, 600)
    text(
        34,
        529,
        f"Of the {z['local']} local preferences for the correct count, {z['reversed']} reversed after enforcing coverage.",
        18,
        INK,
        600,
    )
    text(
        34,
        565,
        "The lower panel excludes resource rejections. Only panel names shared by prediction and target enter either chart.",
        16,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "count_witnesses.svg").write_text(figure(), encoding="utf8", newline="\n")
