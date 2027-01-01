"""Compare mean score changes and paired changes in whole graphs."""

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
    costs = {r["type"]: r for r in read("count_challenge_terms") if r["group"] == "all"}
    pairs = {
        r["method"]: r
        for r in read("count_challenge_pairs")
        if r["group"] == "all"
        and r["metric"] == "incidence"
        and r["control"] == "height"
    }
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="706" viewBox="0 0 1080 706" role="img" aria-labelledby="title desc">',
        '<title id="title">Which stitch counts should change?</title>',
        '<desc id="desc">Mean score changes for feasible proposals by outcome at the focal pair, followed by graph gains and losses per selection policy.</desc>',
    ]

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x, y, s, size=17, c=INK, weight=400, a="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{a}" fill="{c}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1080, 706, "#fbfcfa")
    text(
        34,
        45,
        "Local scores rise by similar amounts for helpful and harmful edits",
        27,
        INK,
        700,
    )
    text(34, 85, "A    Mean score change per feasible proposal", 20, INK, 700)
    text(
        34,
        117,
        "Each proposal forces a new stitch count on one panel pair and lets the rest of the plan adjust.",
        17,
        MUTED,
    )
    for i, (label, key) in enumerate(
        [
            ("Focal count", "focal"),
            ("Other counts", "other"),
            ("Focal addresses", "own"),
            ("Other addresses", "rest"),
            ("Panel masks", "mask"),
            ("Full plan", "fine"),
        ]
    ):
        text(34, 193 + 37 * i, label, 18, INK, 700 if i == 5 else 400)
        for x, k, c, head in [
            (506, "fix", GOOD, "Corrects count"),
            (937, "break", BAD, "Breaks count"),
        ]:
            n = int(costs[k]["feasible"])
            if not i:
                text(x - 102, 154, f"{head}   (n = {n})", 18, c, 700, "middle")
                rect(x, 168, 1, 216, "#96adb9")
            y = 193 + 37 * i
            v = int(costs[k][key + "_milli"]) / 1000 / n
            rect(x + min(0, v) * 18, y - 14, abs(v) * 18, 16, c)
            text(x + 104, y, f"{v:+.2f}", 17, INK, 600, "end")
    rect(34, 402, 1007, 1, "#c7d7dd")
    text(
        34,
        440,
        "B    Whole graphs gained and lost relative to the original prediction",
        20,
        INK,
        700,
    )
    text(
        34,
        474,
        "Each policy can replace at most one plan per design. All 500 designs enter the comparison.",
        17,
        MUTED,
    )
    for i, (k, label) in enumerate(
        [("focal", "Focal"), ("net", "Net"), ("agree", "Agree"), ("shift", "Shift")]
    ):
        y = 516 + i * 38
        g, l = int(pairs[k]["gain"]), int(pairs[k]["loss"])
        text(34, y, label, 18, INK, 700 if k == "agree" else 400)
        rect(610 - 12 * l, y - 15, 12 * l, 17, BAD)
        rect(611, y - 15, 12 * g, 17, GOOD)
        text(790, y, f"{l} lost", 17, BAD, 600)
        text(904, y, f"{g} gained", 17, GOOD, 600)
    text(
        34,
        676,
        "Panel A groups proposals by the focal pair. Panel B requires every connection and its multiplicity to match.",
        16,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "count_challenge.svg").write_text(figure(), encoding="utf8", newline="\n")
