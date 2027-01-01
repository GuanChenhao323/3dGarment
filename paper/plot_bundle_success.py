"""Keep numerical support and image-conditioned outcomes visibly separate."""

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
    rows = {
        (r["group"], r["reader"]): r
        for r in read("transition_amount_scores")
        if r["pool"] == "height" and r["resolution"] == "sewn"
    }
    results = {
        r["method"]: r for r in read("bundle_success_scores") if r["group"] == "all"
    }
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="683" viewBox="0 0 1080 683" role="img" aria-labelledby="title desc">',
        '<title id="title">Numerical coverage and automatic program recovery</title>',
        '<desc id="desc">Reference-assisted coverage on the fixed original Height plans, then separate image-only predictions for a common comparison.</desc>',
    ]

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x, y, s, size=17, c=INK, weight=400, a="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{a}" fill="{c}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1080, 683, "#fbfcfa")
    text(
        34, 45, "More choices for seam amounts leave a selection problem", 28, INK, 700
    )
    text(
        34,
        91,
        "A    With reference access, how many complete programs are available?",
        20,
        INK,
        700,
    )
    for i, (k, label) in enumerate(
        [
            ("median", "Median"),
            ("compact", "Up to 15 vectors"),
            ("local", "All local vectors"),
            ("path", "Local interpolation"),
            ("shared", "Across addresses"),
        ]
    ):
        y = 174 + 38 * i
        text(34, y, label, 18)
        for x, scope, title, c in [
            (265, "operations", "Predicted labels", INK),
            (664, "menu", "Any available label", GOOD),
        ]:
            r = rows["all", scope]
            if not i:
                text(x, 135, title, 18, c, 700)
            rect(x, y - 15, 275, 17, "#dfe9eb")
            rect(x, y - 15, 275 * int(r[k]) / int(rows["all", "menu"]["side"]), 17, c)
            text(x + 290, y, r[k], 18, c, 700)
    text(
        34,
        377,
        "The scale ends at the number of designs admitting all operation types and directions ("
        + rows["all", "menu"]["side"]
        + ").",
        17,
        MUTED,
    )
    rect(34, 405, 1008, 1, "#c7d7dd")
    text(
        34,
        445,
        "B    From the image alone, how many programs are correct?",
        20,
        INK,
        700,
    )
    for x, k, label in [
        (35, "height", "Height"),
        (237, "locked", "Locked"),
        (439, "local", "Local"),
        (641, "shared", "Shared"),
        (843, "shift", "Shift"),
    ]:
        c = GOOD if k == "shared" else INK
        text(x, 494, label, 18, c, 600)
        text(x, 535, results[k]["signed"] + " / 500", 25, c, 700)
        text(x, 568, results[k]["side"] + " directed", 16, MUTED)
    text(
        34,
        617,
        "Both panels keep one original layout per design. A complete program must match every operation, direction",
        17,
        MUTED,
    )
    text(
        34,
        644,
        "and amount within 3 mm under one signed sewing order. Directed counts omit the amount check.",
        17,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "bundle_success.svg").write_text(figure(), encoding="utf8", newline="\n")
