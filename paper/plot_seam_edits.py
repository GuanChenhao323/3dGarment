"""Compare expected-utility selection and errors from the independent reference."""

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
    changes = {
        r["change"]: r for r in read("seam_edits_direction") if r["group"] == "all"
    }
    counts = {r["method"]: r for r in read("seam_count_scores") if r["group"] == "all"}
    novel = {r["method"]: r for r in read("seam_count_scores") if r["group"] == "novel"}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="598" viewBox="0 0 1100 598" role="img" aria-labelledby="title desc">',
        '<title id="title">How does predicting the role change the layout?</title>',
        '<desc id="desc">Changes between Late and Joint are grouped by the number of stitches in the resulting pattern. The table below checks a decoder constrained to preserve the original predicted stitch count.</desc>',
    ]

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x, y, s, size=17, c=INK, weight=400, a="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{a}" fill="{c}">{escape(str(s))}</text>'
        )

    def number(x, y, n):
        text(
            x,
            y,
            f"{n:+d}" if n else "0",
            18,
            GOOD if n > 0 else BAD if n < 0 else MUTED,
            600,
            "middle",
        )

    rect(0, 0, 1100, 598, "#fbfcfa")
    text(32, 43, "When the role of a seam affects which edges are joined", 27, INK, 700)
    text(
        32,
        78,
        "Joint and Late used the same predictions. Of 500 layouts, 450 stayed unchanged and 50 changed.",
        18,
        MUTED,
    )
    for x, title in zip(
        [390, 610, 810, 982],
        ["Designs", "Predicted gain", "Actual gain", "Graph wins / losses"],
        strict=True,
    ):
        text(x, 126, title, 17, MUTED, 600, "middle")
    top = max(int(changes[k]["n"]) for k in ("shorter", "longer", "same_count"))
    for j, (k, s) in enumerate(
        (
            ("shorter", "Fewer stitches"),
            ("same_count", "Same total"),
            ("longer", "More stitches"),
        )
    ):
        y = 166 + 42 * j
        r = changes[k]
        text(32, y, s, 18, INK, 600)
        rect(210, y - 15, int(r["n"]) * 145 / top, 17, "#7899b4")
        text(390, y, r["n"], 18, INK, 600, "middle")
        text(
            610,
            y,
            f"{int(r['expected_item_gain_millionths']) / 1e6:+.1f}",
            18,
            INK,
            600,
            "middle",
        )
        number(810, y, -int(r["item_loss_delta"]))
        text(
            982,
            y,
            r["incidence_higher"] + " / " + r["incidence_lower"],
            18,
            INK,
            600,
            "middle",
        )
    text(
        32,
        292,
        "Gain is the total reduction in boundary and directed seam edits. Negative values mean more errors.",
        17,
        MUTED,
    )
    rect(32, 316, 1036, 1, "#bccad2")
    text(
        32,
        354,
        "Does preserving the original predicted stitch count help?",
        22,
        INK,
        700,
    )
    for x, title in zip(
        [404, 594, 794, 990],
        ["Total edits", "Graphs / 500", "New graphs / 42", "Orders / 500"],
        strict=True,
    ):
        text(x, 397, title, 17, MUTED, 600, "middle")
    for j, (k, s) in enumerate(
        (("late", "Late"), ("joint", "Joint"), ("fixed", "Joint with count fixed"))
    ):
        r = counts[k]
        y = 435 + 42 * j
        if j != 1:
            rect(24, y - 26, 1052, 39, "#edf3f4")
        text(32, y, s, 18, INK, 600)
        for x, v in zip(
            [404, 594, 794, 990],
            [r["item_loss"], r["incidence"], novel[k]["incidence"], r["oriented"]],
            strict=True,
        ):
            text(x, y, f"{int(v):,}", 18, INK, 600, "middle")
    text(
        32,
        567,
        "New graphs are absent from training. Orders preserve both cyclic sewing order and stitch orientation.",
        17,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "seam_edits.svg").write_text(figure(), encoding="utf8", newline="\n")
