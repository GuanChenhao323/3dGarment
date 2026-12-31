"""Render reported image predictions separately from reference-assisted limits."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
INK = "#143548"
GRAY = "#415d6c"
TEAL = "#006d60"
OCHRE = "#a2451b"


def rows(name):
    with (HERE.parent / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return {
            r.get("arm", "all"): r for r in csv.DictReader(f) if r["group"] == "all"
        }


def figure():
    plans = rows("rank_mask_scores")
    ceiling = rows("rank_command_scores")["legal_menu"]
    values = rows("rank_observed_scores")["all"]
    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="568" viewBox="0 0 1060 568" role="img" aria-labelledby="title desc">',
        '<title id="title">Exact contours and complete numerical programs</title>',
        '<desc id="desc">The first plot compares image predictions. The second asks how often the best legal training choices can supply every instruction with reference access.</desc>',
        '<rect width="1060" height="568" fill="#fcfcfa"/>',
    ]

    def label(x, y, s, sz=18, c=INK, w=400):
        xml.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{sz}" font-weight="{w}" fill="{c}">{escape(str(s))}</text>'
        )

    def bar(y, title, n, color):
        width = int(n) * 1.25
        label(36, y, title)
        xml.append(
            f'<rect x="324" y="{y - 17}" width="625" height="19" fill="#e4ebed"/><rect x="324" y="{y - 17}" width="{width}" height="19" fill="{color}"/>'
        )
        label(969, y, n, 19, color, 700)

    label(36, 43, "What can the model recover from one image?", 28, INK, 700)
    label(36, 75, "A    Exact discrete boundaries on 500 designs", 20, TEAL, 700)
    bar(117, "Original Height", plans["height"]["exact"], TEAL)
    bar(156, "Balanced link scores", plans["balanced"]["exact"], TEAL)
    label(
        36,
        195,
        "Two more boundaries were correct. Both occurred on familiar contours.",
        17,
        GRAY,
    )
    xml.append('<path d="M36 222H1024" stroke="#b8c7cc"/>')
    label(
        36, 263, "What if a reference selects the best legal combination?", 27, INK, 700
    )
    label(
        36,
        297,
        "B    Exact boundary and all commands on the same 500 designs",
        20,
        OCHRE,
        700,
    )
    for y, k, t in (
        (339, "median", "One median per label"),
        (379, "compact", "Up to 15 vectors per label"),
        (419, "observed", "Median and all observations"),
    ):
        bar(y, t, values[k], OCHRE)
    bar(468, "Correct donor, amount ignored", ceiling["donor"], GRAY)
    label(
        36,
        515,
        "Each label describes an ordered group of seams on a panel pair. All numerical tests use a 3 mm tolerance.",
        16,
        GRAY,
    )
    label(
        36,
        541,
        "The last row bounds recovery when only the numerical values are allowed to change.",
        16,
        GRAY,
    )
    return "\n".join([*xml, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "rank_capacity.svg").write_text(figure(), encoding="utf8", newline="\n")
