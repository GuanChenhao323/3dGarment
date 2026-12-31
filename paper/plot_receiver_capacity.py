"""Render exact program recovery under three different information conditions."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
INK = "#12374b"
MUTED = "#405f70"
TEAL = "#006c64"
RUST = "#a7431a"


def read(name):
    with (HERE.parent / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return {
            r.get("arm", "all"): r for r in csv.DictReader(f) if r["group"] == "all"
        }


def figure():
    capacity = read("receiver_cover_scores")["all"]
    actual = read("receiver_choice_scores")
    limit = read("receiver_choice_support")["all"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="633" viewBox="0 0 1090 633" role="img" aria-labelledby="title desc">',
        '<title id="title">Boundary and command recovery on 500 development images</title>',
        '<desc id="desc">With target access, reallocating numerical candidates across labels closes most of the gap to the full inventory. Keeping the original labels and geometry limits the remaining opportunity. Predictions from images achieve fewer complete programs.</desc>',
        '<rect width="1090" height="633" fill="#fcfcfa"/>',
    ]

    def label(x, y, s, size=17, c=INK, weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{c}">{escape(str(s))}</text>'
        )

    def row(y, text, n, color):
        label(35, y, text)
        parts.append(
            f'<path d="M361 {y - 6}h610" stroke="#e2e9eb" stroke-width="16"/><path d="M361 {y - 6}h{int(n) * 610 / 300:.1f}" stroke="{color}" stroke-width="16"/>'
        )
        label(986, y, n, 18, color, 700)

    label(
        35,
        40,
        "How many designs admit the exact boundary and every instruction?",
        26,
        INK,
        700,
    )
    label(
        35,
        70,
        "Same 500 development images throughout. Bars run from 0 to 300 complete programs.",
        17,
        MUTED,
    )
    label(
        35,
        112,
        "A    Reference chooses free edges, instruction labels and amounts",
        20,
        RUST,
        700,
    )
    for j, (key, t) in enumerate(
        (
            ("receiver", "Up to 15 per label"),
            ("minimum", "Minimum training cover"),
            ("minimax", "Reallocated budget"),
            ("matched", "Same counts, farthest first"),
            ("observed", "All observed values and median"),
        )
    ):
        row(149 + 33 * j, t, capacity[key], RUST)
    label(
        35,
        328,
        "B    Reference chooses only amounts at the original predicted labels and addresses",
        20,
        RUST,
        700,
    )
    row(365, "Reallocated budget", limit["exact"], RUST)
    parts.append('<path d="M35 393H1055" stroke="#c3cfd3"/>')
    label(35, 430, "C    Image predictions with no reference access", 20, TEAL, 700)
    for j, (key, t) in enumerate(
        (
            ("median", "Original medians"),
            ("separate", "Separate neighborhood votes"),
            ("joint", "Joint neighborhood vote"),
            ("shift", "Joint with shifted image"),
        )
    ):
        row(466 + j * 33, t, actual[key]["exact"], TEAL)
    label(
        35,
        608,
        "An exact match uses one cyclic correspondence. Numerical instructions must agree within 3 mm.",
        16,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "receiver_capacity.svg").write_text(figure(), encoding="utf8", newline="\n")
