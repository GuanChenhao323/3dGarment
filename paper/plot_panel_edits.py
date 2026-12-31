"""Use aggregate counts only. Small graphs illustrate the two permitted edits."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK = "#17374B"
GRAY = "#455F71"
RUST = "#AC471B"
TEAL = "#006F64"
GRID = "#C2D0D6"


def draw():
    with (HERE.parent / "reports/panel_partitions.csv").open(encoding="ascii") as f:
        data = {
            (r["group"], r["arm"]): r for r in csv.DictReader(f) if r["range"] == "all"
        }
    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="556" viewBox="0 0 1100 556" role="img" aria-labelledby="title desc">',
        '<title id="title">Can a change in panel count preserve existing seams?</title>',
        '<desc id="desc">A panel may be added to an assembly or split into two pieces. We test whether each operation could explain count errors in the two 8B generators.</desc>',
        '<rect width="1100" height="556" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, t, size=17, c=INK, b=False, anchor="start"):
        xml.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{anchor}" fill="{c}">{t}</text>'
        )

    def line(x, y, u, v, c=GRID, w=1):
        xml.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>'
        )

    def node(x, y, k, c=INK):
        xml.append(f'<circle cx="{x}" cy="{y}" r="18" fill="{c}"/>')
        label(x, y + 6, k, 17, "white", True, "middle")

    label(
        20,
        34,
        "Can changing the panel count preserve the existing seams?",
        25,
        INK,
        True,
    )
    label(
        20,
        65,
        "Each circle represents a panel. The colored link is the additional seam in each example.",
        17,
        GRAY,
    )
    line(550, 84, 550, 221)
    for x, name, c in ((20, "Attach a panel", TEAL), (572, "Split a panel", RUST)):
        label(x, 104, name, 20, c, True)
        y = 164
        line(x + 24, y, x + 168, y, INK, 3)
        for j, k in enumerate("ABC"):
            node(x + 24 + 72 * j, y, k)
        line(x + 207, y, x + 246, y, GRAY, 2)
        for t in (-1, 1):
            line(x + 236, y + 7 * t, x + 246, y, GRAY, 2)
        if c == TEAL:
            line(x + 291, y, x + 467, y, INK, 3)
            line(x + 379, y, x + 379, y + 45, c, 4)
            node(x + 379, y + 45, "D", c)
            node(x + 379, y, "B")
        else:
            line(x + 291, y, x + 467, y, INK, 3)
            line(x + 350, y, x + 408, y, c, 4)
            node(x + 350, y, "B1", c)
            node(x + 408, y, "B2", c)
        node(x + 291, y, "A")
        node(x + 467, y, "C")
    line(20, 245, 1080, 245)
    label(
        20,
        278,
        "Drawings compatible with each edit, allowing either direction",
        21,
        INK,
        True,
    )
    label(20, 317, "Development set", 17, GRAY, True)
    label(265, 317, "Generator", 17, GRAY, True)
    fields = (
        ("Wrong count", "eligible", 491),
        ("Attach", "attach", 642),
        ("Split", "yes", 759),
        ("Both", "overlap", 874),
        ("Either", "union", 1000),
    )
    for title, _, x in fields:
        label(x, 317, title, 17, GRAY, True, "middle")
    for j, (group, name) in enumerate(
        (("all", "All 500 images"), ("novel", "42 new graphs"))
    ):
        y = 351 + j * 84
        if j:
            line(20, y - 25, 1080, y - 25)
        label(20, y + 17, name, 18, INK, True)
        for h, k in enumerate(("geometry", "program")):
            row = data[group, k]
            assert row["unresolved"] == "0" and row["union"] == row["upper"]
            v = y + h * 34
            label(265, v, k.title(), 18)
            for _, m, x in fields:
                label(
                    x,
                    v,
                    row[m],
                    19,
                    {"attach": TEAL, "yes": RUST}.get(m, INK),
                    m == "union",
                    "middle",
                )
    line(20, 492, 1080, 492)
    label(
        20,
        519,
        "Attach checks signed sewing order. Split checks panel connectivity and stitch counts only.",
        16,
        GRAY,
    )
    label(
        20,
        543,
        "Counts use the target to choose the edit. A compatible graph still needs a feasible drawing.",
        16,
        GRAY,
    )
    return "\n".join([*xml, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (HERE / "panel_edits.svg").write_text(draw(), encoding="utf8", newline="\n")
