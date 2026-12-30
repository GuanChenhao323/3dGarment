"""Paired seam transitions by reference kind and disagreement on the same panels."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK = "#152F40"
GRAY = "#425C6B"
RUST = "#AE471B"
TEAL = "#006F68"


def draw():
    with (HERE.parent / "reports" / "fixed_operation_pairs.csv").open(
        encoding="ascii"
    ) as f:
        rows = {
            (v["control"], v["part"]): v
            for v in csv.DictReader(f)
            if v["cohort"] == "all"
        }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 535" width="1100" height="535" role="img" aria-labelledby="title desc">',
        '<title id="title">Paired changes on fixed reference seams before projection</title>',
        '<desc id="desc">Relative to uniform weights, predicted labels improve gathering but lose more on equality and ease. Relative to lookup, the net gain on the subset of different labels is two.</desc>',
        '<rect width="1100" height="535" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, t, size=17, color=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{color}">{t}</text>'
        )

    def bar(a, b, y, color, h):
        svg.append(
            f'<rect x="{a}" y="{y - h / 2}" width="{b - a}" height="{h}" fill="{color}"/>'
        )

    label(
        22, 33, "Which seams benefit from predicted operation weights?", 24, bold=True
    )
    label(
        22,
        61,
        "10,095 reference requests at the same stitch addresses across 500 development inputs",
        17,
        GRAY,
    )
    for x, t, c in (
        (334, "Seams", GRAY),
        (568, "Lost", RUST),
        (760, "Gained", TEAL),
        (1040, "Net", INK),
    ):
        label(x, 99, t, 17, c, True, "middle")
    for control, top, title, parts in [
        (
            "image",
            130,
            "A    Against uniform image weights",
            [("seam_equal", "Equal"), ("ease", "Ease"), ("gather", "Gather")],
        ),
        (
            "mode",
            309,
            "B    Against training lookup",
            [
                ("agree", "Same label"),
                ("aligned_only", "Only prediction correct"),
                ("mode_only", "Only lookup correct"),
                ("neither", "Both wrong and different"),
            ],
        ),
    ]:
        bar(22, 1078, top - 19, "#CCD8DE", 1)
        total = rows[control, "all"]
        net = int(total["gain"]) - int(total["loss"])
        label(22, top + 6, title, 18, bold=True)
        label(1040, top + 6, f"{net:+d}", 18, INK, True, "middle")
        for i, (k, name) in enumerate(parts):
            v = rows[control, k]
            y = top + 43 + 39 * i
            a, b = int(v["loss"]), int(v["gain"])
            label(22, y + 5, name)
            label(334, y + 5, f"{int(v['support']):,}", 17, GRAY, False, "middle")
            l, r = 664 - round(0.4 * a), 664 + round(0.4 * b)
            bar(l, 664, y, RUST, 14)
            bar(664, r, y, TEAL, 14)
            bar(663.5, 664.5, y, "#152F40", 25)
            label(l - 9, y + 5, a, 16, RUST, True, "end")
            label(r + 9, y + 5, b, 16, TEAL, True)
            label(
                1040, y + 5, f"{b - a:+d}", 17, TEAL if b > a else RUST, True, "middle"
            )
    bar(22, 1078, 493, "#CCD8DE", 1)
    label(
        22,
        519,
        "Labels specify operation and donor side. Each pass uses the original numerical request with a 3 mm tolerance.",
        16,
        GRAY,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (HERE / "fixed_operation.svg").write_text(draw(), encoding="utf8", newline="\n")
