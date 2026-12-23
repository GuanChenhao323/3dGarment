"""Compare diversity and coverage at an unchanged four-layout budget."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    counts = {(v["subset"], v["method"]): v for v in read("graph_reserve")}
    pool = next(row for row in read("graph_reserve_pool") if row["subset"] == "novel")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="448" viewBox="0 0 1060 448" role="img" aria-labelledby="title desc">',
        '<title id="title">Graph diversity and correct layouts among four proposals</title>',
        '<desc id="desc">Each row reports the mean different graph count and coverage among 42 unfamiliar designs and all 500 development designs. Reserve keeps the top prediction and gives priority to two unfamiliar graphs when available.</desc>',
        '<rect width="1060" height="448" fill="#ffffff"/>',
    ]

    def label(x, y, t, size=16, color=INK, weight=400, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{align}" fill="{color}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, color):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>'
        )

    label(24, 36, "Can four proposed layouts cover more sewing graphs?", 25, INK, 700)
    label(
        24,
        65,
        "The first prediction is identical across rows. A target counts once if any of the four layouts matches it.",
        17,
        SLATE,
    )
    for x, name in [
        (24, "List policy"),
        (188, "Different graphs"),
        (465, "Unfamiliar graphs"),
        (804, "All designs"),
    ]:
        label(x, 107, name, 18, INK, 700)
    for x, t in [
        (188, "Mean per list, out of 4"),
        (465, "Matches out of 42"),
        (804, "Matches out of 500"),
    ]:
        label(x, 130, t, 15, SLATE)
    for x in (500, 854):
        label(x, 156, "Graph", 15, BLUE, 700, "middle")
        label(x + 119, 156, "Boundary", 15, TEAL, 700, "middle")
    rect(24, 165, 1012, 1, "#c3ced4")
    for i, (m, name) in enumerate(
        [
            ("cyclic", "Cyclic"),
            ("named", "Named"),
            ("anonymous", "Anonymous"),
            ("reserve", "Reserve"),
        ]
    ):
        y = 196 + 46 * i
        if i % 2:
            rect(17, y - 26, 1026, 42, "#f3f6f7")
        label(24, y, name, 17, INK, 700 if m == "reserve" else 400)
        all_row = counts["all", m]
        mean = int(all_row["distinct"]) / int(all_row["n"])
        rect(188, y - 12, 170, 12, "#dce5eb")
        rect(188, y - 12, 170 * mean / 4, 12, SLATE)
        label(410, y, f"{mean:.2f}", 16, SLATE, 600, "end")
        for x, tag in ((500, "novel"), (854, "all")):
            row = counts[tag, m]
            label(x, y, row["four_graph"], 19, BLUE, 700, "middle")
            label(x + 119, y, row["four_exact"], 19, TEAL, 700, "middle")
    rect(24, 361, 1012, 1, "#c3ced4")
    label(
        24,
        392,
        f"With up to 32 named graphs, the search contains a correct graph for {pool['pool_hit']} of 42 unfamiliar designs.",
        17,
        RUST,
        700,
    )
    label(
        24,
        421,
        "A boundary match also requires cyclic seam order, flips and free edges. Coordinates are evaluated separately.",
        15,
        SLATE,
    )
    return "\n".join([*svg, "</svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/graph_reserve.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
