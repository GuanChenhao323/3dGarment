"""Render the conditional and whole pipeline contrasts from public counts."""

from html import escape
from math import ceil

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    data = {
        (r["method"] + "-" + r["control"], r["metric"]): r
        for r in read("symmetric_effects")
        if r["mode"] == "contour_tight"
    }
    for r in read("continued_roles_effects"):
        if r["contrast"] == "C-G":
            data["C-G", r["metric"]] = r
    order = [
        ("E-G", "Full pipeline", "Program model vs Geometry lookup"),
        ("P-G", "Drawing source", "Same lookup on both generators"),
        ("E-P", "Role source on Program", "Emitted vs lookup"),
        ("C-G", "Role source on Geometry", "Continued vs lookup, two adapters"),
    ]
    axes = [("joint", "Joint success"), ("verified", "Independent verification")]
    extent = max(
        2,
        ceil(
            max(
                abs(int(data[k, m][f]))
                for k, _, _ in order
                for m, _ in axes
                for f in ("lo", "hi")
            )
            / 20000
        )
        * 2,
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 462" width="1120" height="462" role="img" aria-labelledby="title desc">',
        '<title id="title">Paired effects of changing the drawing or the role source</title>',
        '<desc id="desc">Each row compares 500 paired images using the same length estimator and directed solver. Points show differences in percentage points. Bars show 95 percent bootstrap intervals.</desc>',
        '<rect width="1120" height="462" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, s, size=16, color=INK, bold=0, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{align}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'
        )

    def line(x, y, x2, y2, c, w=1):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
        )

    text(
        22,
        33,
        "How much changes when we switch the drawing or the role source?",
        24,
        INK,
        1,
    )
    text(
        22,
        61,
        "Same 500 development images, length estimator and directed correction. Positive values favor the first method.",
        17,
        SLATE,
    )
    text(22, 103, "Comparison", 18, INK, 1)
    for j, (_, label, sub) in enumerate(order):
        y = 155 + 66 * j
        line(22, y - 28, 1098, y - 28, "#DFE7EB")
        text(22, y - 1, label, 18, INK, 1)
        text(22, y + 20, sub, 15, SLATE)
    for i, (m, title) in enumerate(axes):
        x = 362 + 383 * i
        c = TEAL if not i else RUST
        text(x, 103, title, 18, c, 1)
        text(x + 284, 103, "Gain / loss", 15, SLATE, 0, "middle")
        for tick in (-extent, 0, extent):
            tx = x + 108 + 108 * tick // extent
            line(tx, 127, tx, 381, SLATE if tick == 0 else "#DFE7EB")
            text(tx, 402, str(tick), 15, SLATE, 0, "middle")
        for j, (k, _, _) in enumerate(order):
            y = 155 + 66 * j
            row = data[k, m]
            a, b, v = [int(row[f]) / 10000 for f in ("lo", "hi", "ppm")]
            left, right, dot = [round(x + 108 + 108 * t / extent, 2) for t in (a, b, v)]
            line(left, y, right, y, c, 3)
            for edge in (left, right):
                line(edge, y - 5, edge, y + 5, c, 2)
            svg.append(
                f'<circle cx="{dot}" cy="{y}" r="6" fill="{c}" stroke="white" stroke-width="1"/>'
            )
            text(
                x + 284,
                y - 1,
                f"{row['higher']} / {row['lower']}",
                17,
                INK,
                1,
                "middle",
            )
            text(x + 284, y + 19, f"{v:+.1f} pp" if v else "0.0 pp", 15, c, 0, "middle")
    text(
        22,
        443,
        "Scale in percentage points with paired 95% bootstrap intervals. Gain / loss counts discordant images.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/symmetric_roles.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
