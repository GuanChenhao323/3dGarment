"""Visualize outcomes among proposals accepted without a reference."""

from html import escape

from scripts.plot_contour_audit import INK, ROOT, SLATE, TEAL, read


def figure():
    d = {r["method"]: r for r in read("condition_vertices") if r["support"] == "all"}
    labels = [
        ("MP", "Midpoint"),
        ("EP", "Equality guidance"),
        ("PP", "Predicted guidance"),
        ("JJ", "Joint ratios"),
        ("FF", "Frequency ratios"),
    ]
    stages = [
        ("unmatched", "Incomplete matching", "#637A92"),
        ("wrong", "Wrong instructions", "#B7522B"),
        ("rescued", "New joint pass", TEAL),
    ]
    title = "Which accepted drawings survive independent checks?"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="964" height="446" viewBox="0 0 964 446" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        '<desc id="desc">The midpoint and both predicted settings gain the same three designs. All three exceed 10 mm from the original vertices.</desc>',
        '<rect width="964" height="446" fill="white"/>',
    ]

    def text(x, y, v, size=16, c=INK, w=400, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" text-anchor="{align}" font-size="{size}" font-weight="{w}" fill="{c}">{escape(str(v))}</text>'
        )

    def rect(x, y, width, height, c):
        out.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{c}"/>'
        )

    text(24, 37, title, 25, INK, 700)
    text(
        24,
        65,
        "Each policy tries a replacement on the same 302 of 500 designs. Only accepted replacements appear in the bars.",
        16,
        SLATE,
    )
    for x, (_, label, col) in zip([24, 263, 483], stages, strict=True):
        rect(x, 90, 15, 15, col)
        text(x + 23, 103, label, 15)
    text(814, 139, "Accepted", 14, SLATE, 700, "middle")
    text(904, 139, "Joint / 500", 14, SLATE, 700, "middle")
    for i, (method, label) in enumerate(labels):
        y = 168 + 46 * i
        row = d[method]
        x = 206
        text(24, y + 5, label)
        rect(x, y - 15, 550, 30, "#EFF3F6")
        for field, _, color in stages:
            n = int(row[field])
            rect(x, y - 15, 10 * n, 30, color)
            text(x + 5 * n, y + 5, n, 15, "white", 700, "middle")
            x += 10 * n
        assert x - 206 == 10 * int(row["proposal_ok"])
        text(814, y + 5, row["proposal_ok"], 17, INK, 700, "middle")
        text(904, y + 5, row["joint"], 17, TEAL, 700, "middle")
    rect(24, 385, 915, 1, "#CFD8E1")
    text(
        24,
        416,
        "The original policy passes 84 designs. Capping final vertex motion from the original drawing at 10 mm returns all five to 84.",
        15,
        SLATE,
    )
    return "\n".join([*out, "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/conditional_drawings.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
