"""Show coordinated predictions and reference-assisted limits separately."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = {
        r["method"]: r for r in read("paired_position_scores") if r["support"] == "all"
    }
    caps = {
        (r["method"], r["metric"]): r["available"]
        for r in read("position_support")
        if r["support"] == "all"
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="990" height="524" viewBox="0 0 990 524" role="img" aria-labelledby="title desc">',
        '<title id="title">How free edges change contour recovery</title>',
        '<desc id="desc">Results for 500 image inputs. The top rows are model decisions. The lower rows use reference contours to test feasibility starting at Roles. Each bar runs from zero to 500.</desc>',
        '<rect width="990" height="524" fill="white"/>',
    ]

    def label(x, y, s, size=16, c=INK, w=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{w}" fill="{c}">{escape(str(s))}</text>'
        )

    def bar(x, y, a, c):
        for width, color in ((265, "#e7edf0"), (265 * int(a) / 500, c)):
            svg.append(
                f'<rect x="{x}" y="{y - 13}" width="{width:.2f}" height="14" fill="{color}"/>'
            )
        label(x + 276, y, a, 16, c, 700)

    label(24, 34, "Choosing free edges around a fixed sewing order", 24, INK, 700)
    label(
        24,
        64,
        "Counts over 500 images. Both scores require the complete contour, including each free edge.",
        16,
        SLATE,
    )
    label(24, 105, "Image predictions", 18, INK, 700)
    label(295, 105, "Exact contour", 16, SLATE, 700)
    label(642, 105, "Contour + all instructions", 16, SLATE, 700)
    for i, (m, s, c) in enumerate(
        [
            ("partners", "Partner sequence", SLATE),
            ("prior", "Pair frequency", SLATE),
            ("shift", "Wrong image for pair", RUST),
            ("separate", "Separate decisions", BLUE),
            ("joint", "Joint decision", TEAL),
        ]
    ):
        y = 139 + i * 33
        label(24, y, s, 16, c, 700 if m == "joint" else 400)
        bar(295, y, rows[m]["exact"], c)
        bar(642, y, rows[m]["common"], c)
    svg.append('<path d="M24 292H963" stroke="#bfc9ce"/>')
    label(24, 324, "With reference answers", 18, INK, 700)
    label(295, 324, "Exact contour", 16, SLATE, 700)
    label(642, 324, "Contour + all instructions", 16, SLATE, 700)
    for i, (m, s) in enumerate(
        [
            ("fixed", "Fixed Roles prediction"),
            ("pool", "Six local predictions"),
            ("training", "Training dictionary"),
            ("free", "Any free-edge positions"),
        ]
    ):
        y = 358 + i * 33
        label(24, y, s, 16, SLATE)
        bar(295, y, caps[m, "exact"], SLATE)
        bar(642, y, caps[m, "full"], SLATE)
    label(
        24,
        500,
        "The lower rows test reachability. A single cyclic correspondence must satisfy both requirements in the right column.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "free_positions.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
