"""Show what image-conditioned counts change and what is still missing."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    a = {(v["support"], v["method"]): v for v in read("join_counts")}
    b = {v["method"]: v for v in read("join_assistance") if v["support"] == "novel"}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="512" viewBox="0 0 1040 512" role="img" aria-labelledby="title desc">',
        '<title id="title">Image-based stitch counts and remaining errors on unfamiliar panel graphs</title>',
        '<desc id="desc">The first block uses images alone. The second block progressively supplies reference information on 42 examples. All denominators include rejected predictions.</desc>',
        '<rect width="1040" height="512" fill="white"/>',
    ]

    def label(x, y, s, size=16, c=INK, w=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{w}" fill="{c}">{escape(str(s))}</text>'
        )

    def bar(x, y, r, k, c):
        v = int(r[k])
        for width, color in ((133, "#e7edef"), (133 * v / int(r["n"]), c)):
            if width:
                svg.append(
                    f'<rect x="{x}" y="{y - 13}" width="{width:.2f}" height="13" fill="{color}"/>'
                )
        label(x + 140, y, v, 16, c, 700)

    def heads(y, labels):
        for j, s in enumerate(labels):
            label(24 if j == 0 else 261 + (j - 1) * 192, y, s, 15, SLATE, 700)

    label(24, 33, "What can an image tell us about stitch counts?", 23, INK, 700)
    heads(
        66,
        ["Image only", "Graph / 500", "Full / 500", "Graph / 42 new", "Full / 42 new"],
    )
    for i, (m, title, c) in enumerate(
        [
            ("support", "Allowed counts", SLATE),
            ("frequency", "Training frequency", BLUE),
            ("predicted", "Image prediction", TEAL),
            ("shift", "Shifted prediction", RUST),
        ]
    ):
        y = 98 + 30 * i
        label(24, y, title)
        for j, (tag, k) in enumerate(
            [
                ("all", "incidence"),
                ("all", "full"),
                ("novel", "incidence"),
                ("novel", "full"),
            ]
        ):
            bar(261 + 192 * j, y, a[tag, m], k, c)
    svg.append('<path d="M24 211H1012" stroke="#bccbd0"/>')
    label(24, 246, "What remains when we supply reference information?", 22, INK, 700)
    label(
        24,
        273,
        "Each row adds one input. All 42 unfamiliar graphs stay in the denominator, including infeasible cases.",
        16,
        SLATE,
    )
    heads(
        305,
        ["Cumulative input", "Graph", "Signed order", "Directed roles", "Full program"],
    )
    for i, (m, title) in enumerate(
        [
            ("names", "Panel names"),
            ("contact", "+ Connected pairs"),
            ("counts", "+ Stitch counts per pair"),
            ("length", "+ Edges per panel"),
            ("mask", "+ Sewn positions"),
            ("address", "+ Pairings and flips"),
        ]
    ):
        y = 336 + 30 * i
        label(24, y, title)
        for j, (k, c) in enumerate(
            [
                ("incidence", SLATE),
                ("oriented", BLUE),
                ("direction", TEAL),
                ("full", RUST),
            ]
        ):
            bar(261 + 192 * j, y, b[m], k, c)
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "join_counts.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
