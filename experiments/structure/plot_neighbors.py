"""Display blind order recovery separately from reference-assisted assignment."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    index = {
        (r["input"], r["support"], r["method"]): r for r in read("neighbor_scores")
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="543" viewBox="0 0 1060 543" role="img" aria-labelledby="title desc">',
        '<title id="title">Choosing seam partners using cyclic order</title>',
        '<desc id="desc">The upper group decodes image-generated panel graphs. The lower group receives correct panel graphs and sewn positions. Each bar starts at zero and the track ends at the cohort size.</desc>',
        '<rect width="1060" height="543" fill="white"/>',
    ]

    def label(x, y, s, size=16, c=INK, w=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{w}" fill="{c}">{escape(str(s))}</text>'
        )

    def bar(x, y, r, k, c):
        v = int(r[k])
        for width, color in ((145, "#e8eef0"), (145 * v / int(r["n"]), c)):
            if width:
                svg.append(
                    f'<rect x="{x}" y="{y - 13}" width="{width:.2f}" height="13" fill="{color}"/>'
                )
        label(x + 152, y, v, 16, c, 700)

    label(22, 33, "Does the next seam help identify a partner?", 24, INK, 700)
    label(
        22,
        62,
        "Complete matches per garment. The 42 unfamiliar panel graphs are a subset of the 500 designs.",
        16,
        SLATE,
    )
    for i, (inp, head, ref) in enumerate(
        [
            ("image", "Generated panel graphs and variable boundaries", "predicted"),
            ("assisted", "Supplied panel graphs and sewn positions", "mask"),
        ]
    ):
        y = 104 + i * 213
        label(22, y, head, 19, INK, 700)
        for j, s in enumerate(
            ["Scoring rule", "Order / 500", "Full / 500", "Order / 42", "Full / 42"]
        ):
            label(22 if j == 0 else 230 + 202 * (j - 1), y + 32, s, 15, SLATE, 700)
        for h, (m, s, c) in enumerate(
            [
                (ref, "Original scores", SLATE),
                ("marginal", "Frequency", BLUE),
                ("permuted", "Shuffled order", RUST),
                ("neighbor", "Cyclic neighbors", TEAL),
            ]
        ):
            yy = y + 64 + 32 * h
            label(22, yy, s, 16, c, 700 if h == 3 else 400)
            for j, (tag, k) in enumerate(
                [
                    ("all", "oriented"),
                    ("all", "full"),
                    ("novel", "oriented"),
                    ("novel", "full"),
                ]
            ):
                bar(230 + 202 * j, yy, index[inp, tag, m], k, c)
    svg.append('<path d="M22 287H1036" stroke="#bccbd0"/>')
    label(
        22,
        519,
        "Order includes flips. Full adds operations, donor sides and the 3 mm test on every numerical request.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "sewn_neighbors.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
