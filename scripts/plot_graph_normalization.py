"""Plot pooled graph supervision effects using archived paired comparisons."""

from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = {
        (v["support"], v["metric"]): v
        for v in read("normalization_pairs")
        if v["method"] == "cache" and v["control"] == "joint"
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="596" viewBox="0 0 1060 596" role="img" aria-labelledby="title desc">',
        '<title id="title">Does complete graph supervision transfer?</title>',
        '<desc id="desc">Cache gains exact contours overall, but loses stitch counts on unfamiliar contours. Points show paired differences, with uncertainty by target contour group.</desc>',
        '<rect width="1060" height="596" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, c=INK, s=16, b=False, a="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{s}" fill="{c}" font-weight="{700 if b else 400}" text-anchor="{a}">{escape(str(t))}</text>'
        )

    def pos(v):
        return 552 + v * 12

    label(
        24,
        36,
        "Does training on complete graphs help unfamiliar designs?",
        INK,
        24,
        True,
    )
    label(
        24,
        66,
        "Cache minus Joint on the same images. Points show percentage point changes with 95% intervals by contour group.",
        SLATE,
    )
    for v in range(-20, 21, 10):
        x = pos(v)
        c = SLATE if v == 0 else "#DDE7EC"
        svg.append(f'<path d="M{x} 116 V513" stroke="{c}" stroke-width="1.4"/>')
        label(x, 105, str(v), SLATE, 15, False, "middle")
    for x, t in [(903, "Gain / loss"), (1028, "Difference")]:
        label(x, 105, t, INK, 16, True, "end")
    for j, (tag, title) in enumerate(
        [
            ("all", "All designs"),
            ("unseen", "Unseen contours"),
            ("novel", "Unseen graphs"),
        ]
    ):
        start = 137 + 134 * j
        label(24, start, f"{title}  ·  {rows[tag, 'incidence']['n']}", INK, 17, True)
        for i, (metric, t) in enumerate(
            [
                ("incidence", "Panel multigraph"),
                ("stitches", "Stitch count"),
                ("exact", "Signed contour"),
            ]
        ):
            r = rows[tag, metric]
            y = start + 24 + 29 * i
            a, b, d = (int(r[k]) / 10000 for k in ("graph_lo", "graph_hi", "delta_ppm"))
            assert -20 <= a <= d <= b <= 20
            style = SLATE if a <= 0 <= b else TEAL if a > 0 else RUST
            label(40, y + 5, t)
            svg.append(
                f'<path d="M{pos(a)} {y} H{pos(b)}" stroke="{style}" stroke-width="3"/><circle cx="{pos(d)}" cy="{y}" r="6" fill="{style}" stroke="white" stroke-width="1"/>'
            )
            label(903, y + 5, f"{r['gain']} / {r['loss']}", SLATE, 16, False, "end")
            label(1028, y + 5, f"{d:+.1f} pp", style, 16, True, "end")
    label(
        24,
        551,
        "The 42 unseen graphs are included in the 111 unseen contours. Gray intervals include zero.",
        SLATE,
        15,
    )
    label(
        24,
        575,
        "A signed contour records discrete boundary order and sewing orientation. It does not measure coordinates.",
        SLATE,
        15,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/graph_normalization.svg").write_bytes(figure().encode("utf8"))
