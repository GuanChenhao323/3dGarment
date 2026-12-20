"""Show the two distinct coverage bottlenecks on the same 42 novel graphs."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL


def figure():
    source = one("optdist_cause", support="novel")
    cost = one("optdist_counts", support="novel", criterion="structure")
    all_types = one("optdist_counts", support="novel", criterion="type")
    full = one("optdist_counts", support="novel", criterion="full")
    n = source["n"]
    values = [
        source["original"],
        source["recombine"],
        cost["one"] + cost["two"],
        cost["three_five"],
        cost["six_plus"],
    ]
    if (
        sum(values) != n
        or n != 42
        or sum(values[:2]) != cost["zero"]
        or source["three_plus"] != sum(values[-2:])
    ):
        raise ValueError("Unaccounted design")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="454" viewBox="0 0 1040 454" role="img" aria-labelledby="title desc">',
        '<title id="title">How far are four proposals from a correct sewing order?</title>',
        '<desc id="desc">Eight contain a correct order, two can be reassembled, four need one or two extra decisions, three need three to five and twenty-five need six or more. The fixed median command bank limits full program coverage to three of forty-two.</desc>',
        '<rect width="1040" height="454" fill="#fff"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def rect(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def label(x, y, t, size=16, c=INK, b=False, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{align}">{escape(str(t))}</text>'
        )

    label(24, 35, "What four proposals leave out", 26, INK, True)
    label(
        24,
        62,
        "42 development designs with new panel graphs   /   Reference-assisted search   /   One square per design",
        17,
        SLATE,
    )
    colors = [TEAL, BLUE, "#C7D3DC", "#DB9A65", RUST]
    j = 0
    for i, (v, c) in enumerate(zip(values, colors, strict=True)):
        for _ in range(v):
            rect(24 + j * 23 + i * 7, 86, 20, 35, c)
            j += 1
    for i, (v, t, x) in enumerate(
        zip(
            values,
            (
                "Already in list",
                "Recombined",
                "1–2 extra choices",
                "3–5 extra choices",
                "6+ extra choices",
            ),
            (24, 212, 382, 598, 808),
            strict=True,
        )
    ):
        rect(x, 145, 13, 13, colors[i])
        label(x + 22, 158, f"{t} ({v})", 16, INK, True)
    label(
        24,
        201,
        f"{source['both']} of the {source['missing']} remaining designs require both new panel masks and new sewing bundles.",
        17,
    )
    rect(24, 222, 992, 1, "#CED8DD")
    label(24, 256, "What the training dictionary can express", 21, INK, True)
    for i, (tag, color, x) in enumerate(
        (("Recombined options", TEAL, 557), ("Full dictionary", SLATE, 803))
    ):
        rect(x, 243, 13, 13, color)
        label(x + 20, 255, tag, 16, INK)
    for i, (t, row) in enumerate(
        zip(
            ("Ordered structure", "Also correct types", "Full program"),
            (cost, all_types, full),
            strict=True,
        )
    ):
        y = 288 + 45 * i
        label(24, y + 7, t, 17, INK, True)
        for val, color, dy in (
            (row["zero"], TEAL, -12),
            (n - row["excluded"], SLATE, 4),
        ):
            w = val * 17
            rect(238, y + dy, w, 12, color)
            label(246 + w, y + dy + 11, val, 15, color, True)
    label(
        24,
        434,
        "Both searches allow all trained command vectors for selected bundles. Numerical values are fixed at training medians.",
        16,
        SLATE,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/option_distance.svg").write_bytes(figure().encode("utf8"))
