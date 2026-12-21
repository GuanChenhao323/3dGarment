"""Plot candidate coverage separately from first-choice recovery."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    results = {
        r["method"]: r for r in read("selected_graphs") if r["support"] == "novel"
    }
    path = next(
        r
        for r in read("selected_order")
        if r["method"] == "star" and int(r["budget"]) == 64
    )
    solved = next(
        r
        for r in read("selected_geometry")
        if r["selection"] == "all" and r["method"] == "program" and r["head"] == "free"
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="958" height="496" viewBox="0 0 958 496" role="img" aria-labelledby="title desc">',
        '<title id="title">Recovering previously unseen graphs of sewing contacts</title>',
        '<desc id="desc">On 42 designs the Star image reader ranks two correct graphs first. Fifteen are available in the pool. Only one gives a complete program and passes verification. Its rank is '
        + path["common_rank"]
        + ".</desc>",
        '<rect width="958" height="496" fill="#fff"/>',
    ]

    def label(x, y, t, size=16, c=INK, w=400):
        out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{c}" font-weight="{w}">{escape(str(t))}</text>'
        )

    def bar(x, y, v, c, width):
        for h, color in ((1, "#e9eef1"), (int(v) / 15, c)):
            out.append(
                f'<rect x="{x}" y="{y - 13}" width="{h * width:.2f}" height="14" fill="{color}"/>'
            )
        label(x + width + 9, y, v, 16, c, 700)

    label(24, 39, "Which unfamiliar sewing graphs can the model recover?", 25, INK, 700)
    label(
        24,
        71,
        "Each count is out of 42 designs. A full bar spans 15 designs, the maximum reached in the proposal pool.",
        16,
        SLATE,
    )
    label(24, 118, "A    Correct graphs by image rank", 19, INK, 700)
    label(521, 118, "B    What the full pool contains", 19, INK, 700)
    for x, t in [(158, "First"), (268, "Top 4"), (378, "Top 16")]:
        label(x, 161, t, 16, SLATE, 700)
    label(521, 161, "Reference selection across up to 64 candidates", 16, SLATE)
    for j, (m, t) in enumerate(
        [
            ("original", "Original pool"),
            ("pair", "Pair"),
            ("degree", "Degree"),
            ("star", "Star"),
            ("shift", "Shifted image"),
        ]
    ):
        y = 202 + 39 * j
        label(24, y, t, 16, INK, 700 if m == "star" else 400)
        for x, k, c in [
            (158, "graph", RUST),
            (268, "four", BLUE),
            (378, "sixteen", TEAL),
        ]:
            bar(x, y, results[m][k], c, 68)
    for j, (t, v) in enumerate(
        [
            ("Correct graph", path["graph"]),
            ("Signed order", path["oriented"]),
            ("Operation types", path["kind"]),
            ("Program and edge positions", path["common"]),
            ("Also verified after solve", solved["exact_joint"]),
        ]
    ):
        y = 202 + 39 * j
        label(521, y, t)
        bar(750, y, v, TEAL, 144)
    out.append('<path d="M493 100V381 M24 401H934" stroke="#b8c8d2"/>')
    label(
        24,
        438,
        f"The sole verified program ranked {path['common_rank']} with Star. The original Coupled predictor chose {results['coupled']['graph']} correct graphs first.",
        17,
        INK,
        700,
    )
    label(
        24,
        470,
        "The right panel uses the Free coordinate head. The Direct head verified the same candidate.",
        16,
        SLATE,
    )
    return "\n".join(out + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "graph_selection.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
