"""Compare added contacts with matching the actual output count."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = {r["method"]: r for r in read("substitute_order")}
    size = {
        r["method"]: r["size"]
        for r in read("substitute_graphs")
        if r["support"] == "novel"
    }
    c = {k: int(v) for k, v in read("substitute_ceiling")[0].items()}
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="948" height="498" viewBox="0 0 948 498" role="img" aria-labelledby="title desc">',
        '<title id="title">Substituting contacts under two output budgets</title>',
        '<desc id="desc">Out of 42 unfamiliar designs, the original pool covers ten signed orders. Joint covers eleven at a cap of 64, but nine when matched to the original output count on every image. All recover one full program with exact cyclic positions.</desc>',
        '<rect width="948" height="498" fill="#fff"/>',
    ]

    def label(x, y, t, size=16, c=INK, w=400):
        out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{c}" font-weight="{w}">{escape(str(t))}</text>'
        )

    def bar(x, y, n, color):
        for h, col in ((1, "#e9eef1"), (int(n) / 16, color)):
            out.append(
                f'<rect x="{x}" y="{y - 13}" width="{h * 118:.2f}" height="14" fill="{col}"/>'
            )
        label(x + 126, y, n, 16, color, 700)

    label(24, 37, "How much does changing local stitch counts recover?", 25, INK, 700)
    label(
        24, 71, "A    The 27 designs missing from the original Star pool", 18, INK, 700
    )
    start = 24.0
    for k, n, name, color in [
        ("count", c["missing"] - c["panel_count"], "Wrong panel count", SLATE),
        ("local", c["panel_count"] - c["reachable"], "No local change suffices", RUST),
        ("reach", c["reachable"], "Reachable", TEAL),
    ]:
        width = 900 * n / c["missing"]
        out.append(
            f'<rect x="{start:.1f}" y="93" width="{width - 2:.1f}" height="41" fill="{color}"/>'
        )
        label(round(start) + 10, 119, f"{n}   {name}", 15, "#fff", 700)
        start += width
    label(
        24,
        165,
        "Two of the four reachable designs enter the Joint pool. One earlier graph hit is displaced.",
        16,
        SLATE,
    )
    out.append('<path d="M24 191H924" stroke="#b8c8d2"/>')
    label(24, 225, "B    Coverage on all 42 unfamiliar designs", 18, INK, 700)
    for x, t in [
        (24, "Pool"),
        (252, "Proposals"),
        (374, "Graph"),
        (565, "Signed order"),
        (754, "Full + positions"),
    ]:
        label(x, 264, t, 16, SLATE, 700)
    for j, (m, t, color) in enumerate(
        [
            ("star", "Original Star", BLUE),
            ("joint_matched", "Joint, matched count", RUST),
            ("joint", "Joint, up to 64", TEAL),
            ("shift", "Shift, up to 64", SLATE),
        ]
    ):
        y = 303 + 38 * j
        label(24, y, t, 16, color, 700)
        label(252, y, f"{int(size[m]):,}")
        for x, k in [(374, "graph"), (565, "oriented"), (754, "common")]:
            bar(x, y, rows[m][k], color)
    label(
        24,
        470,
        "Each full bar spans 16 designs. Coverage uses reference selection and gives no single-output accuracy.",
        16,
        SLATE,
    )
    return "\n".join(out + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "contact_substitutions.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
