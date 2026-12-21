"""Trace complete-design successes from multigraphs to numeric instructions."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    scores = {
        r["method"]: r for r in read("contact_program_scores") if r["support"] == "all"
    }
    gain = next(
        r
        for r in read("contact_request_scores")
        if (r["support"], r["arm"], r["method"]) == ("gained", "local", "original")
    )
    (ceiling,) = read("contact_program_ceiling")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="982" height="513" viewBox="0 0 982 513" role="img" aria-labelledby="title desc">',
        '<title id="title">Where the gain in correct sewing orders goes</title>',
        '<desc id="desc">Image predictions over 500 designs and two separate diagnostic subsets. All bars run from zero to the full number of images in that row.</desc>',
        '<rect width="982" height="513" fill="white"/>',
    ]

    def label(x, y, t, size=16, c=INK, w=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{w}" fill="{c}">{escape(str(t))}</text>'
        )

    label(24, 36, "From panel contacts to a complete set of instructions", 25, INK, 700)
    label(
        24,
        66,
        "Each step requires all previous steps on the same design. The last column also requires the exact contour.",
        16,
        SLATE,
    )
    cols = [
        ("graph", "Graph"),
        ("oriented", "Order"),
        ("kind", "Type"),
        ("direction", "Direction"),
        ("full", "Amount"),
        ("common", "Contour"),
    ]
    for j, (_, t) in enumerate(cols):
        label(270 + 117 * j, 109, t, 16, SLATE, 700)

    def row(y, name, r, c):
        label(24, y + 6, name, 17, c, 700)
        for j, (key, _) in enumerate(cols):
            x = 270 + 117 * j
            value = r[key]
            label(x, y, value, 18, c, 700)
            for frac, col in ((1, "#e2e9ef"), (int(value) / int(r["n"]), c)):
                svg.append(
                    f'<rect x="{x}" y="{y + 8}" width="{91 * frac:.2f}" height="8" fill="{col}"/>'
                )

    for i, (name, m, c) in enumerate(
        [
            ("Unconditional", "unconditional", SLATE),
            ("Local", "local", TEAL),
            ("Coupled", "coupled", BLUE),
        ]
    ):
        row(145 + 48 * i, name + "  /  500", scores[m], c)
    svg.append('<path d="M24 282H958" stroke="#c7d6df"/>')
    label(24, 311, "Diagnostic subsets", 19, INK, 700)
    row(347, "New orders  /  " + gain["n"], {**gain, "graph": gain["oriented"]}, TEAL)
    row(398, "Assisted  /  " + ceiling["n"], ceiling, RUST)
    label(
        24,
        455,
        "New orders are Local successes missed by Unconditional. Only three meet every numerical requirement.",
        15,
        SLATE,
    )
    label(
        24,
        481,
        "Assisted uses reference selection from generated graphs for 42 unfamiliar designs. No full program survives.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "contact_programs.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
