"""Draw an invented conflict and exact calibration ceilings from aggregate tables."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = {r["method"]: r for r in read("context_limits") if r["subset"] == "nonmodal"}
    ref = next(
        r
        for r in read("monotone_gathers")
        if r["subset"] == "nonmodal"
        and r["reader"] == "shape"
        and r["source"] == "supplied"
        and r["ease"] == "fixed"
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="416" viewBox="0 0 1040 416" role="img" aria-labelledby="title">',
        '<title id="title">A synthetic order conflict and measured upper bounds on complete programs</title>',
        '<rect width="1040" height="416" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=15, col=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def bar(x, y, w, h, c):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h:.3f}" rx="2" fill="{c}"/>'
        )

    def line(x, y, u, v, col, width=1, dash="none"):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{col}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    line(484, 15, 484, 401, "#CFDDE5")
    label(18, 32, "A   When a shared curve cannot work", 20, INK, 700)
    label(18, 61, "Synthetic example with two 60 mm receivers", 15, SLATE)
    label(18, 96, "Acceptable gather multiplier", 14, INK, 700)

    def sy(y):
        return round(308 - 320 * (y - 1.1), 2)

    for v in (1.1, 1.2, 1.3, 1.4, 1.5, 1.6):
        y = sy(v)
        line(67, y, 442, y, "#DCE6EC")
        label(57, y + 5, f"{v:.1f}", 14, SLATE, 400, "end")
    for x, score, t, c in [(150, 1.2, 1.5, TEAL), (355, 1.6, 1.25, RUST)]:
        h = t * 3 / 60
        lo, hi = sy(t - h), sy(t + h)
        line(x, hi, x, lo, c, 5)
        for v in (lo, hi):
            line(x - 12, v, x + 12, v, c, 3)
        label(x + 19, sy(t) + 5, f"{t:.2f}", 15, c, 700)
        label(x, 331, f"{score:.1f}", 15, INK, 700, "middle")
    line(164, sy(1.425), 436, sy(1.425), TEAL, 1.5, "5,4")
    label(244, 355, "Generated donor / receiver length", 14, SLATE, 400, "middle")
    label(18, 390, "The larger input requires a smaller output.", 15, INK, 700)
    label(508, 32, "B   How many designs can one curve fit?", 20, INK, 700)
    label(508, 61, "303 designs with nonmodal gathers, fixed Shape roles", 15, SLATE)
    label(508, 96, "Input score", 14, INK, 700)
    label(854, 96, "Shared", 14, TEAL, 700, "end")
    label(1018, 96, "Per design", 14, BLUE, 700, "end")
    for j, (k, name) in enumerate(
        [
            ("constant", "Constant"),
            ("ratio", "Generated ratio"),
            ("graph", "Graph"),
            ("shape", "Shape"),
            ("metric", "Metric"),
            ("dark", "No image"),
            ("shift", "Shifted image"),
            ("ref", "Reference ratio"),
        ]
    ):
        y = 128 + j * 30
        r = rows[k] if k != "ref" else ref
        if k == "ref":
            line(508, y - 19, 1018, y - 19, "#CFDDE5")
        label(508, y, name, 15, INK, 700 if k in ("ratio", "ref") else 400)
        for x, c, f in ((696, TEAL, "shared"), (860, BLUE, "individual")):
            n = int(r[f])
            bar(x, y - 11, 115, 11, "#EDF2F5")
            if n:
                bar(x, y - 11, 115 * n / 49, 11, c)
            label(x + 158, y, n, 15, c, 700, "end")
    label(508, 385, "All counts allow the evaluator to choose the curve.", 14, SLATE)
    label(
        508,
        405,
        "49 designs have correct roles. Reference lengths are privileged.",
        14,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/monotone_gathers.svg").write_bytes(figure().encode())
