"""Plot identity controls separately from the 8B development sensitivity analysis."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    frozen = {
        r["method"]: int(r["complete"])
        for r in read("cyclic_reindex")
        if r["support"] == "all"
    }
    data = {(r["mode"], r["method"]): r for r in read("sampling_scores")}
    effects = {
        (r["mode"], r["control"], r["metric"]): r for r in read("sampling_pairs")
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="628" viewBox="0 0 1100 628" role="img" aria-labelledby="title desc">',
        '<title id="title">Sensitivity to the starting point on each panel</title>',
        '<desc id="desc">Complete matches on 500 equivalent reference designs and outcomes for archived 8B generations with three different panel sampling origins.</desc>',
        '<rect width="1100" height="628" fill="white"/><g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=16, c=INK, b=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-weight="{700 if b else 400}" font-size="{size}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(x, y, u, v, col=SLATE, width=1):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{col}" stroke-width="{width}"/>'
        )

    label(
        26, 38, "The first sampled point can change which panels match", 26, INK, True
    )
    label(26, 73, "A   Reference geometry compared with itself", 19, BLUE, True)
    label(
        26,
        102,
        "The cut lines, directions and stitch endpoints are identical in all three comparisons.",
        16,
        SLATE,
    )
    for i, (k, t) in enumerate(
        [
            ("base", "Original numbering"),
            ("rotate", "Start one edge later"),
            ("anchor", "Canonical start on both sides"),
        ]
    ):
        y = 135 + 36 * i
        n = frozen[k]
        line(294, y, 934, y, "#E2EBF0", 17)
        line(294, y, 294 + 640 * n / 500, y, RUST if k == "rotate" else BLUE, 17)
        label(26, y + 6, t)
        label(1064, y + 6, f"{n} / 500", 18, INK, True, "end")
    line(26, 238, 1070, 238, "#C4D5DE", 2)
    label(
        26, 271, "B   Archived 8B generations on 500 development images", 19, TEAL, True
    )
    label(
        26,
        301,
        "Only the panel sampler changes. Each method keeps the same generated geometry and solver outputs.",
        16,
        SLATE,
    )
    for x, v in (
        (26, "Sampling"),
        (375, "Geometry raw"),
        (541, "Procedure"),
        (690, "Program"),
        (1056, "Program minus Procedure"),
    ):
        label(x, 348, v, 16, INK, True, "start" if x == 26 else "end")
    for x in (375, 541, 690):
        label(x, 373, "T2   /   Verified", 14, SLATE, False, "end")
    label(1056, 373, "Difference in verified count", 14, SLATE, False, "end")
    for i, (mode, name) in enumerate(
        [
            ("original", "Original"),
            ("next", "Start one edge later"),
            ("anchor", "Canonical start"),
        ]
    ):
        y = 407 + 48 * i
        label(26, y + 4, name, 17)
        for x, k in ((375, "raw"), (541, "procedure"), (690, "emitted")):
            z = data[mode, k]
            label(x, y + 4, f"{z['t2']}   /   {z['verified']}", 17, INK, False, "end")
        d = int(data[mode, "emitted"]["verified"]) - int(
            data[mode, "procedure"]["verified"]
        )
        e = effects[mode, "procedure", "verified"]
        assert d == int(e["gain"]) - int(e["loss"])
        label(
            1056,
            y + 4,
            f"{d:+d}" if d else "0",
            18,
            TEAL if d >= 0 else RUST,
            True,
            "end",
        )
    line(26, 536, 1070, 536, "#C4D5DE", 2)
    label(
        26,
        570,
        "Procedure uses the geometry model and a training lookup. Program executes its own predicted instructions.",
        16,
        SLATE,
    )
    label(
        26,
        599,
        "T2 can pass with partial correspondence. Verification requires complete, stable matches and valid cutting geometry.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/sampling_audit.svg").write_bytes(figure().encode())
