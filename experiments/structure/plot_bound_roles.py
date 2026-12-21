"""Plot the two paired comparisons without treating different checks as nested."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    scores = {r["method"]: r for r in read("bound_role_scores") if r["scope"] == "all"}
    intervals = {
        (r["method"], r["metric"]): r
        for r in read("bound_role_pairs")
        if r["scope"] == "all"
    }
    fields = [
        ("direction", "Roles in cyclic order"),
        ("full", "Roles and amounts"),
        ("common", "Also free positions"),
        ("full_rule", "Matched instructions"),
        ("verified", "Verified geometry"),
        ("joint", "Joint success"),
    ]
    rows = [
        ("Coupled graph", "coupled", "fixed"),
        ("Count-first graph", "local", "count"),
    ]

    def points(m, k):
        v = intervals[m, k]
        return tuple(int(v[t]) / 1e4 for t in ("delta_ppm", "lo_ppm", "hi_ppm"))

    limit = max(
        1, max(abs(v) for _, _, m in rows for k, _ in fields for v in points(m, k))
    )
    span = int(limit) + 1
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="976" height="692" viewBox="0 0 976 692" role="img" aria-labelledby="title desc">',
        '<title id="title">What survives after assigning roles to individual seams?</title>',
        '<desc id="desc">Two comparisons on the same 500 images. Lines show paired 95% intervals grouped by contour.</desc>',
        '<rect width="976" height="692" fill="white"/>',
    ]

    def text(x, y, t, size=16, c=INK, w=400, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{c}" font-weight="{w}" text-anchor="{align}">{escape(str(t))}</text>'
        )

    def line(x, y, u, v, c, w):
        out.append(f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>')

    def px(v):
        return round(575 + 130 * v / span, 2)

    text(
        22, 37, "What survives after assigning roles to individual seams?", 24, INK, 700
    )
    text(
        22,
        65,
        "Success counts on 500 images and paired differences in percentage points. The raw drawing is fixed within each comparison.",
        15,
        SLATE,
    )
    for j, (title, b, m) in enumerate(rows):
        y = 106 + 268 * j
        text(22, y, title, 19, BLUE, 700)
        text(257, y, "Original", 15, SLATE, 600)
        text(353, y, "New", 15, SLATE, 600)
        text(729, y, "Change and 95% interval", 15, SLATE, 600)
        for tick in (-span, 0, span):
            x = px(tick)
            text(
                x, y, str(tick) if not tick else f"{tick:+d}", 14, SLATE, 400, "middle"
            )
            line(x, y + 9, x, y + 215, "#a7bbc5" if tick == 0 else "#e5eaed", 1.3)
        for i, (k, label) in enumerate(fields):
            yy = y + 34 + 34 * i
            d, a, h = points(m, k)
            c = TEAL if a > 0 else RUST if h < 0 else SLATE
            text(22, yy, label, 16, INK, 700 if k == "joint" else 400)
            text(277, yy, scores[b][k], 16, INK, 400, "middle")
            text(365, yy, scores[m][k], 16, INK, 700, "middle")
            line(px(a), yy - 6, px(h), yy - 6, c, 3)
            out.append(f'<circle cx="{px(d)}" cy="{yy - 6}" r="5" fill="{c}"/>')
            text(729, yy, f"{d:+.2f}   [{a:+.2f}, {h:+.2f}]", 16, c, 700)
        line(22, y + 120, 405, y + 120, "#ccd8de", 1)
    text(
        22,
        632,
        "The first three rows use cyclic correspondences. The next three use independent geometric assignments.",
        15,
        SLATE,
    )
    text(
        22,
        658,
        "Intervals use 10,000 resamples of 325 contour groups. Joint success requires correct, satisfied instructions and verified geometry.",
        15,
        SLATE,
    )
    return "\n".join(out + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "bound_roles.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
