"""Rebuild the paired estimates in S57 and S60 from aggregate reports only."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, SLATE, TEAL, read


def figure():
    pairs = {
        (r["method"], r["control"]): r
        for name in ("port_layout_pairs", "late_port_pairs")
        for r in read(name)
        if r["support"] == "all" and r["metric"] == "full"
    }
    scores = {
        r["method"]: int(r["full"])
        for r in read("late_port_layouts")
        if r["support"] == "all" and r["n"] == "500"
    }
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="384" viewBox="0 0 1060 384" role="img" aria-labelledby="title desc">',
        '<title id="title">Effect of access to the image when assigning seam roles</title>',
        '<desc id="desc">Joint prediction and late consensus each recovered 110 ordered programs. Their paired difference interval includes zero. Both improved over the training mode.</desc>',
        '<rect width="1060" height="384" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, t, size=16, color=INK, bold=False, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(t))}</text>'
        )

    def line(x, y, u, v, color, width=1):
        lines.append(
            f'<path d="M{x} {y}L{u} {v}" stroke="{color}" stroke-width="{width}"/>'
        )

    def point(v):
        return round(535 + 29 * v, 3)

    label(
        22,
        32,
        "Does choosing seam roles earlier improve the generated program?",
        24,
        INK,
        True,
    )
    label(
        22,
        60,
        "500 development images. Each comparison counts complete ordered instruction lists, including numerical settings.",
        16,
        SLATE,
    )
    label(22, 100, "Methods compared", 15, SLATE, True)
    label(309, 100, "Correct lists", 15, SLATE, True, "middle")
    label(411, 100, "Gain / loss", 15, SLATE, True, "middle")
    label(737, 88, "Paired difference in percentage points", 15, SLATE, True, "middle")
    label(1038, 100, "Net", 15, SLATE, True, "end")
    for x in (-2, 0, 2, 4, 6, 8, 10, 12, 14):
        line(
            point(x),
            116,
            point(x),
            318,
            "#9aaeb7" if x == 0 else "#e1eaee",
            1.6 if x == 0 else 1,
        )
        label(point(x), 108, str(x), 13, SLATE, x == 0, "middle")
    for i, (a, b, name) in enumerate(
        [
            ("typed", "plain", "Joint vs. training mode"),
            ("late", "plain", "Late consensus vs. mode"),
            ("late", "shift", "Late vs. shifted image"),
            ("typed", "local", "Joint vs. local reader"),
            ("typed", "late", "Joint vs. late consensus"),
        ]
    ):
        r = pairs[a, b]
        y = 137 + i * 40
        color = TEAL if i < 3 else BLUE
        assert int(r["net"]) == scores[a] - scores[b] == int(r["rise"]) - int(r["fall"])
        assert int(r["groups"]) == 325
        label(22, y + 5, name, 17, INK, i == 4)
        label(309, y + 5, f"{scores[a]} / {scores[b]}", 16, INK, False, "middle")
        label(411, y + 5, r["rise"] + " / " + r["fall"], 16, SLATE, False, "middle")
        lo, mid, hi = [int(r[k + "_ppm"]) / 10000 for k in ("lo", "delta", "hi")]
        line(point(lo), y, point(hi), y, color, 3)
        for x in (lo, hi):
            line(point(x), y - 5, point(x), y + 5, color, 2)
        lines.append(f'<circle cx="{point(mid)}" cy="{y}" r="5" fill="{color}"/>')
        label(1038, y + 5, f"{mid:+.2f}" if mid else "0.00", 16, color, True, "end")
    line(22, 322, 1038, 322, "#bdcbd0")
    label(
        22,
        346,
        "Positive values favor the first method. Bars show 95% percentile intervals from 10,000 resamples of 325 contour groups.",
        16,
        SLATE,
    )
    label(
        22,
        370,
        "Joint and late consensus both succeeded on 108 designs. Each method also recovered two that the other missed.",
        16,
        INK,
        True,
    )
    return "\n".join([*lines, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "port_contrasts.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
