"""Show paired T2 sensitivity at common geometric and correspondence requirements."""

from html import escape

from plot_contour_audit import INK, ROOT, SLATE, read


def color(n):
    if abs(n) > 30:
        raise ValueError("Legend does not cover data")
    if not n:
        return "#eff2f4"
    scale = (abs(n) / 30) ** 0.5
    start, end = (
        ((255, 218, 184), (167, 49, 13)) if n < 0 else ((199, 232, 231), (0, 87, 91))
    )
    return "#" + "".join(
        f"{round(a + (b - a) * scale):02x}" for a, b in zip(start, end, strict=True)
    )


def figure():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="557" viewBox="0 0 1110 557" role="img" aria-labelledby="title desc">',
        '<title id="title">Do T2 gains survive common fidelity thresholds?</title>',
        '<desc id="desc">Emitted instructions outperform raw geometry and same-drawing equality over most of the threshold square. The training lookup on geometry more often leads against Emitted.</desc>',
        '<rect width="1110" height="557" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def text(x, y, s, size=15, c=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, t):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{t}"/>')

    def signed(n):
        return f"{n:+d}".replace("-", "−") if n else "0"

    text(
        20,
        31,
        "How many more designs pass T2 and meet both fidelity thresholds?",
        23,
        INK,
        True,
    )
    text(
        20,
        59,
        "Program with emitted instructions minus each control on the same 500 inputs",
        16,
        SLATE,
    )
    for j, n in enumerate((-30, -10, -3, -1, 0, 1, 3, 10, 30)):
        x = 706 + j * 43
        rect(x, 46, 42, 14, color(n))
        text(x + 21, 77, signed(n), 13, SLATE, False, "middle")
    grid = read("paired_fidelity_grid")
    area = read("paired_fidelity_area")
    for j, (k, title) in enumerate(
        (
            ("geometry_raw", "A   Raw Geometry"),
            ("program_equal", "B   Equality on Program"),
            ("geometry_procedure", "C   Lookup on Geometry"),
        )
    ):
        x = 54 + 358 * j
        y = 122
        text(x, 106, title, 18, INK, True)
        seq = [r for r in grid if r["control"] == k and r["metric"] == "t2"]
        (a,) = [
            r
            for r in area
            if r["method"] == "program_emitted"
            and r["control"] == k
            and r["metric"] == "t2"
        ]
        assert len(seq) == 21 and int(a["net"]) == int(seq[0]["f0"])
        for u, r in enumerate(seq):
            assert int(r["iou"]) == 50000 * u
            for v in range(21):
                n = int(r["f" + str(50000 * v)])
                rect(x + 14 * u, y + 14 * (20 - v), 14, 14, color(n))
        for i, label in ((0, "0"), (5, ".25"), (10, ".50"), (15, ".75"), (20, "1")):
            text(x + 7 + i * 14, y + 314, label, 13, SLATE, False, "middle")
            text(x - 6, y + 12 + (20 - i) * 14, label, 13, SLATE, False, "end")
        text(x + 147, 459, "Minimum panel IoU", 15, INK, False, "middle")
        text(x, 489, "No floors    " + signed(int(a["net"])), 16, INK, True)
        text(
            x,
            513,
            f"Emitted leads on {int(a['positive']) / 1e10:.1f}% of the area",
            15,
            INK,
        )
    svg.append(
        f'<text transform="translate(14 269) rotate(-90)" text-anchor="middle" font-size="15" fill="{INK}">Minimum stitch F1</text>'
    )
    text(
        20,
        543,
        "Cells sample thresholds every 0.05. Area fractions use all score breakpoints. Grey indicates a tie.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/paired_fidelity.svg").write_bytes(figure().encode("utf8"))
