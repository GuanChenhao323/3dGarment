"""Compare initial-tracking and final-only criteria on the same requests."""

from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    data = {
        (r["first"], r["second"], r["mode"]): r for r in read("final_request_pairs")
    }
    rows = (
        ("E", "G", "Emitted vs Geometry lookup"),
        ("E", "P", "Emitted vs Program lookup"),
        ("E", "Q", "Emitted vs Program equality"),
        ("X", "P", "Exchange vs Program lookup"),
        ("X", "E", "Exchange vs Emitted"),
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 465" width="960" height="465" role="img" aria-labelledby="title">',
        '<title id="title">Paired differences in correct local requests, tracking the original pair or using the final match</title>',
        '<rect width="960" height="465" fill="white"/>',
        '<g font-family="Arial,sans-serif">',
    ]

    def text(x, y, s, size=15, color=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{w}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def bar(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    text(
        22, 34, "How much does the matching criterion change the comparison?", 22, w=700
    )
    text(
        22,
        60,
        "Local pass rate difference in percentage points across 14,266 reference requests, first method minus second.",
        16,
        SLATE,
    )
    for x, label, c in (
        (23, "Track the original pair", TEAL),
        (259, "Use the final match", RUST),
    ):
        bar(x, 81, 13, 13, c)
        text(x + 21, 93, label)
    text(920, 93, "Paired 95% intervals", 15, SLATE, anchor="end")

    def scale(x):
        return 565 + x * 75

    for tick in range(-3, 3):
        x = scale(tick)
        bar(x, 118, 1.5 if tick == 0 else 1, 274, SLATE if tick == 0 else "#DFE5EB")
        text(x, 415, str(tick).replace("-", "−"), 14, SLATE, anchor="middle")
    for j, (a, b, label) in enumerate(rows):
        y = 146 + 54 * j
        text(22, y + 5, label, 15, w=700)
        for mode, c, dy in (("tracked", TEAL, -10), ("final", RUST, 10)):
            r = data[a, b, mode]
            z, lo, hi = [float(r[k]) for k in ("points", "lower", "upper")]
            if not -3.6 < lo <= z <= hi < 2.4:
                raise ValueError("Changed interval")
            bar(scale(lo), y + dy - 1.3, scale(hi) - scale(lo), 2.6, c)
            for x in (lo, hi):
                bar(scale(x) - 1, y + dy - 4, 2, 8, c)
            svg.append(f'<circle cx="{scale(z)}" cy="{y + dy}" r="5" fill="{c}"/>')
            text(
                933,
                y + dy + 5,
                f"{z:+.2f}  [{lo:+.2f}, {hi:+.2f}]".replace("-", "−"),
                14,
                c,
                anchor="end",
            )
    text(
        22,
        449,
        "Each resample draws whole designs. All 500 development inputs remain eligible, including rejections.",
        15,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/final_requests.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
