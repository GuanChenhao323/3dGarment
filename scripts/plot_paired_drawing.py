"""Visualize paired differences, with independent bootstrap bands and observed counts."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, SLATE, TEAL, read


def figure():
    effects = read("paired_drawing_effects")
    scores = {(r["arm"], r["policy"]): r for r in read("paired_drawing_scores")}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="590" viewBox="0 0 1150 590" role="img" aria-labelledby="t desc">',
        '<title id="t">Independent 8B generators on 500 development images</title>',
        '<desc id="desc">Counts and Program minus Geometry percentages under two displacement limits. Each interval covers zero.</desc>',
        '<rect width="1150" height="590" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, v, size=16, c=INK, b=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if b else 400}" fill="{c}" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    def line(x, y, u, v, c, w=1):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>'
        )

    def point(pct):
        return 752 + 52 * pct

    label(
        24,
        36,
        "How much does predicting a sewing program change the outcome?",
        25,
        INK,
        True,
    )
    label(
        24,
        68,
        "500 paired development images. Geometry uses a training lookup. Program uses its own predicted declarations.",
        17,
        SLATE,
    )
    for x, v in (
        (25, "Drawing cap"),
        (165, "Test"),
        (334, "Geometry"),
        (462, "Program"),
        (618, "Difference in percentage points"),
        (1042, "Change"),
    ):
        label(x, 123, v, 17, INK, True)
    for tick in (-2, 0, 2, 4, 5):
        x = point(tick)
        line(x, 145, x, 438, SLATE if tick == 0 else "#D7E2E6", 2 if tick == 0 else 1)
        label(x, 464, tick, 15, SLATE, False, "middle")
    for j, cap in enumerate((40, 10)):
        y = 178 + j * 155
        label(25, y, f"{cap} mm", 19, INK, True)
        color = BLUE if cap == 40 else TEAL
        for i, (key, text) in enumerate(
            (("fixed_t2", "Fixed T2"), ("clean", "Clean"), ("joint", "Joint"))
        ):
            v = y + i * 45
            rows = [
                r
                for r in effects
                if r["arm"] == "program"
                and r["policy"] == f"emitted_{cap}"
                and r["control_arm"] == "geometry"
                and r["control"] == f"procedure_{cap}"
                and r["metric"] == key
            ]
            (r,) = rows
            a, b = [
                int(scores[k, r[t]][key])
                for k, t in (("geometry", "control"), ("program", "policy"))
            ]
            low, mid, high = [
                int(r[k]) / 10000 for k in ("lo_ppm", "delta_ppm", "hi_ppm")
            ]
            assert abs(mid - (b - a) / 5) < 1e-6
            label(165, v, text, 17)
            label(388, v, a, 18, INK, False, "middle")
            label(501, v, b, 18, INK, True, "middle")
            left, center, right = map(point, (low, mid, high))
            line(left, v - 6, right, v - 6, color, 3)
            for x in (left, right):
                line(x, v - 12, x, v, color, 2)
            svg.append(f'<circle cx="{center}" cy="{v - 6}" r="6" fill="{color}"/>')
            label(1073, v, f"{mid:+.1f}" if mid else "0.0", 18, color, True, "middle")
    for y in (140, 289, 481):
        line(24, y, 1126, y, "#B7C6CD")
    label(
        24,
        510,
        "Fixed T2 uses the original correspondence. Clean requires full rematching, lengths within 3 mm, T2 and cutting checks.",
        16,
        SLATE,
    )
    label(
        24,
        538,
        "Joint adds correct and satisfied declarations. Markers show Program minus Geometry. Bars show descriptive 95% intervals",
        16,
        SLATE,
    )
    label(
        24,
        565,
        "from 10,000 paired resamples of 325 reference contour topologies. Rejected generations count against both methods.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/paired_drawing.svg").write_bytes(figure().encode())
