"""Reproduce the pair-direction example and the six reference interventions."""

import math
from html import escape

from paper.plot_closure_transfer import GREY, INK, LIGHT, ROOT, RUST, TEAL, read

OUT = ROOT / "paper" / "pair_magnitude.svg"


def render():
    scores = {
        r["arm"]: r for r in read("pair_magnitude_counts") if r["group"] == "separated"
    }
    arms = [
        ("predicted", "Predicted"),
        ("direction", "Direction"),
        ("magnitude", "Magnitude"),
        ("both", "Both"),
        ("global", "Global"),
        ("project", "Project"),
    ]
    if set(scores) != {k for k, _ in arms} or any(
        (r["eligible"], r["n"]) != ("143", "296") for r in scores.values()
    ):
        raise ValueError("Unexpected cohort")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="624" viewBox="0 0 1320 624" role="img" aria-labelledby="title desc">',
        '<title id="title">Separating the length ratio of a sewn pair from its size</title>',
        '<desc id="desc">Two rays change the ratio while circular arcs hold size fixed. Six conditions show counts among 296 designs whose target lengths can distinguish a ratio from 1.10.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, v, size=19, color=INK, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" font-family="Arial, sans-serif" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    def line(x, y, a, b, c=LIGHT, w=1.3):
        svg.append(f'<path d="M{x} {y} L{a} {b}" stroke="{c}" stroke-width="{w}"/>')

    def rect(x, y, w, h, col):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>')

    text(30, 45, "A   Two quantities per stitch", 28, INK, 700)
    text(30, 80, "Each point specifies two material lengths.", 20, GREY)
    text(616, 45, "B   What passes when given target information?", 27, INK, 700)
    text(616, 80, "296 designs with a gather distinguishable from 1.10", 20, GREY)
    line(587, 21, 587, 510)
    x0, y0, scale = 102, 449, 1.49
    for t in (0, 50, 100, 150, 200):
        x, y = x0 + scale * t, y0 - scale * t
        line(x, y0, x, 125)
        line(x0, y, 432, y)
        text(x, y0 + 25, t, 17, GREY, 400, "middle")
        text(x0 - 14, y + 6, t, 17, GREY, 400, "end")
    text(95, 113, "Second edge (mm)", 17, GREY)
    text(266, 505, "First edge (mm)", 17, GREY, 400, "middle")
    line(x0, y0, 436, y0, GREY, 2)
    line(x0, y0, x0, 125, GREY, 2)
    for r, colour in ((1, INK), (2, TEAL)):
        line(x0, y0, x0 + scale * 215 / r, y0 - scale * 215, colour, 2.6)
    for n in (math.hypot(90, 90), math.hypot(100, 200)):
        a = n / math.sqrt(2)
        b = n / math.sqrt(5)
        rad = n * scale
        svg.append(
            f'<path d="M{x0 + a * scale} {y0 - a * scale} A{rad} {rad} 0 0 0 {x0 + b * scale} {y0 - b * scale * 2}" fill="none" stroke="{RUST}" stroke-dasharray="6 4" stroke-width="2.6"/>'
        )
    for j, (a, r) in enumerate(
        ((90, 1), (90 * math.sqrt(2 / 5), 2), (100 * math.sqrt(5 / 2), 1), (100, 2))
    ):
        x, y = x0 + a * scale, y0 - a * r * scale
        col = INK if r == 1 else TEAL
        svg.append(
            f'<circle cx="{x}" cy="{y}" r="7" fill="{col}" stroke="white" stroke-width="2"/>'
        )
        dx, dy = [(14, 15), (19, -22), (17, 6), (-18, 0)][j]
        text(x + dx, y + dy, arms[j][1], 19, col, 700, "start" if dx > 0 else "end")
    text(616, 136, "Condition", 18, GREY, 700)
    for x, t in zip(
        (832, 927, 1022, 1120), ("Cut", "Length", "Location", "All"), strict=True
    ):
        text(x, 136, t, 18, GREY, 700, "middle")
    line(616, 149, 1288, 149, GREY)
    maximum = max(1, max(int(r["combined"]) for r in scores.values()))
    for i, (k, label) in enumerate(arms):
        y = 182 + 49 * i
        if k == "both":
            rect(612, y - 28, 676, 45, "#EAF5F4")
        text(620, y + 3, label, 20, TEAL if k == "both" else INK, 700)
        z = scores[k]
        for x, f in zip(
            (832, 927, 1022, 1120),
            ("cut_ok", "length_ok", "located", "combined"),
            strict=True,
        ):
            text(
                x,
                y + 3,
                z[f],
                21,
                TEAL if f == "combined" else INK,
                700 if f == "combined" else 400,
                "middle",
            )
        rect(1150, y - 13, 130 * int(z["combined"]) / maximum, 15, TEAL)
        line(616, y + 18, 1288, y + 18)
    text(
        616, 475, "The 153 images with incompatible orders fail every check.", 18, GREY
    )
    text(616, 504, "All requires the three tests to pass on one signed map.", 18, GREY)
    line(28, 530, 1292, 530)
    text(
        28,
        565,
        "A   Rays fix the ratio. Each arc holds the length norm constant. The example changes (90, 90) to (100, 200) mm.",
        19,
    )
    text(
        28,
        598,
        "B   Location uses a 20 mm endpoint RMS. Length requires all reference residuals within 3 mm before final projection.",
        19,
    )
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    OUT.write_bytes(render().encode())
