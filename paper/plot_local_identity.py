"""Paired development estimates from aggregate rows only."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
INK = "#142f42"
MUTED = "#415b6c"
TEAL = "#00695c"
BLUE = "#205d97"


def read(name):
    with (HERE.parent / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def figure():
    pairs = {
        (r["reader"], r["a"], r["metric"]): r
        for r in read("local_identity_pairs")
        if r["b"] == "least"
    }
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 388" role="img" aria-labelledby="title desc">',
        '<title id="title">Fidelity and repair changes relative to Least</title>',
        '<desc id="desc">Points show paired means over 500 input images. Bars show percentile intervals from 10,000 resamples of target contour groups.</desc>',
        '<rect width="1080" height="388" fill="#fafbf9"/>',
    ]

    def label(x, y, v, size=16, c=INK, w=400, anchor="start"):
        s.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{c}" font-weight="{w}" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    def line(x, y, u, v, c, w=1):
        s.append(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" stroke="{c}" stroke-width="{w}"/>'
        )

    label(
        28,
        38,
        "What changes when a panel resembles another original outline?",
        25,
        INK,
        700,
    )
    label(
        28,
        67,
        "Both policies use the same trigger. Each point is a change from Least on the same generated drawings.",
        17,
        MUTED,
    )
    label(28, 113, "Primary", 16, MUTED, 700)
    label(147, 113, "Restore", 16, MUTED, 700)
    cases = [(k, a) for k in ("emitted", "procedure") for a in ("local", "whole")]
    for j, (k, a) in enumerate(cases):
        y = 157 + j * 43
        if j % 2 == 0:
            label(28, y + 5, k.title(), 17, INK, 700)
        label(147, y + 5, a.title(), 17, TEAL if a == "local" else BLUE, 700)
    line(28, 221, 1050, 221, "#d9e0e4")
    for left, key, title, unit in (
        (254, "f1", "Stitch F1  (percentage points)", 100),
        (669, "directed", "Net repairs per 100 images", 100),
    ):
        label(left, 113, title, 17, INK, 700)

        def value(k, a, field, key=key, unit=unit):
            return int(pairs[k, a, key][field]) * unit / 1e6

        extent = max(
            abs(value(k, a, f))
            for k, a in cases
            for f in ("lo_ppm", "hi_ppm", "delta_ppm")
        )
        span = next(
            x
            for x in [
                0.01,
                0.02,
                0.05,
                0.1,
                0.2,
                0.3,
                0.5,
                0.75,
                1,
                1.5,
                2,
                3,
                5,
                8,
                10,
                15,
                20,
                25,
                30,
                40,
                50,
                80,
                100,
            ]
            if x > extent
        )

        def point(x, left=left, span=span):
            return left + 144 + 140 * x / span

        for v in (-span, 0, span):
            x = point(v)
            line(x, 130, x, 305, "#8b9eaa" if v == 0 else "#d9e0e4", 1.5)
            label(x, 326, f"{v:g}", 15, MUTED, 400, "middle")
        for j, (k, a) in enumerate(cases):
            y = 157 + j * 43
            color = TEAL if a == "local" else BLUE
            lo, t, hi = [value(k, a, f) for f in ("lo_ppm", "delta_ppm", "hi_ppm")]
            line(point(lo), y, point(hi), y, color, 3)
            for v in (lo, hi):
                line(point(v), y - 5, point(v), y + 5, color, 2)
            s.append(f'<circle cx="{point(t):.2f}" cy="{y}" r="6" fill="{color}" />')
            label(left + 370, y + 5, f"{t:+.2f}", 17, color, 700, "end")
    label(
        28,
        365,
        "500 development images including 32 rejections. Bars show 95% intervals from 10,000 paired resamples of contour groups.",
        16,
        MUTED,
    )
    return "\n".join([*s, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "local_identity.svg").write_text(figure(), encoding="utf8", newline="\n")
