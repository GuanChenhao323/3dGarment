"""Illustrate a necessary shape condition and its tolerance dependence."""

import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAL = "#006F68"
RUST = "#AE471B"
INK = "#152F40"
GRAY = "#425C6B"
LINE = "#CCD8DE"


def draw():
    with (HERE.parent / "reports" / "outline_width.csv").open(encoding="ascii") as f:
        data = {
            (v["arm"], v["mode"], int(v["mm"])): (
                int(v["missing_blocked"]),
                int(v["valid_subset"]),
            )
            for v in csv.DictReader(f)
            if v["group"] == "novel" and v["scope"] == "absent"
        }
    if len(data) != 12:
        raise ValueError("Missing sensitivity rows")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 410" width="1100" height="410" role="img" aria-labelledby="title desc">',
        '<title id="title">How many drawings lack a physically compatible outline?</title>',
        '<desc id="desc">Splitting an edge preserves the width. On unfamiliar graphs with count and size errors, a ten millimetre bound excludes at least one missing-size target in 23 designs per arm without scaling.</desc>',
        '<rect width="1100" height="410" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, text, size=16, color=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{color}">{escape(str(text))}</text>'
        )

    def line(a, b, c, d, color=LINE, w=1):
        svg.append(
            f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" stroke="{color}" stroke-width="{w}"/>'
        )

    label(22, 32, "A   Splitting leaves width unchanged", 21, bold=True)
    label(450, 32, "B   Designs with at least one excluded panel", 21, bold=True)
    line(423, 12, 423, 357)
    for j, (mid, w, title, color) in enumerate(
        (
            (85, 100, "Original", INK),
            (218, 100, "Split edge", TEAL),
            (351, 60, "Narrower", RUST),
        )
    ):
        l, r = mid - w // 2, mid + w // 2
        pts = [
            (l, 228),
            (l + 10, 130),
            (mid - 14, 93),
            (mid, 105),
            (mid + 14, 93),
            (r - 10, 130),
            (r, 228),
        ]
        if j == 1:
            pts.extend([(mid + 24, 228), (mid - 12, 228)])
        path = " ".join(f"{x},{y}" for x, y in pts)
        svg.append(
            f'<polygon points="{path}" fill="{color}" fill-opacity=".055" stroke="{color}" stroke-width="2"/>'
        )
        for x, y in pts:
            svg.append(f'<circle cx="{x}" cy="{y}" r="3.6" fill="{color}"/>')
        for x in (l, r):
            line(x, 241, x, 266, color, 1.5)
        line(l, 254, r, 254, color, 1.5)
        label(mid, 287, f"{w} mm", 16, color, True, "middle")
        label(mid, 319, title, 16, INK, False, "middle")
    label(450, 65, "Required distance tolerance", 16, GRAY)
    for i, h in enumerate((3, 10, 20)):
        label(706 + i * 142, 65, f"{h} mm", 16, INK, True, "middle")
    for j, (arm, expected) in enumerate((("geometry", 24), ("program", 26))):
        y = 101 + 142 * j
        label(450, y, f"{arm.title()}   /   {expected} designs", 17, bold=True)
        line(450, y + 10, 1081, y + 10)
        for i, (m, title, col) in enumerate(
            (("rigid", "Fixed scale", RUST), ("scale", "Scale each copy", TEAL))
        ):
            yy = y + 41 + i * 44
            label(450, yy, title, 16, GRAY)
            for k, h in enumerate((3, 10, 20)):
                n, d = data[arm, m, h]
                if not 0 <= n <= d == expected:
                    raise ValueError("Unexpected group")
                x = 650 + 142 * k
                line(x, yy - 5, x + 64, yy - 5, "#DFE7E9", 10)
                line(x, yy - 5, round(x + 64 * n / d, 3), yy - 5, col, 10)
                label(x + 76, yy, f"{n}/{d}", 16, col, True)
    line(22, 361, 1080, 361)
    label(
        22,
        388,
        "Unfamiliar graphs with panel-count errors and a missing edge count. A surviving width test does not establish a fit.",
        16,
        GRAY,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (HERE / "outline_width.svg").write_text(draw(), encoding="utf8", newline="\n")
