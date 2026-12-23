"""Illustrate how a new free endpoint changes the edge assignment."""

import itertools
from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, SLATE, TEAL, read


def distance(a, b, c, d):
    def points(x, y):
        return [x + (y - x) * i / 15 for i in range(16)]

    def cost(x, y):
        return sum(min(abs(u - v) for v in y) for u in x) / 16

    x, y = points(a, b), points(c, d)
    return (cost(x, y) + cost(y, x)) / 2


def figure():
    rows = {
        (r["drawing"], r["variant"]): r
        for r in read("free_competition")
        if r["subset"] == "all"
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="446" viewBox="0 0 1100 446" role="img" aria-labelledby="title desc">',
        '<title id="title">An extra free endpoint can change which edge gets matched</title>',
        '<desc id="desc">The same generated seam wins the match before subdivision and loses to the adjacent free segment afterwards. Complete design counts are reported separately.</desc>',
        '<rect width="1100" height="446" fill="white"/>',
    ]

    def label(x, y, t, n=17, c=INK, b=400, a="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{n}" font-weight="{b}" fill="{c}" text-anchor="{a}">{escape(str(t))}</text>'
        )

    def box(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    rust = "#AF461C"
    pale = "#D6E0E7"
    label(24, 36, "Same seam, different geometric assignment", 26, INK, 700)
    label(24, 67, "Illustration   /   100 mm boundary", 18, SLATE)
    for i, (name, y, breaks) in enumerate(
        (
            ("Target", 131, [0, 45, 100]),
            ("Generated", 215, [0, 80, 100]),
            ("After split", 299, [0, 40, 80, 100]),
        )
    ):
        label(24, y + 6, name, 17, INK, 700)
        for j, (a, b) in enumerate(itertools.pairwise(breaks)):
            x = 150 + 4 * a
            w = 4 * (b - a)
            sewn = b == 100
            box(x + 1, y - 16, w - 2, 32, TEAL if sewn else pale)
            label(
                x + w / 2,
                y + 5,
                "Sewn" if sewn else "Free",
                15,
                "#FFFFFF" if sewn else INK,
                700,
                "middle",
            )
            if i and (i == 1 and sewn or i == 2 and a == 40):
                box(x + 1, y + 18, w - 2, 4, rust)
        for a in breaks:
            label(150 + 4 * a, y - 24, a, 14, SLATE, 400, "middle")
    box(24, 350, 22, 4, rust)
    label(55, 357, "Assigned to the target sewn edge", 16, rust, 700)
    v = distance(80, 100, 45, 100)
    z = distance(40, 80, 45, 100)
    label(24, 391, f"Edge cost falls from {v:.2f} to {z:.2f} mm when the new free", 16)
    label(24, 414, "segment takes the match. No point on the seam moved.", 16)
    box(585, 60, 1, 360, pale)
    label(614, 67, "Complete matches   /   500 images", 18, SLATE)
    label(614, 110, "Subdivision", 16, INK, 700)
    for x, k in ((895, "Geometry"), (1020, "Program")):
        label(x, 110, k, 16, INK, 700, "middle")
    for j, (key, title) in enumerate(
        (
            ("original", "Original"),
            ("generated", "Generated side"),
            ("reference", "Target side"),
            ("both", "Both sides"),
            ("sewn", "Sewn edges only"),
        )
    ):
        y = 146 + j * 46
        box(614, y - 23, 454, 1, pale)
        label(614, y + 5, title, 17, INK, 700 if not j else 400)
        for x, k in ((895, "geometry"), (1020, "program")):
            count = int(rows[k, key]["complete"])
            change = count - int(rows[k, "original"]["complete"])
            label(
                x,
                y + 5,
                f"{count} ({change:+d})" if j else count,
                17,
                TEAL if change > 0 else rust if change < 0 else BLUE,
                700,
                "middle",
            )
    label(614, 391, "Last row uses target sewing status. These are", 16, SLATE)
    label(614, 414, "matching outcomes before checking seam lengths.", 16, SLATE)
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "free_competition.svg").write_bytes(figure().encode())
