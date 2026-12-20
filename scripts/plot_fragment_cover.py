"""Contrast the anonymous cover ceiling at fixed width and fixed retrieval budget."""

from itertools import pairwise

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = read("minports_curve")
    broad = [
        r
        for r in read("unboundpanel_counts")
        if r["subset"] == "novel" and r["pool"] == "all"
    ]
    series = [("all", "All 10,000 sources", TEAL), ("nearest64", "Nearest 64", BLUE)]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="465" viewBox="0 0 980 465" role="img" aria-labelledby="title"><title id="title">Exact boundary and role coverage on 42 novel multigraphs</title><rect width="980" height="465" fill="white"/><g font-family="Arial, sans-serif">'
    ]

    def text(x, y, label, size=15, c=INK, w=400, a="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-weight="{w}" text-anchor="{a}" font-size="{size}">{label}</text>'
        )

    def line(x, y, u, v, c="#D8E1E7", width=1):
        svg.append(f'<path d="M{x},{y} L{u},{v}" stroke="{c}" stroke-width="{width}"/>')

    text(
        25,
        36,
        "How many of the 42 novel sewing graphs could be assembled?",
        23,
        INK,
        700,
    )
    text(
        25,
        66,
        "A hit requires all boundary slots, partner edges, flips, operation types and donor directions.",
        16,
        SLATE,
    )
    text(25, 108, "Capacity by exposed stitches per piece", 18, INK, 700)

    def X(k):
        return 60 + 31 * (k - 4)

    def Y(v):
        return 355 - v * 5.3

    for v in (0, 10, 20, 30, 40):
        line(60, Y(v), 556, Y(v))
        text(48, Y(v) + 5, v, 14, SLATE, 400, "end")
    for k in range(4, 21, 2):
        text(X(k), 377, k, 14, SLATE, 400, "middle")
    for j, (key, label, color) in enumerate(series):
        points = [
            (X(int(r["cap"])), Y(int(r["cumulative"])))
            for r in rows
            if r["pool"] == key
        ]
        for (x, y), (u, v) in pairwise(points):
            line(x, y, u, y, color, 2.6)
            line(u, y, u, v, color, 2.6)
        for x, y in points:
            svg.append(f'<circle cx="{x}" cy="{y}" r="3.3" fill="{color}"/>')
        text(566, points[-1][1] + 5, round((355 - points[-1][1]) / 5.3), 15, color, 700)
        line(70 + 256 * j, 404, 99 + 256 * j, 404, color, 3)
        text(111 + 256 * j, 409, label, 15, color, 700)
    line(609, 101, 609, 409)
    text(631, 108, "Without a port limit", 18, INK, 700)
    for j, (r, label, color) in enumerate(
        zip(
            broad,
            ("Boundary and flips", "Also types", "Also donor sides"),
            (SLATE, BLUE, TEAL),
            strict=True,
        )
    ):
        y = 147 + j * 78
        text(631, y, label)
        v = int(r["available"])
        text(950, y, str(v) + " / 42", 16, color, 700, "end")
        svg.append(
            f'<rect x="631" y="{y + 12}" width="319" height="17" fill="#E6EDF2"/><rect x="631" y="{y + 12}" width="{319 * v / 42}" height="17" fill="{color}"/>'
        )
    text(631, 370, "Six designs lack at least one", 16, RUST, 700)
    text(631, 393, "required panel in the full library.", 16, RUST, 700)
    text(
        25,
        448,
        "Reference-assisted assembly from training programs. Counts do not measure autonomous generation or geometry.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/fragment_cover.svg").write_bytes(figure().encode("utf8"))
