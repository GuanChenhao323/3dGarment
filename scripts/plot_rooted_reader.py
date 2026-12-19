"""Draw two synthetic components with the same local occupancy words."""

from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL


def figure():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 428" width="960" height="428" role="img" aria-labelledby="title desc">',
        '<title id="title">When does a sewing graph distinguish the two ends of a seam?</title>',
        '<desc id="desc">The two focal panels have matching occupancy words. A triangle and a pentagon break the symmetry, whereas two triangles preserve it.</desc>',
        '<rect width="960" height="428" fill="white"/>',
        '<g font-family="Arial,sans-serif">',
    ]

    def text(x, y, msg, size=16, color=INK, bold=False, anchor="start"):
        weight = 700 if bold else 400
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}" fill="{color}">{escape(msg)}</text>'
        )

    def line(x1, y1, x2, y2, c, w=2, dash="none"):
        svg.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>'
        )

    def panel(points):
        v = " ".join(f"{x},{y}" for x, y in points)
        svg.append(
            f'<polygon points="{v}" fill="#F7FAFB" stroke="{INK}" stroke-width="2" stroke-linejoin="round"/>'
        )

    text(22, 33, "Can connectivity tell the two sides apart?", 24, bold=True)
    text(
        22,
        61,
        "Both sides of the highlighted seam have the same boundary sequence of sewn, free, sewn, free.",
        16,
        SLATE,
    )
    line(480, 86, 480, 354, "#DBE3E8", 1)
    for i, cx in enumerate((240, 720)):
        text(
            cx,
            106,
            ("Different neighbors", "Symmetric neighbors")[i],
            19,
            bold=True,
            anchor="middle",
        )
        for s in (-1, 1):

            def p(x, y, s=s, cx=cx):
                return (cx + s * x, y)

            panel([p(19, 148), p(104, 148), p(104, 233), p(19, 233)])
            n = 3 if s < 0 or i else 5
            outer = [p(139, 148), p(139, 233)]
            outer += (
                [p(211, 190)] if n == 3 else [p(189, 233), p(218, 190), p(189, 148)]
            )
            panel(outer)
            text(*p(61, 198), "1010", 17, SLATE, True, "middle")
            text(*p(169, 198), str(n), 17, SLATE, True, "middle")
            for x in (104, 139):
                line(*p(x, 148), *p(x, 233), TEAL, 4)
            line(*p(19, 148), *p(19, 233), RUST, 5)
            for y in (162, 190, 218):
                line(*p(104, y), *p(139, y), TEAL, 1.5, "4 4")
        for y in (162, 190, 218):
            line(cx - 19, y, cx + 19, y, RUST, 1.5, "4 4")
        text(
            cx,
            276,
            ("3 edges on one side, 5 on the other", "3 edges on both sides")[i],
            16,
            bold=True,
            anchor="middle",
        )
        for j, t in enumerate(
            (
                (
                    "A traversal can distinguish the sides.",
                    "Training votes can now specify a donor.",
                ),
                (
                    "Exchanging sides preserves the graph.",
                    "A directional choice needs another cue.",
                ),
            )[i]
        ):
            text(cx, 308 + 22 * j, t, 16, SLATE, anchor="middle")
    line(22, 359, 938, 359, "#DBE3E8", 1)
    for x, c, label in (
        (30, RUST, "Queried seam"),
        (208, TEAL, "Other seams"),
        (379, INK, "Free boundary"),
    ):
        line(x, 383, x + 25, 383, c, 4)
        text(x + 36, 388, label, 15)
    text(575, 388, "1 = sewn edge      0 = free edge", 15, SLATE)
    text(
        22,
        416,
        "Synthetic diagrams. Numbers on the outer panels count edges. All sewing flips are the same.",
        14,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/rooted_reader.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
