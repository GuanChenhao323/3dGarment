"""Plot within-design directions of change on the full and additional XPBD pairs."""

from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read

METRICS = (
    ("f239_remote", "Intersecting triangle pairs"),
    ("inside", "Vertices inside body"),
    ("seam_mean_um", "Mean seam gap"),
    ("seam_max_um", "Maximum seam gap"),
    ("strain95_ppm", "95th percentile strain"),
)


def figure():
    rows = {
        (r["cohort"], r["metric"]): r
        for r in read("discordant_differences")
        if r["first"] == "verified"
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 944 380" width="944" height="380" role="img" aria-labelledby="title">',
        '<title id="title">Final XPBD measures, comparing the projection passing 2D verification with the other projection on each design</title>',
        '<rect width="944" height="380" fill="white"/>',
        '<g font-family="Arial,sans-serif">',
    ]

    def text(x, y, s, size=15, color=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{w}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def bar(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    same = "#DCE3E9"
    text(
        20,
        31,
        "How often did a 2D pass coincide with lower values after assembly?",
        22,
        w=700,
    )
    text(
        20,
        57,
        "Both projections start from the same generated draft. Only one passes the independent 2D checks.",
        16,
        SLATE,
    )
    for x, k, c in [(20, "Lower", TEAL), (122, "Tied", same), (201, "Higher", RUST)]:
        bar(x, 77, 15, 15, c)
        text(x + 22, 90, k, 15)
    text(
        306,
        90,
        "Counts compare the passing projection with the failing projection.",
        15,
        SLATE,
    )
    text(20, 130, "Final frame", 16, w=700)
    for j, (cohort, title) in enumerate(
        [("all", "All disagreements"), ("additional", "Excluding the prior example")]
    ):
        x = 288 + 323 * j
        row = rows[cohort, METRICS[0][0]]
        n = int(row["paired"])
        if n != int(row["n"]) or n <= 0:
            raise ValueError("Figure requires complete pairs")
        text(x + 145, 130, f"{title} (n = {n})", 16, w=700, anchor="middle")
        for i, (key, label) in enumerate(METRICS):
            y = 146 + 38 * i
            if j == 0:
                text(20, y + 19, label, 16)
            r = rows[cohort, key]
            start = 0
            for field, c in (("lower", TEAL), ("equal", same), ("higher", RUST)):
                count = int(r[field])
                if not count:
                    continue
                left = x + round(290 * start / n)
                start += count
                w = x + round(290 * start / n) - left
                bar(left, y, w - 1, 27, c)
                text(
                    left + w / 2,
                    y + 19,
                    str(count),
                    16,
                    INK if c == same else "white",
                    700,
                    "middle",
                )
            if start != n:
                raise ValueError("Counts do not partition the cohort")
    text(
        20,
        363,
        "At frame 239 both versions had fallen entirely below the body in four pairs. Triangulations can differ.",
        14,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/discordant_assembly.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
