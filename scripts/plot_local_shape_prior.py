"""Compare changes at initial generation with outcomes after independent rematching."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    initial = {v["arm"]: v for v in read("shapeprior_counts") if v["subset"] == "all"}
    final = {v["arm"]: v for v in read("shapeexec_counts") if v["subset"] == "all"}
    assert (
        len(initial) == 3
        and len(final) == 10
        and all(int(r["n"]) == 500 for r in [*initial.values(), *final.values()])
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="400" viewBox="0 0 1060 400" role="img" aria-labelledby="title">',
        '<title id="title">Counts before and after independent geometric checks on 500 development images</title>',
        '<rect width="1060" height="400" fill="white"/>',
        '<g font-family="Arial,sans-serif">',
    ]

    def text(x, y, v, size=16, col=INK, w=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" font-weight="{w}">{escape(str(v))}</text>'
        )

    def rect(x, y, w, h, col):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>')

    def bar(x, y, n, scale, col):
        assert 0 <= n <= scale
        rect(x, y - 14, 214, 15, "#EAF0F4")
        rect(x, y - 14, round(214 * n / scale, 2), 15, col)
        text(x + 222, y, n, 16, INK, 700)

    text(
        18, 33, "What changes when the generator redraws the same panels?", 23, INK, 700
    )
    text(
        18,
        59,
        "500 development images, one fit. Each pair shares its stitch partners and instructions.",
        16,
        SLATE,
    )
    for j, (title, rows) in enumerate(
        [
            (
                "A   Initial outline",
                (
                    ("complete", "Complete matches", 200, BLUE),
                    ("feasible", "Feasible programs", 100, TEAL),
                    ("cut_fail", "Cutting failures", 100, RUST),
                ),
            ),
            (
                "B   After projection",
                (
                    ("verified", "Verified", 120, TEAL),
                    ("joint", "Joint success", 120, TEAL),
                    ("t1_fail", "Cutting failures", 100, RUST),
                ),
            ),
        ]
    ):
        y = 102 + 144 * j
        text(18, y, title, 17, INK, 700)
        for h, (key, label, scale, col) in enumerate(rows):
            x = 212 + 281 * h
            text(x, y, label, 16, col, 700)
            for i, arm in enumerate(("free", "role")):
                yy = y + 37 + 34 * i
                if h == 0:
                    text(18, yy, ("Free", "Role prior")[i], 16, INK, 700 if i else 400)
                row = initial[arm] if j == 0 else final[arm + "_original"]
                bar(x, yy, int(row[key]), scale, SLATE if not i else col)
            text(x, y + 96, f"0 to {scale}", 13, SLATE)
        rect(18, y + 109, 1023, 1, "#CBD7DF")
    text(
        18,
        383,
        "Smaller counts are better for cutting failures. Projection allows 10 mm of L1 movement from each initial outline.",
        15,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/local_shape_prior.svg").write_bytes(figure().encode())
