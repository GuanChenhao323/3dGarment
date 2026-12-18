"""Separate verification of two proposals from their instruction sources."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, SLATE, TEAL, read


def figure():
    def index(table):
        return {r["method"]: r for r in read(table) if r["support"] == "all"}

    scores = index("rule_source_scores")
    ties = index("tie_scores")
    base = index("redraft_scores")
    upper = next(
        r
        for r in read("tie_bound")
        if r["policy"] == "native" and r["metric"] == "verified"
    )
    assert (
        int(upper["motion"])
        == int(scores["native"]["verified"])
        == int(ties["native_min"]["verified"])
    )
    assert all(int(scores[k]["n"]) == 500 for k in scores)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="604" viewBox="0 0 1060 604" role="img" aria-labelledby="title desc">',
        '<title id="title">Selecting between two generated cutting patterns</title>',
        '<desc id="desc">Counts out of 500 development images. The two proposals come from different 8B adapters. The oracle can use the independent grades.</desc>',
        '<rect width="1060" height="604" fill="white"/><g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=16, c=INK, b=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(x, y, x2, c, w=1):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y}" stroke="{c}" stroke-width="{w}"/>'
        )

    label(24, 37, "How much does a second drawing help?", 26, INK, True)
    label(24, 69, "A    Verified designs out of 500 development images", 19, BLUE, True)
    rows = [
        ("Geometry with procedure lookup", base["G"], BLUE),
        ("Program with emitted rules", base["E"], BLUE),
        ("Two drawings, Geometry first", base["native"], TEAL),
        ("Two drawings, smaller correction", scores["native"], TEAL),
        ("Either verifies, reference required", {"verified": upper["union"]}, SLATE),
    ]
    for i, (title, r, col) in enumerate(rows):
        y = 100 + 32 * i
        n = int(r["verified"])
        label(24, y + 5, title)
        line(300, y, 940, "#E2EBF0", 14)
        line(300, y, 300 + 6.4 * n, col, 14)
        label(1017, y + 6, n, 18, col, True, "end")
    label(300, 258, 0, 13, SLATE, False, "middle")
    label(620, 258, 50, 13, SLATE, False, "middle")
    label(940, 258, 100, 13, SLATE, False, "middle")
    line(24, 275, 1036, "#C4D5DE", 2)
    label(
        24, 306, "B    Same two drawings, same smaller-correction rule", 19, TEAL, True
    )
    for x, h in (
        (24, "Instructions"),
        (420, "T2"),
        (550, "Verified"),
        (685, "Joint"),
        (834, "Cut failures"),
        (1017, "Stitch F1"),
    ):
        label(x, 342, h, 16, SLATE, True, "start" if x == 24 else "end")
    for i, (k, title) in enumerate(
        [
            ("equal", "Equal length"),
            ("measured", "Training measurements"),
            ("procedure", "Procedure lookup"),
            ("native", "Lookup plus emitted rules"),
        ]
    ):
        y = 377 + 36 * i
        r = scores[k]
        label(24, y, title)
        for x, f in (
            (420, "t2"),
            (550, "verified"),
            (685, "joint"),
            (834, "t1_fail"),
            (1017, "f1_ppm"),
        ):
            v = r[f] if f != "f1_ppm" else f"{int(r[f]) / 1e6:.4f}"
            label(x, y, v, 17, TEAL if f == "verified" else INK, f == "verified", "end")
    line(24, 507, 1036, "#C4D5DE", 2)
    label(
        24,
        536,
        "When both drawings pass their own checks, choose the smaller maximum vertex displacement.",
        16,
        SLATE,
    )
    label(
        24,
        562,
        "In the final row, only the Program drawing uses its emitted rules. Geometry keeps the procedure lookup.",
        16,
        SLATE,
    )
    label(
        24,
        587,
        "Joint requires verification, recovery of every reference instruction and satisfaction of all predicted instructions.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/redraft.svg").write_bytes(figure().encode())
