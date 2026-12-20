"""Plot matched arc consistency and program recovery using public aggregates."""

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    z = next(
        r
        for r in read("arcpaired_summary")
        if r["subset"] == "nonmodal_eligible" and r["change"] == "all"
    )
    n = int(z["n"])
    m = int(z["designs"])
    s = next(
        r
        for r in read("arcpick_limits")
        if r["subset"] == "nonmodal" and r["method"] == "interval"
    )
    assert (
        int(s["eligible_gather"]) == m
        and z["first"] == s["first"]
        and z["selected"] == s["selected"]
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="333" viewBox="0 0 980 333" role="img" aria-labelledby="title">',
        '<title id="title">Projected lengths and reference recovery on identical eligible designs</title>',
        '<rect width="980" height="333" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, t, size=15, col=INK, bold=False):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{col}">{t}</text>'
        )

    def bar(x, y, w, col, h=17):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" fill="{col}"/>')

    label(
        18, 28, "Choosing a gather amount from the same eight candidates", 21, INK, True
    )
    label(
        18,
        54,
        f"One fixed set of {m} designs with nonmodal gathers and {n} directed panel pairs",
        16,
        SLATE,
    )
    label(18, 96, "Directed pairs passing the 3 mm check", 17, INK, True)
    label(568, 96, "Designs passing every instruction", 17, INK, True)
    bar(540, 80, 1, "#CFDADF", 187)
    for j, (t, a, b) in enumerate(
        (
            ("Generated lengths", "before", "after"),
            ("Reference requests", "correct_a", "correct_b"),
        )
    ):
        y = 134 + 79 * j
        label(18, y + 14, t)
        for k, (u, c) in enumerate(((a, BLUE), (b, TEAL))):
            v = int(z[u])
            bar(186, y + 25 * k, 285, "#EFF3F6")
            bar(186, y + 25 * k, 285 * v / n, c)
            label(481, y + 14 + 25 * k, v, 15, c, True)
    for j, (t, key, col) in enumerate(
        (
            ("First choice", "first", BLUE),
            ("Length selection", "selected", TEAL),
            ("Reference ceiling", "possible", RUST),
        )
    ):
        y = 135 + 49 * j
        v = int(s[key])
        label(568, y + 14, t)
        bar(718, y, 205, "#EFF3F6")
        bar(718, y, 205 * v / m, col)
        label(933, y + 14, v, 15, col, True)
    for x, t, c in (
        (18, "First choice", BLUE),
        (170, "Length selection", TEAL),
        (367, "Reference ceiling", RUST),
    ):
        bar(x, 279, 13, c, 13)
        label(x + 21, 291, t, 14)
    label(
        18,
        319,
        "The ceiling allows the grader to pick a different candidate for each pair under one consistent correspondence.",
        15,
        SLATE,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/arc_targets.svg").write_text(figure(), encoding="utf8", newline="\n")
