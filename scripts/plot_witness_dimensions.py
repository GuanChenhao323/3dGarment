"""Plot the exact-plan diagnostic and a separate audit of reference labels."""

from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = {
        r["method"]: r for r in read("dimensions_scores") if r["support"] == "novel"
    }
    seams = next(
        r
        for r in read("roundtripref_seams")
        if r["support"] == "all" and r["kind"] == "all"
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="618" viewBox="0 0 1100 618" role="img" aria-labelledby="title desc">',
        '<title id="title">Supplying the plan leaves a geometry problem</title>',
        '<desc id="desc">Five of 42 generated drawings matched the supplied signed plan under independent reassignment. Correct declarations before closure reduced length failures, but only four drawings matched. On all 500 references, most seam failures preceded coordinate serialization.</desc>',
        '<rect width="1100" height="618" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, s=16, c=INK, b=False, where="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{s}" fill="{c}" font-weight="{700 if b else 400}" text-anchor="{where}">{escape(str(t))}</text>'
        )

    def bar(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    label(28, 41, "An exact sewing plan still leaves a geometry problem", 26, INK, True)
    label(
        28,
        73,
        "42 designs with unseen panel graphs. The generator receives the correct panels, boundary order and stitch partners.",
        17,
        SLATE,
    )
    bar(27, 92, 1045, 1, "#CEDBE2")
    label(28, 128, "Information supplied", 17, INK, True)
    label(313, 128, "Complete matches / 42", 17, TEAL, True)
    label(697, 128, "Seams over 3 mm / 2,194", 17, RUST, True)
    fields = (
        ("predicted", "Plan"),
        ("declared", "Plan + declarations"),
        ("global", "Plan + total perimeter"),
        ("order", "Plan + size order"),
        ("size", "Plan + panel perimeters"),
        ("shape", "Plan + normalized shapes"),
        ("both", "Plan + full geometry"),
    )
    for i, (k, name) in enumerate(fields):
        y = 161 + 37 * i
        if i % 2 == 0:
            bar(26, y - 21, 1047, 34, "#F2F6F8")
        label(30, y + 2, name, 16, INK, k in ("predicted", "declared"))
        r = rows[k]
        for x, w, n, m, c in (
            (313, 278, 42, "complete", TEAL),
            (697, 278, 2194, "supplied_over", RUST),
        ):
            a = int(r[m])
            bar(x, y - 12, w, 13, "#DFE8ED")
            bar(x, y - 12, w * a / n, 13, c)
            label(x + w + 15, y + 2, f"{a:,}", 16, c, True)
    label(
        28,
        431,
        "Matching uses the generated geometry. Lengths use all supplied stitch addresses before final projection.",
        16,
        SLATE,
    )
    bar(27, 450, 1045, 1, "#CEDBE2")
    label(28, 484, "Tracing the reference errors across all 500 designs", 20, INK, True)
    for x, f, t in (
        (29, "harvest", "before encoding"),
        (265, "removed", "resolved"),
        (474, "persistent", "persisted"),
        (682, "introduced", "introduced"),
        (891, "decoded", "after decoding"),
    ):
        label(
            x,
            530,
            seams[f],
            30,
            TEAL if f == "removed" else RUST if f == "introduced" else INK,
            True,
        )
        label(x, 557, t, 16, SLATE)
    label(
        28,
        597,
        "Of 14,266 reference seams, 642 exceeded the tolerance in both the harvested and decoded drawings.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/witness_dimensions.svg").write_bytes(figure().encode("utf8"))
