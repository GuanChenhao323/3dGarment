"""Paired diagnostics from the eight continuously supported assembly runs."""

from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = read("skirtclosure_checks")
    assert len(rows) == 8 and all(int(r["complete"]) for r in rows)
    names = {
        "reference": "Reference",
        "original_base": "Original",
        "direct_base": "Direct",
        "direct_edit": "Direct + edit",
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="613" viewBox="0 0 1100 613" role="img" aria-labelledby="title desc">',
        '<title id="title">Seam closure and intersection counts on one skirt</title>',
        '<desc id="desc">After projecting multiple vertex copies at two junctions, the peak gap fell below one millimetre in every run. Cloth intersections persisted in every case.</desc>',
        '<rect width="1100" height="613" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, size=16, c=INK, b=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{c}" font-weight="{700 if b else 400}">{escape(str(t))}</text>'
        )

    def line(x, y, u, v, c, w=1):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>'
        )

    def dot(x, y, old):
        svg.append(
            f'<circle cx="{x}" cy="{y}" r="{6 if old else 4}" stroke="{SLATE if old else TEAL}" stroke-width="2" fill="{"white" if old else TEAL}"/>'
        )

    label(
        28, 41, "Cloth intersections persist after both junctions close", 27, INK, True
    )
    label(
        28,
        73,
        "One skirt, two bodies, continuous waist support. Final frame of each run.",
        17,
        SLATE,
    )
    dot(771, 67, True)
    label(786, 73, "Original solver", 16, SLATE)
    dot(940, 67, False)
    label(954, 73, "With closure", 16, TEAL, True)
    line(28, 92, 1072, 92, "#CFDAE1")
    for i in range(8):
        if i % 4 < 2:
            svg.append(
                f'<rect x="25" y="{175 + 44 * i}" width="1050" height="44" fill="#F3F7F9"/>'
            )
    label(32, 126, "Drawing", 18, INK, True)
    label(170, 126, "Body", 18, INK, True)
    label(283, 126, "Largest seam gap (mm)", 18, INK, True)
    label(679, 126, "Intersecting face pairs", 18, INK, True)
    for start, width, scale, ticks in [
        (285, 255, 12, range(0, 13, 3)),
        (683, 270, 70, range(0, 71, 14)),
    ]:
        for v in ticks:
            x = start + width * v / scale
            gate = scale == 12 and v == 3
            line(x, 166, x, 527, RUST if gate else "#D1DDE3")
            label(
                x,
                158,
                "3 limit" if gate else v,
                15,
                RUST if gate else SLATE,
                gate,
                "middle",
            )
    for i, r in enumerate(rows):
        y = 197 + 44 * i
        if i % 2 == 0:
            label(32, y + 5, names[r["arm"]], 16, INK, True)
        label(170, y + 5, "Mean" if r["avatar"] == "mean" else "Capsule", 16, SLATE)
        for k, x, w, scale, tx in [
            ("gap_um", 285, 255, 12000, 557),
            ("remote", 683, 270, 70, 977),
        ]:
            a, b = [int(r[s + k]) for s in ("old_", "")]
            u = x + w * a / scale
            v = x + w * b / scale
            line(u, y, v, y, "#9DB1BD", 3)
            dot(u, y, True)
            dot(v, y, False)
            label(
                tx,
                y + 5,
                f"{a / 1000:.2f} → {b / 1000:.2f}" if k == "gap_um" else f"{a} → {b}",
                15,
                INK,
            )
    before, after = [sum(int(r[s + "static"]) for r in rows) for s in ("old_", "")]
    passed = sum(int(r["clean"]) for r in rows)
    label(
        28,
        561,
        f"Static criterion met in {before} runs before closure and {after} after. {passed} of 8 passed all checks after closure.",
        18,
        INK,
        True,
    )
    label(
        28,
        591,
        "The counts exclude triangle pairs that touch at a vertex on the sewn surface. The runs share a design.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/skirt_support.svg").write_bytes(figure().encode("utf8"))
