"""Show reference-assisted availability separately from actual selections."""

from html import escape

from plot_contour_audit import INK, ROOT, SLATE, TEAL, read


def figure():
    table = {(r["support"], r["bank"]): r for r in read("cover_instructions")}
    metrics = [
        ("incidence", "Sewing graph"),
        ("oriented", "Oriented sewing order"),
        ("operations2", "+ All operation types"),
        ("operations3", "+ All donor sides"),
        ("operations_sewn", "+ Amounts within 3 mm"),
        ("operations_exact", "+ Free edge subdivisions"),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 403" width="1040" height="403" role="img" aria-labelledby="title desc">',
        '<title id="title">Program availability before coordinate prediction</title>',
        '<desc id="desc">Counts of designs with at least one compatible prediction at each level, compared with original selections. Development images include the unfamiliar graphs. Each horizontal scale spans its own denominator.</desc>',
        '<rect width="1040" height="403" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=16, color=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{w}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(
        18,
        31,
        "How many designs have a correct program in the candidate list?",
        23,
        INK,
        700,
    )
    rect(19, 52, 22, 11, INK)
    label(51, 63, "Original selection")
    rect(228, 52, 22, 11, TEAL)
    label(260, 63, "Additional designs reachable with reference answers")
    label(18, 103, "Cumulative requirements", 16, SLATE, 700)
    for x, key, title in [
        (290, "all", "All 500 images"),
        (672, "novel", "42 unfamiliar graphs"),
    ]:
        a = table[key, "original"]
        b = table[key, "all"]
        n = int(b["n"])
        label(x, 103, title, 18, INK, 700)
        label(x + 334, 103, "Original / Any", 14, SLATE, 400, "end")
        last = (n, n)
        for i, (k, name) in enumerate(metrics):
            u, v = int(a[k]), int(b[k])
            assert 0 <= u <= v <= last[1] and u <= last[0]
            last = (u, v)
            y = 138 + 40 * i
            if key == "all":
                label(18 if i < 2 else 34, y + 5, name)
            rect(x, y - 8, 234, 16, "#E8EFF2")
            rect(x, y - 8, 234 * v / n, 16, TEAL)
            rect(x, y - 8, 234 * u / n, 16, INK)
            label(x + 334, y + 5, f"{u} / {v}", 16, INK, 700, "end")
    label(
        18,
        384,
        "Each bar spans its own group size. Both use the learned operation reader. The 42 designs are included in the 500.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/cover_programs.svg").write_bytes(figure().encode())
