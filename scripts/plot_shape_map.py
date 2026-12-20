"""Draw the registered transfer from role-only gains to joint verdicts."""

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    g = {
        (r["control"], r["direction"]): r
        for r in read("shapemap_flow")
        if r["source"] == "geometry" and r["subset"] == "all"
    }
    p = {
        r["metric"]: r
        for r in read("shapemap_pairs")
        if r["source"] == "geometry"
        and r["subset"] == "all"
        and r["control"] == "procedure"
    }
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="353" viewBox="0 0 980 353" role="img" aria-labelledby="title">',
        '<title id="title">Paired role gains and losses on the frozen geometric correspondence</title>',
        '<rect width="980" height="353" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, t, size=15, col=INK, bold=False):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{col}">{t}</text>'
        )

    def bar(x, y, w, h, col):
        out.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="1" fill="{col}"/>'
        )

    label(
        18,
        28,
        "Which additional role predictions reached joint success?",
        21,
        INK,
        True,
    )
    label(
        18,
        54,
        "500 Geometry inputs with the same initial correspondence, numerical estimator and 10 mm motion budget",
        15,
        SLATE,
    )
    label(18, 92, "Only one reader recovered every role", 16, INK, True)
    label(714, 92, "Total", 15, SLATE, True)
    label(812, 92, "Passed jointly", 15, SLATE, True)
    for j, (name, k) in enumerate((("Shape only", "gain"), ("Procedure only", "loss"))):
        v = g["procedure", k]
        count, blocked, passed, limit = [
            int(v[f]) for f in ("roles", "blocked", "joint", "limit")
        ]
        assert (
            count == blocked + limit
            and count == int(p["donor"][k])
            and passed == int(p["joint"][k])
        )
        y = 112 + 52 * j
        label(18, y + 22, name, 16, INK, True)
        for i in range(count):
            col = TEAL if i < passed else BLUE if i < limit else RUST
            bar(172 + 22 * i, y, 19, 30, col)
        label(724, y + 22, count, 18, INK, True)
        label(854, y + 22, passed, 18, TEAL, True)
    for x, t, c in (
        (18, "Joint success", TEAL),
        (227, "Unblocked, failed another check", BLUE),
        (582, "Excluded by the motion bound", RUST),
    ):
        bar(x, 221, 14, 14, c)
        label(x + 23, 234, t)
    bar(18, 259, 938, 1, "#D0DDE3")
    for x, k, t in (
        (18, "donor", "Net change in complete roles"),
        (502, "joint", "Net change in joint successes"),
    ):
        r = p[k]
        label(x, 290, t, 16, INK, True)
        value = int(r["delta"])
        label(x, 321, f"{value:+d} designs" if value else "0 designs", 19, TEAL, True)
        label(
            x + 150,
            321,
            f"95% interval [{float(r['lo']):g}, {float(r['hi']):g}]",
            16,
            SLATE,
        )
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/shape_map.svg").write_text(figure(), encoding="utf8", newline="\n")
