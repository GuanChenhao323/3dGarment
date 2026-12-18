"""Retained joint checks and the topology bottleneck in the same comparison."""

from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = {
        (r["support"], r["method"], r["schedule"]): r for r in read("cumulative_scores")
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="610" viewBox="0 0 1100 610" role="img" aria-labelledby="title desc">',
        '<title id="title">Retaining independent and predicted seam checks across conversion</title>',
        '<desc id="desc">On 484 designs outside the pilot, 47 joint successes survived both conversions before correction, 74 after a fixed allowance, and 80 after per-edge scaling. The latter retained all 80 joint successes. All methods failed on the 42 training-unseen graphs.</desc>',
        '<rect width="1100" height="610" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, size=16, c=INK, b=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{c}" font-weight="{700 if b else 400}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(
        28, 40, "Which generated patterns still pass after conversion?", 27, INK, True
    )
    label(
        28,
        71,
        "484 development designs outside the pilot. All counts include rejected requests and unmatched drawings.",
        17,
        SLATE,
    )
    rect(27, 91, 1046, 1, "#D3DFE4")
    label(28, 125, "Program with three correction policies", 20, INK, True)
    rect(32, 147, 15, 15, TEAL)
    label(57, 160, "Pass on curves, DXF and mesh", 16, TEAL)
    rect(324, 147, 15, 15, "#F2C6AF")
    label(349, 160, "Fail a conversion", 16, RUST)
    for i, (k, name) in enumerate(
        (("direct", "Direct"), ("fixed", "Fixed"), ("scaled", "Scaled"))
    ):
        r = rows["outside", "program", k]
        v = int(r["retained_joint"])
        n = int(r["joint"])
        y = 196 + 49 * i
        label(31, y + 6, name, 17, INK, True)
        rect(121, y - 12, 4.7 * v, 25, TEAL)
        rect(121 + 4.7 * v, y - 12, 4.7 * (n - v), 25, "#F2C6AF")
        label(119 + 4.7 * v - 7, y + 6, v, 16, "white", True, "end")
        if n > v:
            label(129 + 4.7 * n, y + 6, f"{n - v} lost", 15, RUST, True)
        else:
            label(129 + 4.7 * n, y + 6, "0 lost", 15, TEAL, True)
    rect(620, 115, 1, 213, "#D3DFE4")
    label(649, 125, "Where new passes failed before", 20, INK, True)
    z = next(
        r
        for r in read("cumroutes_changes")
        if (r["method"], r["support"], r["schedule"], r["baseline"])
        == ("program", "outside", "scaled", "direct")
    )
    for i, (field, name) in enumerate(
        (
            ("dxf", "DXF only"),
            ("mesh", "Mesh only"),
            ("both", "Both formats"),
            ("analytic", "Rematching"),
        )
    ):
        v = int(z["from_" + field])
        y = 166 + 36 * i
        label(650, y, name, 16)
        rect(838, y - 12, 10 * v, 14, "#8CBAB9")
        label(1035, y, v, 16, INK, True)
    label(
        650,
        319,
        f"{z['gains']} gains and {z['losses']} losses against Direct",
        16,
        TEAL,
        True,
    )
    rect(27, 346, 1046, 1, "#D3DFE4")
    label(
        28,
        380,
        "Same correction, different sources of seam instructions",
        20,
        INK,
        True,
    )
    for x, t in [
        (30, "With Scaled"),
        (260, "T2"),
        (419, "Verified"),
        (590, "Retained"),
        (762, "Retained joint"),
        (938, "Joint on new graphs"),
    ]:
        label(x, 413, t, 15, SLATE, True, "start" if x == 30 else "middle")
    for i, m in enumerate(("program", "mode", "measured", "equal")):
        r = rows["outside", m, "scaled"]
        y = 444 + 31 * i
        if not i % 2:
            rect(27, y - 21, 1046, 30, "#F1F6F8")
        label(31, y, m.title(), 16, INK, True)
        for x, k in (
            (260, "t2"),
            (419, "verified"),
            (590, "retained"),
            (762, "retained_joint"),
        ):
            label(
                x, y, r[k], 16, TEAL if k == "retained_joint" else INK, True, "middle"
            )
        v = rows["novel", m, "scaled"]
        label(938, y, f"{v['retained_joint']} / {v['n']}", 16, RUST, True, "middle")
    label(
        28,
        584,
        "Joint success requires independent verification, correct instructions and satisfaction of those instructions.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/cumulative_margin.svg").write_bytes(figure().encode("utf8"))
