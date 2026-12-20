"""Compare matched image generators separately from role interventions."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    scores = {(r["support"], r["method"]): r for r in read("contract_counts")}
    for r in read("rank_probe_counts"):
        if r["arm"] != "coupled":
            scores[r["support"], r["arm"]] = r
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="488" viewBox="0 0 1060 488" role="img" aria-labelledby="title desc">',
        '<title id="title">Edge roles and predicted panel graphs</title>',
        '<desc id="desc">The first four rows use one image each. Both final rows use target information after grading. Each bar spans the stated number of development images.</desc>',
        '<rect width="1060" height="488" fill="white"/>',
    ]

    def label(x, y, v, size=16, c=INK, w=400):
        s.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{w}" fill="{c}">{escape(str(v))}</text>'
        )

    label(
        22,
        35,
        "Can the predicted roles of two edges guide their pairing?",
        25,
        INK,
        700,
    )
    label(
        22,
        64,
        "Each test requires one complete match per design. Dark bars show the number of matches.",
        16,
        SLATE,
    )
    label(262, 102, "All 500 images", 17, INK, 700)
    label(650, 102, "42 images with unfamiliar graphs", 17, INK, 700)
    s += ['<path d="M262 112H614 M650 112H1030" stroke="#bccbd0" fill="none"/>']
    cols = [
        ("all", "incidence", "Graph"),
        ("all", "direction", "All roles"),
        ("novel", "incidence", "Graph"),
        ("novel", "direction", "All roles"),
    ]
    label(22, 139, "Image only", 16, SLATE, 700)
    for j, (_, _, title) in enumerate(cols):
        label(262 + 194 * j, 139, title, 16, SLATE, 700)
    label(22, 330, "Target-assisted role changes", 16, SLATE, 700)
    for cap, arm, y, color in [
        ("Separate", "separate", 154, BLUE),
        ("Shuffled labels", "shuffled", 191, SLATE),
        ("Coupled", "coupled", 228, TEAL),
        ("Coupled, scoring off", "off", 265, BLUE),
        ("Correct role", "correct", 345, RUST),
        ("Another wrong role", "wrong", 382, SLATE),
    ]:
        label(22, y + 15, cap, 17)
        for j, (scope, k, _) in enumerate(cols):
            x = 262 + 194 * j
            row = scores[scope, arm]
            v = int(row[k])
            for length, c in ((135, "#e6edef"), (135 * v / int(row["n"]), color)):
                s.append(
                    f'<rect x="{x}" y="{y}" width="{length:.2f}" height="18" fill="{c}"/>'
                )
            label(x + 144, y + 15, v, 17, color, 700)
    label(
        22,
        444,
        "Both interventions change the same misclassified target edges, keeping each edge’s confidence values fixed.",
        15,
        SLATE,
    )
    label(
        22,
        469,
        "All roles requires a common signed sewing order with the correct operation and donor on every seam.",
        15,
        SLATE,
    )
    return "\n".join(s + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "edge_roles.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
