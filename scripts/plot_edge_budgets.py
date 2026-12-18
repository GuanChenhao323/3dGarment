"""Show graph decisions alongside the separate controlled swap diagnosis."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL


def figure():
    z = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="568" viewBox="0 0 1040 568" role="img" aria-labelledby="title desc">',
        '<title id="title">Selecting plans and distinguishing partners</title>',
        '<desc id="desc">The same number of graphs are recovered with or without a length term. The bottom panel uses supplied alternatives for a separate controlled test.</desc>',
        '<rect width="1040" height="568" fill="white"/><g font-family="Arial, sans-serif">',
    ]

    def label(x, y, t, c=INK, s=16, b=False, align="start"):
        z.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{s}" font-weight="{700 if b else 400}" text-anchor="{align}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c):
        z.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(24, 34, "Does predicting lengths help select a stitch graph?", INK, 24, True)
    label(
        24,
        62,
        "500 images    /    Four feasible plans per design    /    Correct panel multigraphs",
        SLATE,
    )
    a = one("budget_scores", method="joint", support="all")
    u = one("budget_scores", method="union", support="all")
    r = one("budget_pairs", control="joint", metric="incidence", support="all")
    v = [a["incidence"], u["incidence"] - a["incidence"], a["n"] - u["incidence"]]
    x = 24
    for t, c in zip(v, (TEAL, BLUE, SLATE), strict=True):
        w = 992 * t / a["n"]
        rect(x, 81, w, 36, c)
        label(x + w / 2, 105, t, "white", 18, True, "middle")
        x += w
    for i, (t, c) in enumerate(
        zip(
            ("First choice correct", "Correct alternative available", "All four miss"),
            (TEAL, BLUE, SLATE),
            strict=True,
        )
    ):
        x = [24, 355, 796][i]
        rect(x, 136, 14, 14, c)
        label(x + 24, 149, t)
    label(24, 192, f"Declared changed {r['changed']} choices", INK, 18, True)
    label(365, 192, f"{r['gain']} gained", TEAL, 17, True)
    label(516, 192, f"{r['loss']} lost", RUST, 17, True)
    label(
        671,
        192,
        f"{r['changed'] - r['gain'] - r['loss']} unchanged verdicts",
        SLATE,
        17,
        True,
    )
    rect(24, 217, 992, 1, "#CDDADF")
    label(24, 254, "Can a request distinguish two possible partners?", INK, 22, True)
    label(
        24,
        282,
        "Controlled swaps on matched panel masks. Each design contributes its average win rate minus loss rate.",
        SLATE,
    )
    for j, (group, title) in enumerate(
        (("plain", "Two equal seams"), ("directed", "Includes ease or gather"))
    ):
        x = 222 + 405 * j
        n = one("edge_request_scores", group=group, feature="image", method="equal")[
            "designs"
        ]
        label(x, 321, f"{title}  ({n} designs)", INK, 16, True)
        for k, (method, t, c) in enumerate(
            (
                ("equal", "Assume equality", SLATE),
                ("measured", "Measured labels", BLUE),
                ("declared", "Program labels", TEAL),
                ("request", "True requests", RUST),
            )
        ):
            y = 351 + 39 * k
            if not j:
                label(24, y + 4, t, INK, 16, k == 2)
            score = (
                one("edge_request_scores", group=group, feature="image", method=method)[
                    "design_ppm"
                ]
                / 1e6
            )
            rect(x, y - 12, 294, 20, "#ECF1F4")
            rect(x, y - 12, 294 * score, 20, c)
            label(x + 314, y + 4, f"{score:.3f}", c, 16, True)
    rect(24, 500, 992, 1, "#CDDADF")
    label(
        24,
        527,
        "Lower panel uses image estimates and supplied pairing alternatives. Each bar starts at zero and the track ends at one.",
        SLATE,
        15,
    )
    label(
        24,
        550,
        "The last row uses reference instructions. Designs can contribute to both groups. Ties count as zero.",
        SLATE,
        15,
    )
    return "\n".join(z + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/edge_budgets.svg").write_bytes(figure().encode("utf8"))
