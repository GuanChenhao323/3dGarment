"""Draw paired graph changes under conditional prediction and score-family exchange."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL


def figure():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="418" viewBox="0 0 1050 418" role="img" aria-labelledby="title desc">',
        '<title id="title">Which panel graphs changed when predicting degree first?</title>',
        '<desc id="desc">The upper row shows gains and losses relative to Flat. The lower row tests whether changing either score family alone reproduced the change.</desc>',
        '<rect width="1050" height="418" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def text(x, y, s, size=16, c=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, c):
        if w:
            svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(
        20,
        34,
        "Graph matches gained and lost with degree-first prediction",
        23,
        INK,
        True,
    )
    text(20, 68, "Compared with Flat", 17, INK, True)
    text(552, 68, "Losses", 16, RUST, True, "end")
    text(608, 68, "Gains", 16, TEAL, True)
    text(963, 68, "Net", 16, SLATE, True, "middle")

    def pair(y, loss, gain, scale):
        rect(580 - scale * loss, y - 15, scale * loss, 18, RUST)
        rect(580, y - 15, scale * gain, 18, TEAL)
        text(571 - scale * loss, y, loss, 16, RUST, True, "end")
        text(589 + scale * gain, y, gain, 16, TEAL, True)
        text(963, y, f"{gain - loss:+d}".replace("-", "−"), 16, INK, True, "middle")

    totals = {}
    for j, (tag, label) in enumerate(
        (("all", "All 500 images"), ("novel", "42 with unseen graphs"))
    ):
        y = 103 + j * 34
        text(20, y, label)
        z = one(
            "panel_tree_pairs",
            support=tag,
            method="degree",
            control="flat",
            metric="incidence",
        )
        totals[tag] = z
        pair(y, z["loss"], z["gain"], 11)
    rect(579, 79, 2, 68, "#91A4B1")
    rect(20, 163, 1006, 1, "#D0DEE6")
    text(20, 195, "Which score change reproduced the flip?", 19, INK, True)
    text(20, 221, "All changed images", 15, SLATE)
    text(410, 221, "Lost", 15, RUST, True, "middle")
    text(559, 221, "Gained", 15, TEAL, True, "middle")
    text(824, 221, "Of the gains on unseen graphs", 15, TEAL, True, "middle")

    def get(tag, k):
        r = one("panel_exchange_flips", support=tag, change=k)
        assert (
            sum(r[f] for f in ("panels", "links", "both", "neither"))
            == r["n"]
            == totals[tag][k]
        )
        return r

    a, b, c = get("all", "loss"), get("all", "gain"), get("novel", "gain")
    assert totals["novel"]["loss"] == 0
    for j, (key, label) in enumerate(
        (
            ("panels", "Panel scores alone"),
            ("links", "Link scores alone"),
            ("both", "Either replacement alone"),
            ("neither", "Both replacements required"),
        )
    ):
        y = 253 + j * 32
        text(20, y, label)
        for x, n, color in (
            (410, a[key], RUST),
            (559, b[key], TEAL),
            (824, c[key], TEAL),
        ):
            text(x, y, n, 17, color, True, "middle")
    text(
        20,
        391,
        "Each row describes a separate set of images. The 42 unseen designs are included in the full development set.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/panel_hierarchy.svg").write_bytes(figure().encode("utf8"))
