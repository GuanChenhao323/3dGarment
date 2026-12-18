"""Plot blind diagnostic readouts separately from the reference-driven upper bounds."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL


def figure():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="622" viewBox="0 0 1080 622" role="img" aria-labelledby="title desc">',
        '<title id="title">Finding and supplying a missing count</title>',
        '<desc id="desc">Top rows show the results of guessing a single missing regional count. Lower rows show privileged graph checks using target counts.</desc>',
        '<rect width="1080" height="622" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, c=INK, s=16, b=False, a="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{s}" fill="{c}" font-weight="{700 if b else 400}" text-anchor="{a}">{escape(str(t))}</text>'
        )

    def end(x, y, t, c=INK, b=False):
        label(x, y, t, c, 16, b, "end")

    def rect(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def rule(y):
        rect(24, y, 1032, 1, "#CAD8E0")

    label(24, 36, "Can the inputs identify one missing count?", INK, 24, True)
    label(
        24,
        65,
        "18 described designs with unseen graphs, all missed by five predictors. Each probe can nominate one value.",
        SLATE,
    )
    label(24, 103, "Input", INK, 16, True)
    for x, t in [
        (672, "Correct"),
        (808, "Incorrect"),
        (928, "Abstain"),
        (1052, "Of 57 gaps"),
    ]:
        end(x, 103, t, INK, True)
    rule(116)
    for i, (key, name) in enumerate(
        [
            ("prior", "Training frequency"),
            ("image", "Image"),
            ("text", "Description"),
            ("both", "Image + description"),
            ("rotate", "Rotated inputs"),
        ]
    ):
        r = one("cues_probes", support="miss", method=key)
        y = 143 + i * 33
        label(24, y, name, INK, 16, key == "both")
        x = 226
        for field, c, p in [
            ("correct", TEAL, 672),
            ("wrong", RUST, 808),
            ("abstain", "#D8E1E6", 928),
        ]:
            val = r[field]
            rect(x, y - 14, val * 19, 15, c)
            x += val * 19
            end(p, y, val, SLATE if field == "abstain" else c, key == "both")
        assert x == 568
        end(1052, y, r["hits"], INK, key == "both")
    rule(290)
    label(
        24,
        317,
        "The last column counts correct predictions across all 57 missing values before the single choice.",
        SLATE,
        15,
    )
    label(24, 366, "What if the answer is supplied?", INK, 23, True)
    label(
        24,
        395,
        "Correct panel graphs after reoptimization. Every column except Original uses target information.",
        SLATE,
    )
    label(24, 437, "Target designs", INK, 16, True)
    for x, t in [
        (426, "Original"),
        (579, "Any one"),
        (738, "8 panel"),
        (893, "24 seam"),
        (1052, "All 32"),
    ]:
        end(x, 437, t, INK, True)
    rule(450)
    for i, (tag, title) in enumerate(
        [
            ("miss", "Selected misses"),
            ("novel", "Unseen graphs"),
            ("all", "All designs"),
        ]
    ):
        y = 479 + 35 * i
        r = one("known_union", support=tag)
        label(24, y, title, INK, 16, i == 0)
        for x, key in [
            (426, "original"),
            (579, "one"),
            (738, "panels"),
            (893, "seams"),
            (1052, "all"),
        ]:
            v = (
                r[key]
                if key in ("one", "original")
                else one("known_sets", support=tag, method=key)["incidence"]
            )
            end(x, y, f"{v} / {r['n']}", BLUE if key == "one" else INK, i == 0)
    rule(565)
    label(
        24,
        596,
        "Any one allows the original plan or the best single question per design. Other columns use fixed question sets.",
        SLATE,
        15,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/design_cues.svg").write_bytes(figure().encode("utf8"))
