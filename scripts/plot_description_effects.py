"""Build a paired comparison using only aggregate counts."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL


def figure():
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="595" viewBox="0 0 1060 595" role="img" aria-labelledby="title desc">',
        '<title id="title">Where do description gains come from?</title>',
        '<desc id="desc">The table separates changes of the fitted model from changes of description input. Lower rows compare feasible sets at fixed scores.</desc>',
        '<rect width="1060" height="595" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, v, size=16, c=INK, b=False, anchor="start"):
        s.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{700 if b else 400}" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    def end(x, y, v, c=INK, b=False):
        label(x, y, v, 16, c, b, "end")

    def bar(x, y, width, height, c):
        s.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{c}"/>'
        )

    def rule(y):
        bar(25, y, 1008, 1, "#D5E0E6")

    label(25, 38, "Where do the extra graph matches come from?", 24, INK, True)
    label(
        25,
        69,
        "The same image is used in each column. Silent and Caption share all weights. Only the description changes.",
        16,
        SLATE,
    )
    label(25, 109, "Described targets", 16, INK, True)
    for x, t in [
        (374, "Images"),
        (490, "Joint"),
        (598, "Silent"),
        (717, "Caption"),
        (875, "Added"),
        (1016, "Lost"),
    ]:
        end(x, 109, t, INK, True)
    rule(120)
    for i, (tag, title) in enumerate(
        [
            ("familiar_text", "Familiar contour"),
            ("boundary_text", "New contour, familiar graph"),
            ("novel_text", "New graph"),
            ("all_text", "All described"),
        ]
    ):
        y = 148 + 36 * i
        label(25, y, title, 16, INK, i == 3)
        v = [
            one("silent_scores", support=tag, method=k)
            for k in ("joint", "silent", "caption")
        ]
        p = one(
            "silent_changes",
            support=tag,
            method="caption",
            control="silent",
            metric="incidence",
        )
        assert v[2]["incidence"] - v[1]["incidence"] == p["gain"] - p["loss"]
        end(374, y, p["n"], INK, i == 3)
        for x, z in zip((490, 598, 717), v, strict=True):
            end(x, y, z["incidence"], INK, i == 3)
        for x, k, c in [(875, "gain", TEAL), (1016, "loss", RUST)]:
            bar(x - 124, y - 12, p[k] * 2, 12, c)
            end(x, y, p[k], c, True)
    rule(269)
    label(
        25,
        300,
        "Added and lost count transitions from Silent to Caption. The remaining 163 inputs have no description.",
        15,
        SLATE,
    )
    label(25, 345, "Combining both models on all 500 images", 21, INK, True)
    label(
        25,
        374,
        "Restricted and Open use the same scores. Only Open can choose options outside the two predicted plans.",
        16,
        SLATE,
    )
    label(25, 412, "Policy", 16, INK, True)
    for x, t in [
        (582, "Graph matches"),
        (804, "New contour, old graph"),
        (1016, "New graph"),
    ]:
        end(x, 412, t, INK, True)
    rule(424)
    for i, (k, t) in enumerate(
        [
            ("restricted", "Restricted to both plans"),
            ("open", "Open to all training options"),
            ("silentopen", "Open with text removed"),
        ]
    ):
        y = 451 + 36 * i
        label(25, y, t, 16, INK, i == 1)
        for x, tag in [(582, "all"), (804, "boundary"), (1016, "novel")]:
            z = one("menus_scores", method=k, support=tag)
            end(x, y, f"{z['incidence']} / {z['n']}", INK, i == 1)
    rule(541)
    label(
        25,
        570,
        "A correct graph preserves all panel connections and stitch multiplicities. Coordinates are assessed separately.",
        15,
        SLATE,
    )
    return "\n".join([*s, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/description_effects.svg").write_bytes(figure().encode("utf8"))
