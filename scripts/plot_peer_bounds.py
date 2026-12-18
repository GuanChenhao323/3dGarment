"""Draw the ceiling on fixed instruction lookup for two nested cohorts."""

from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    data = {
        (r["support"], r["level"]): r
        for r in read("peer_key_refinement")
        if r["key"] == "layout"
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="472" viewBox="0 0 1100 472" role="img" aria-labelledby="title desc">',
        '<title id="title">Instruction recovery on repeated generated structures</title>',
        '<desc id="desc">The model exceeds a fixed structural lookup ceiling for type and side on 110 complete drawings. The advantage disappears with amounts or when restricting to the 69 verified drawings.</desc>',
        '<rect width="1100" height="472" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, s, size=16, fill=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{fill}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    text(
        22,
        32,
        "Can one instruction set serve every design with the same structure?",
        24,
        INK,
        True,
    )
    text(
        22,
        60,
        "Each count requires all seams of a drawing to agree with the reference.",
        17,
        SLATE,
    )
    for j, (tag, title) in enumerate(
        (
            ("repeat", "110 complete matches"),
            ("verified", "69 also verified with emitted rules"),
        )
    ):
        x = 22 + 540 * j
        text(x, 108, title, 19, INK, True)
        text(x, 139, "Fields required", 15, SLATE)
        for dx, s in (
            (225, "Trained"),
            (318, "Ceiling"),
            (411, "Emitted"),
            (498, "Gap"),
        ):
            text(x + dx, 139, s, 15, SLATE, True, "end")
        for i, (k, label) in enumerate(
            (("kind", "Type"), ("side", "+ Donor"), ("correct", "+ Amount"))
        ):
            r = data[tag, k]
            y = 178 + i * 64
            rect(x, y - 25, 510, 51, ("#EFF4F6" if i % 2 == 0 else "#F8FAFB"))
            text(x + 10, y + 7, label, 17)
            diff = int(r["emitted"]) - int(r["ceiling"])
            color = TEAL if diff > 0 else RUST if diff < 0 else SLATE
            for dx, key in ((225, "procedure"), (318, "ceiling"), (411, "emitted")):
                text(x + dx, y + 7, r[key], 19, INK, key == "emitted", "end")
            text(x + 498, y + 7, f"{diff:+d}" if diff else "0", 19, color, True, "end")
    rect(22, 354, 1050, 1, "#BDCDD2")
    text(
        22,
        385,
        "Trained uses a lookup fitted on training examples. Ceiling uses the evaluation answers to choose a fixed program",
        16,
        SLATE,
    )
    text(
        22,
        409,
        "per ordered structure and curve layout. Gap subtracts this ceiling from the model count.",
        16,
        SLATE,
    )
    text(
        22,
        445,
        "The right-hand subset depends on model success. Both subsets come from the same 500 development images.",
        16,
        INK,
        True,
    )
    return "\n".join([*svg, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/peer_bounds.svg").write_bytes(figure().encode())
