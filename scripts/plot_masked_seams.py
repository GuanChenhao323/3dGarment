"""Rebuild the masking diagnostic from two aggregate tables."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    d = {
        (r["drawing"], r["group"]): r
        for r in read("seam_context_roles")
        if r["method"] == "visible"
    }
    a = {(r["drawing"], r["level"]): r for r in read("seam_context_ceilings")}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="934" height="363" viewBox="0 0 934 363" role="img" aria-labelledby="title">',
        '<title id="title">Effects of withholding both target lengths from the operation classifier on 500 development designs</title>',
        '<rect width="934" height="363" fill="white"/>',
        '<g font-family="Arial,sans-serif">',
    ]

    def text(x, y, s, color=INK, size=14, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, col):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>')

    text(19, 30, "A    Role changes after masking", INK, 19, 700)
    text(492, 30, "B    All instructions correct", INK, 19, 700)
    text(19, 56, "Matched stitches by initial residual", SLATE)
    text(492, 56, "Designs out of 500, before execution", SLATE)
    rect(471, 14, 1, 331, "#DBE6EA")
    text(19, 91, "Raw seam", SLATE)
    text(260, 91, "Loss", RUST, 14, 700, "end")
    text(295, 91, "Gain", TEAL, 14, 700)
    text(435, 91, "Net", INK, 14, 700, "end")
    for i, arm in enumerate(("geometry", "program")):
        y = 117 + i * 102
        text(19, y, arm.title(), INK, 15, 700)
        rect(276, y + 8, 1, 58, "#8C9FAA")
        for j, tag in enumerate(("passing", "failing")):
            r = d[arm, tag]
            l, g = int(r["context_loss"]), int(r["context_gain"])
            z = y + 28 + j * 30
            text(19, z, f"{tag.title()} ({int(r['matched']):,})")
            rect(276 - l * 0.74, z - 11, l * 0.74, 12, RUST)
            rect(277, z - 11, g * 0.74, 12, TEAL)
            text(270 - l * 0.74, z, l, RUST, 14, 700, "end")
            text(283 + g * 0.74, z, g, TEAL, 14, 700)
            text(435, z, f"{g - l:+d}", INK, 14, 700, "end")
        x = 734 + i * 120
        text(x, 91, arm.title(), BLUE, 15, 700, "middle")
        for j, (k, name) in enumerate(
            (
                ("visible", "Visible"),
                ("context", "Context"),
                ("whole", "Select drawing*"),
                ("stitch", "Select stitch*"),
                ("lookup", "Lookup"),
                ("model", "Continued / emitted"),
            )
        ):
            z = 122 + 28 * j + (j // 2) * 13
            if i == 0:
                if j in (2, 4):
                    rect(492, z - 26, 420, 1, "#DBE6EA")
                text(492, z, name, BLUE if j in (2, 3) else INK)
            text(
                x,
                z,
                a[arm, "instruction"][k],
                BLUE if j in (2, 3) else INK,
                15,
                700,
                "middle",
            )
    text(19, 322, "Gain and loss compare Context with Visible.", SLATE)
    text(19, 343, "Passing means a raw reference residual within 3 mm.", SLATE)
    text(492, 322, "* Selection uses the reference to choose between", SLATE)
    text(492, 343, "   Visible and Context. These are diagnostic ceilings.", SLATE)
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "masked_seams.svg").write_bytes(figure().encode("utf8"))
