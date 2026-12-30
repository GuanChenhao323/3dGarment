"""Generate the fixed-address and early correction comparisons from released aggregates."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from plot_projection_outcomes import BROWN, INK, MUTED, SKY, TEAL, read

OUTPUT = Path(__file__).resolve().parents[1] / "paper/gather_timing.svg"


def render():
    t = {
        (r["drawing"], r["assignment"]): r
        for r in read("drawing_cross")
        if r["group"] == "all" and r["stage"] == "final"
    }
    q = {r["arm"]: r for r in read("early_gather_scores") if r["group"] == "changed"}
    assert len(t) == 9 and len(q) == 6 and {r["n"] for r in q.values()} == {23}
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="638" viewBox="0 0 1440 638" role="img" aria-labelledby="title desc">',
        '<title id="title">Drawing coordinates before and after gather correction</title>',
        '<desc id="desc">The left panel holds reference assignments fixed on 500 drawings. The right panel changes numerical gather instructions with reference assistance on 23 designs.</desc>',
        '<rect width="1440" height="638" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">',
    ]

    def label(x, y, v, size=21, c=INK, w=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(35, 45, "A   Changing the drawing", 28, INK, 700)
    label(35, 87, "Fixed-address passes after projection, out of 500", 20, MUTED)
    label(437, 150, "Assignment source", 21, INK, 600, "middle")
    names = [("free", "Free"), ("a", "Aligned"), ("m", "Mode")]
    for j, (_, v) in enumerate(names):
        label(277 + j * 158, 194, v, 21, MUTED, 500, "middle")
    label(35, 194, "Drawing", 21, MUTED, 500)
    for i, (k, name) in enumerate(names):
        y = 218 + i * 91
        label(35, y + 50, name, 23, INK, 600)
        for j, (v, _) in enumerate(names):
            n = t[k, v]["fixed"]
            x = 201 + j * 158
            rect(x, y, 152, 84, TEAL if i == j else "#E9F2F4")
            label(x + 76, y + 54, n, 33, "white" if i == j else INK, 700, "middle")
    label(35, 549, "Green cells use each drawing’s own assignment.", 19, MUTED)
    label(35, 588, "Each column keeps the same reference requests.", 19, MUTED)
    rect(710, 25, 2, 580, "#D3DEE3")
    label(748, 45, "B   Changing when the ratio is supplied", 27, INK, 700)
    label(748, 87, "23 reference-assisted cases on the same Coupled model", 20, MUTED)
    for i, (c, name) in enumerate(
        ((SKY, "Satisfies own requests"), (TEAL, "Joint pass"))
    ):
        rect(748 + 330 * i, 133, 17, 17, c)
        label(775 + 330 * i, 149, name, 20)
    for i, (k, name) in enumerate(
        (
            ("aa", "Original"),
            ("ca", "Draw only"),
            ("ac", "Project only"),
            ("cc", "Both"),
        )
    ):
        y = 227 + i * 74
        label(748, y + 8, name, 21, INK, 600)
        for j, (m, c) in enumerate((("self_pass", SKY), ("joint", TEAL))):
            n = q[k][m]
            rect(930, y - 18 + j * 27, 395, 18, "#E9EFF2")
            rect(930, y - 18 + j * 27, 395 * n / 23, 18, c)
            label(1375, y + j * 27, n, 21, INK, 700, "end")
    label(748, 549, "Both gained 11 joint passes over Project only.", 19, MUTED)
    label(
        748,
        588,
        "One additional cut failed, missing the safety criterion.",
        19,
        BROWN,
        600,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    content = render()
    if p.parse_args().check:
        if OUTPUT.read_text(encoding="utf8") != content:
            raise SystemExit("Changed plot")
    else:
        OUTPUT.write_text(content, encoding="utf8", newline="\n")
