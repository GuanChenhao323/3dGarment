"""Build the support and execution figure from public contact tables."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from plot_projection_outcomes import BROWN, INK, MUTED, SKY, TEAL, read

OUTPUT = Path(__file__).resolve().parents[1] / "paper/contact_support.svg"


def render():
    t = {r["arm"]: r for r in read("connectivity_joint") if r["group"] == "novel"}
    a = {r["group"]: r for r in read("connectivity_geometry") if r["arm"] == "aa"}
    keys = ("external_new", "self_new", "multiple_new")
    s = t["training"]
    assert [a[k]["n"] for k in keys] == [
        s["n"] - s["external"],
        s["external"] - s["self_contacts"],
        s["self_contacts"] - s["incidence"],
    ]
    assert sum(a[k]["joint"] for k in keys) == a["novel"]["joint"] == 1
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="660" viewBox="0 0 1400 660" role="img" aria-labelledby="title desc">',
        '<title id="title">What makes a sewing graph unfamiliar?</title>',
        '<desc id="desc">A schematic distinguishes new connections, self stitches and multiplicities. The only joint pass comes from a new arrangement of self stitches.</desc>',
        '<rect width="1400" height="660" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">',
    ]

    def label(x, y, value, size=22, color=INK, weight=400, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{align}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    def path(d, c=INK, w=4):
        out.append(
            f'<path d="{d}" stroke="{c}" stroke-width="{w}" stroke-linecap="round" fill="none"/>'
        )

    def graph(x, y, j):
        path(f"M{x} {y} l46 -29 l46 29")
        if j == 0:
            path(f"M{x} {y} h92", BROWN, 5)
        if j == 1:
            path(f"M{x + 46} {y - 29} c-47 -43 47 -43 0 0", BROWN, 5)
        if j == 2:
            path(f"M{x} {y} q38 3 46 -29", BROWN, 5)
        for dx, dy in ((0, 0), (46, -29), (92, 0)):
            out.append(f'<circle cx="{x + dx}" cy="{y + dy}" r="8" fill="{INK}"/>')

    label(34, 54, "Which sewing connections were absent from training?", 36, INK, 700)
    label(
        35,
        96,
        f"{s['n']} development designs with unfamiliar stitch multigraphs, grouped by the first difference from 10,000 training patterns.",
        22,
        MUTED,
    )
    path("M35 124 H1365", INK, 2)
    label(35, 172, "First difference", 23, INK, 700)
    cols = [
        ("n", "Designs"),
        ("incidence", "Graph"),
        ("exact", "Contour"),
        ("self_pass", "Own rules"),
        ("verified", "Verified"),
        ("joint", "Joint"),
    ]
    for i, (_, heading) in enumerate(cols):
        label(590 + 140 * i, 172, heading, 22, INK, 700, "middle")
    for j, (k, caption) in enumerate(
        zip(
            keys,
            (
                "External panel connections",
                "Panels with self stitches",
                "Seam multiplicity",
            ),
            strict=True,
        )
    ):
        y = 249 + j * 111
        path(f"M35 {y - 55} H1365", "#BDCDD5", 1)
        graph(53, y + 20, j)
        label(178, y + 7, caption, 23, INK, 600)
        for i, (m, _) in enumerate(cols):
            x = 590 + 140 * i
            q = a[k][m]
            c = TEAL if i == 5 and q else INK if q else MUTED
            if i > 0:
                path(f"M{x - 46} {y + 27} h92", "#E2E9ED", 5)
                if q:
                    path(
                        f"M{x - 46} {y + 27} h{92 * q / a[k]['n']:.2f}",
                        TEAL if i == 5 else SKY,
                        5,
                    )
            label(x, y + 5, q, 28, c, 700 if i in (0, 5) else 400, "middle")
    path("M35 527 H1365", INK, 2)
    label(35, 568, "Schematic examples", 20, BROWN, 700)
    label(
        259,
        568,
        "Dots represent panels. Brown lines illustrate a change to the sewing graph.",
        20,
        MUTED,
    )
    label(
        35,
        605,
        "Counts use the AA policy. Bars show fractions within each group. The checks are separate and can overlap.",
        20,
        MUTED,
    )
    label(
        35,
        636,
        "Contour checks the discrete boundary. Own rules checks the model’s instructions. Verification uses the target design.",
        20,
        MUTED,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    value = render()
    if parser.parse_args().check:
        if OUTPUT.read_text(encoding="utf8") != value:
            raise SystemExit("Stale figure")
    else:
        OUTPUT.write_text(value, encoding="utf8", newline="\n")
