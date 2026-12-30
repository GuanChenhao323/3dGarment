"""Illustrate the difference between cyclic numbering and free-edge counts."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from plot_projection_outcomes import BROWN, INK, MUTED, SKY, TEAL, read

OUTPUT = Path(__file__).resolve().parents[1] / "paper/cyclic_origin.svg"


def render():
    rows = {r["arm"]: r for r in read("origin_chords")}
    assert all((r["n"], r["ports"]) == (139, 7444) for r in rows.values())
    assert (
        rows["counts"]["mean_um"]
        == next(r for r in read("gap_edit") if r["arm"] == "both")["mean_um"]
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="566" viewBox="0 0 1440 566" role="img" aria-labelledby="title desc">',
        '<title id="title">Cyclic origins and subdivision of the free boundary</title>',
        '<desc id="desc">One panel drawn twice with a different first vertex. The chart compares mean chord prediction errors under reference-assisted interventions on training plans.</desc>',
        '<rect width="1440" height="566" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">',
    ]

    def label(x, y, t, size=21, c=INK, w=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def line(x, y, u, v, c, width):
        out.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    label(35, 45, "A   Where does the boundary start?", 28, INK, 700)
    label(35, 85, "Renumbering preserves the sewn edge.", 21, MUTED)
    for x, start in [(71, 0), (385, 2)]:
        pts = [(0, 0), (140, 0), (172, 91), (145, 172), (0, 172)]
        for i, (u, v) in enumerate(pts):
            a, b = pts[(i + 1) % 5]
            line(
                x + u,
                168 + v,
                x + a,
                168 + b,
                TEAL if i == 2 else SKY,
                10 if i == 2 else 4,
            )
        for i, (u, v) in enumerate(pts):
            a, b = [(-17, -14), (12, -14), (26, 6), (18, 29), (-15, 29)][i]
            color = BROWN if i == start else INK
            out.append(
                f'<circle cx="{x + u}" cy="{168 + v}" r="{10 if i == start else 6}" fill="{color}"/>'
            )
            label(x + u + a, 168 + v + b, (i - start) % 5, 23, color, 700, "middle")
        label(
            x + 75,
            421,
            f"Sewn edge {(2 - start) % 5} to {(3 - start) % 5}",
            21,
            TEAL,
            700,
            "middle",
        )
    line(642, 22, 642, 452, "#C6D5DB", 2)
    label(682, 45, "B   Error under each input sequence", 28, INK, 700)
    label(682, 85, "Mean distance to the target chord vector, in mm", 21, MUTED)
    arm = [
        ("original", "Generated"),
        ("counts", "Target counts"),
        ("origin", "Target origins"),
        ("both", "Both changes"),
        ("teacher", "Annotated"),
    ]
    for i in range(31, 35):
        x = 908 + 124 * (i - 31)
        label(x, 135, i, 20, MUTED, 400, "middle")
        line(x, 155, x, 439, "#CBD8DE", 2)
    for j, (k, t) in enumerate(arm):
        y = 185 + 56 * j
        val = rows[k]["mean_um"] / 1000
        assert 31 <= val <= 34
        label(682, y + 7, t, 21, INK, 600)
        x = 908 + 124 * (val - 31)
        out.append(
            f'<circle cx="{x}" cy="{y}" r="10" fill="{TEAL if j >= 2 else BROWN}"/>'
        )
        label(1410, y + 7, f"{val:.3f}", 21, INK, 600, "end")
    rect(29, 474, 1382, 66, "#EDF5F5")
    label(
        51,
        515,
        "139 training designs and 7,444 sewn edges. These comparisons use target information unavailable at inference.",
        22,
        INK,
        500,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    result = render()
    if p.parse_args().check:
        if OUTPUT.read_text(encoding="utf8") != result:
            raise SystemExit("Stale figure")
    else:
        OUTPUT.write_text(result, encoding="utf8", newline="\n")
