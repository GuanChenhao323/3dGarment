"""Explain sewn-order transfer and show where geometric assignments break."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from plot_projection_outcomes import BROWN, INK, MUTED, SKY, TEAL, read

OUTPUT = Path(__file__).resolve().parents[1] / "paper/sewn_order_transfer.svg"


def render():
    rows = {r["boundary"]: r for r in read("boundary_strata") if r["group"] == "signed"}
    train = next(r for r in read("chord_support") if r["group"] == "sewn")
    assert sum(r["n"] for r in rows.values()) == 336
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="648" viewBox="0 0 1440 648" role="img" aria-labelledby="title desc">',
        '<title id="title">Supervising a sewn edge after a change in boundary subdivision</title>',
        '<desc id="desc">Two schematic panels have different numbers of free edges. The colored sewing edges remain in order. The count bars show geometric transfer and two kinds of failure.</desc>',
        '<rect width="1440" height="648" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">',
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

    label(35, 46, "A   A change of subdivision", 28, INK, 700)
    label(35, 87, "Illustrative panels with the same two sewn edges", 20, MUTED)
    for left, delta, name in (
        (75, False, "Training target"),
        (400, True, "Generated plan"),
    ):
        pts = [(0, 0), (154, 0), (190, 70), (168, 206), (0, 206)]
        if delta:
            pts = [(0, 0), (76, -14), (161, 3), (190, 76), (168, 206), (0, 206)]
        pts = [(left + x, 184 + y) for x, y in pts]
        coords = " ".join(f"{x},{y}" for x, y in pts)
        out.append(
            f'<polygon points="{coords}" fill="#F0F5F7" stroke="{MUTED}" stroke-width="3"/>'
        )
        for i, col in ((-3, TEAL), (-1, SKY)):
            a, b = pts[i], pts[i + 1]
            line(*a, *b, col, 9)
            label(
                (a[0] + b[0]) / 2 + (32 if i == -3 else -28),
                (a[1] + b[1]) / 2 + 6,
                "s2" if i == -3 else "s1",
                22,
                col,
                700,
                "middle",
            )
        for x, y in pts:
            out.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{INK}"/>')
        label(left + 89, 439, name, 22, INK, 600, "middle")
        label(left + 89, 286, f"{len(pts)} edges", 19, MUTED, 500, "middle")
    label(476, 139, "Extra free vertex", 18, BROWN, 600, "middle")
    line(476, 147, 476, 162, BROWN, 2)
    line(301, 290, 352, 290, MUTED, 3)
    line(339, 279, 352, 290, MUTED, 3)
    line(339, 301, 352, 290, MUTED, 3)
    rect(35, 483, 615, 117, "#EAF4F2")
    label(55, 521, "Training images with changed subdivisions", 20, TEAL, 700)
    label(
        55,
        565,
        f"{train['whole']} of {train['n']} had unique targets on every panel.",
        21,
        INK,
    )
    rect(685, 30, 2, 570, "#DDE6EC")
    label(725, 46, "B   Where geometric transfer fails", 28, INK, 700)
    label(725, 87, "336 development images with the correct sewing order", 20, MUTED)
    palette = (TEAL, BROWN, SKY)
    for x, c, t in zip(
        (725, 942, 1185),
        palette,
        ("Transferred", "Panel failure", "Edge failure"),
        strict=True,
    ):
        rect(x, 131, 19, 19, c)
        label(x + 29, 148, t, 19, INK, 500)
    for i, (k, title) in enumerate(
        (("exact", "Complete boundary"), ("sewn", "Only sewn order"))
    ):
        r = rows[k]
        y = 221 + i * 150
        vals = [r[a] for a in ("a", "panel_block", "edge_block")]
        assert sum(vals) == r["n"]
        label(725, y, title, 22, INK, 600)
        label(1380, y, f"{r['n']} designs", 20, MUTED, 400, "end")
        left = 725
        for v, color in zip(vals, palette, strict=True):
            width = 655 * v / r["n"]
            rect(left, y + 20, width, 58, color)
            if width >= 35:
                label(left + width / 2, y + 57, v, 23, "white", 700, "middle")
            else:
                label(left + width / 2, y + 106, v, 21, SKY, 700, "middle")
                line(left + width / 2, y + 70, left + width / 2, y + 86, SKY, 2)
            left += width
    n = rows["exact"]
    label(
        725,
        529,
        f"{n['panel_block']} of {n['n'] - n['a']} misses with a complete boundary",
        22,
        INK,
        600,
    )
    label(725, 566, "already failed at the panel assignment.", 22, INK, 600)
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
