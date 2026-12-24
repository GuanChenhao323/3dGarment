"""Render the two distinct denominators of the development closure study."""

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "closure_transfer.svg"
INK = "#143346"
GREY = "#506877"
LIGHT = "#D3DEE1"
TEAL = "#007471"
RUST = "#B24424"


def read(name):
    with (ROOT / "reports" / f"{name}.csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def render():
    a = {r["arm"]: r for r in read("novel_drawings") if r["group"] == "all"}
    b = {
        r["family"]: r
        for r in read("image_closure_families")
        if r["group"] == "all" and r["metric"] == "excluded"
    }
    c = next(
        r
        for r in read("image_closure_pairs")
        if r["group"] == "all" and r["metric"] == "excluded" and r["control"] == "equal"
    )
    n = int(a["first"]["n"])
    total = sum(int(r["seams"]) for r in b.values())
    b["all"] = {**c, "seams": total}
    compatible = int(
        next(
            r
            for r in read("image_closure")
            if r["group"] == "all" and r["arm"] == "predicted"
        )["eligible"]
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="454" viewBox="0 0 1500 454" role="img" aria-labelledby="title desc">',
        '<title id="title">What survives from the plan to the drawing?</title>',
        '<desc id="desc">Supplied degrees improve graph recovery but yield no verified novel designs. In a separate image-only comparison, gathers benefit while ordinary and ease seams worsen.</desc>',
        '<rect width="1500" height="454" fill="white"/>',
    ]

    def label(x, y, s, size=24, color=INK, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(x, y, u, v, color=LIGHT, w=2):
        svg.append(
            f'<line x1="{x:g}" y1="{y:g}" x2="{u:g}" y2="{v:g}" stroke="{color}" stroke-width="{w}"/>'
        )

    def bar(x, y, w, h, color):
        svg.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{color}"/>'
        )

    line(717, 14, 717, 438)
    label(10, 35, "A    From graph to verified garment", 31, INK, 700)
    label(10, 75, f"{n} new panel graphs   /   designs passing each check", 24, GREY)
    for x, name, color in [
        (12, "Image only", GREY),
        (271, "Image + true degree histogram", TEAL),
    ]:
        bar(x, 105, 25, 15, color)
        label(x + 37, 122, name, 24, color, 700)
    for j in (0, 10, 20, 30, 40):
        x = 238 + 9.5 * j
        line(x, 150, x, 400)
        label(x, 434, j, 22, GREY, 400, "middle")
    for i, (metric, name) in enumerate(
        [
            ("incidence", "Panel graph"),
            ("oriented", "Signed order"),
            ("signed", "Geometric match"),
            ("signed_verified", "Verified"),
        ]
    ):
        y = 178 + i * 64
        label(10, y + 8, name, 24, INK, 700 if i == 3 else 400)
        for arm, dy, color in (("first", -13, GREY), ("profile", 13, TEAL)):
            v = int(a[arm][metric])
            if v:
                bar(238, y + dy - 7, 9.5 * v, 14, color)
            label(248 + 9.5 * v, y + dy + 8, v, 22, color, 700)
    label(746, 35, "B    Fewer exclusions than equality", 31, INK, 700)
    label(
        746,
        75,
        f"Image only   /   {total:,} seams on {compatible} compatible orders",
        24,
        GREY,
    )
    label(746, 122, "Reference", 23, GREY, 700)
    label(1476, 122, "Range", 23, GREY, 700, "end")

    def xpos(z):
        return 1010 + z * 0.91

    for tick in (-100, 0, 100, 200, 300):
        x = xpos(tick)
        line(x, 150, x, 400, GREY if tick == 0 else LIGHT, 2)
        label(x, 434, str(tick).replace("-", "−"), 22, GREY, 400, "middle")
    for i, (family, name) in enumerate(
        [
            ("seam_equal", "Plain"),
            ("ease", "Ease"),
            ("gather", "Gather"),
            ("all", "All"),
        ]
    ):
        y = 178 + i * 64
        lo, hi = [int(b[family][k]) for k in ("low", "high")]
        color = TEAL if lo > 0 else RUST
        label(746, y + 8, name, 25, INK, 700 if i == 3 else 400)
        line(
            xpos(0),
            y,
            xpos(lo if lo > 0 else hi),
            y,
            "#B6DCD7" if lo > 0 else "#F1C7B5",
            13,
        )
        line(xpos(lo), y, xpos(hi), y, color, 13)
        for end in (lo, hi):
            line(xpos(end), y - 13, xpos(end), y + 13, color, 4)
        label(1476, y + 8, f"{lo} to {hi}".replace("-", "−"), 23, color, 700, "end")
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf8", newline="\n")
