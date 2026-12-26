"""Draw the matched placement contrasts directly from published paired outcomes."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "paper" / "height_routing.svg"
TITLES = {
    "reverse": "Reversed windows",
    "mean": "Window mean",
    "regional": "Regional model",
}
INK = "#162e42"
BOLD = "#006c68"
INK2 = "#914400"
MUTED = "#495d6c"


def plot():
    with (ROOT / "reports/height_pairs.csv").open(encoding="ascii") as f:
        data = {
            (r["control"], r["metric"]): r
            for r in csv.DictReader(f)
            if r["group"] == "all"
        }
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 956 362" width="956" height="362" role="img" aria-labelledby="title descr">',
        '<title id="title">Effect of assigning image windows by panel and seam height</title>',
        '<desc id="descr">Differences in success rates against three controls. The 95% intervals are above zero for signed order compared with reverse and mean routing. Every interval for complete commands includes zero.</desc>',
        '<rect width="956" height="362" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, s, color=INK, size=16, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
        )

    def line(x, y, a, b, c, w=1):
        out.append(
            f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{c}" stroke-width="{w}"/>'
        )

    label(
        20, 29, "Effect of matching image windows to sewing height", size=23, weight=700
    )
    label(
        20, 55, "Height minus each control, percentage points across 500 images", MUTED
    )
    label(20, 99, "Compared with", MUTED, 15, 600)
    for i, name in enumerate(TITLES.values()):
        y = 152 + i * 64
        label(20, y + 5, name, INK, 16, 600)
        label(
            20, y + 24, "Same architecture" if i < 2 else "No extra branch", MUTED, 13
        )
    for j, (metric, title, colour) in enumerate(
        (
            ("oriented", "Signed sewing order", BOLD),
            ("named", "Complete command set", INK2),
        )
    ):
        start = 204 + j * 380
        label(start, 99, title, colour, 18, 700)

        def x(value, origin=start):
            return round(origin + (value + 2) * 24, 2)

        for v in (-2, 0, 2, 4, 6, 8):
            colour_axis = MUTED if v == 0 else "#dce3e6"
            line(x(v), 130, x(v), 303, colour_axis, 1.5 if v == 0 else 1)
            label(x(v), 122, f"{v:+}" if v else "0", MUTED, 14, 400, "middle")
        for i, k in enumerate(TITLES):
            r = data[k, metric]
            y = 152 + i * 64
            d, lo, hi = [int(r[t]) / 1e4 for t in ("delta", "lo", "hi")]
            assert -2 <= lo <= d <= hi <= 9 and int(r["groups"]) == 325
            line(x(lo), y, x(hi), y, colour, 2.5)
            for u in (lo, hi):
                line(x(u), y - 6, x(u), y + 6, colour, 2)
            out.append(f'<circle cx="{x(d)}" cy="{y}" r="5.5" fill="{colour}"/>')
            label(start + 296, y + 6, f"{d:+.1f}", colour, 17, 700, "middle")
            label(
                start + 296,
                y + 24,
                f"{r['gain']} / {r['loss']}",
                MUTED,
                13,
                400,
                "middle",
            )
    line(20, 317, 930, 317, "#dce3e6")
    label(
        20,
        343,
        "Bars show 95% intervals across 325 reference contour groups. Counts below each estimate show gains / losses.",
        MUTED,
        15,
    )
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    TARGET.write_text(plot(), encoding="utf-8")
