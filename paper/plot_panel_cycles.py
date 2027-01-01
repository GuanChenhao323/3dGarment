"""Rebuild the role and amount comparison from aggregate development counts."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT.parent / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def figure():
    tests = {
        (r["control"], r["metric"]): r
        for r in rows("panel_cycles_pairs")
        if r["group"] == "all" and r["arm"] == "counts" and r["version"] == "physical"
    }
    scores = {
        r["mode"]: int(r["full"])
        for r in rows("cycle_retrieval_scores")
        if r["group"] == "all" and r["arm"] == "counts"
    }
    eligible = next(
        int(r["directed"])
        for r in rows("cycle_amount_support")
        if r["group"] == "all" and r["arm"] == "counts"
    )
    ink = "#163246"
    teal = "#006D64"
    gold = "#AD511B"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 410" role="img" aria-labelledby="title desc">',
        '<title id="title">Changes in direction and amount accuracy</title>',
        '<desc id="desc">Paired intervals on 500 designs and numbers of complete programs among directed matches.</desc>',
        '<rect width="1140" height="410" fill="#FAFBFA"/>',
    ]

    def label(x, y, t, n=16, w=400, color=ink, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{n}" font-weight="{w}" fill="{color}" text-anchor="{align}">{escape(str(t))}</text>'
        )

    def line(x, y, u, v, color, width):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{width}"/>'
        )

    label(24, 38, "A   Effect of panel roles", 23, 700)
    label(24, 67, "Counts minus Shape on 500 images, percentage points", 16)
    line(562, 20, 562, 384, "#D2DCDF", 1)

    def scale(x):
        return 203 + 115 * x

    for x in (0, 1, 2):
        line(scale(x), 102, scale(x), 275, ink if not x else "#D2DCDF", 1)
        label(scale(x), 300, str(x), 16, 400, ink, "middle")
    for i, (metric, title) in enumerate(
        [
            ("oriented", "Signed order"),
            ("directed", "With donors"),
            ("full", "With amounts"),
        ]
    ):
        y = 133 + i * 58
        r = tests["shape", metric]
        d, lo, hi = [int(r[k]) / 1e4 for k in ("delta_ppm", "lo_ppm", "hi_ppm")]
        label(24, y + 6, title, 17, 600)
        line(scale(lo), y, scale(hi), y, teal, 4)
        for z in (lo, hi):
            line(scale(z), y - 8, scale(z), y + 8, teal, 2)
        svg.append(f'<circle cx="{scale(d)}" cy="{y}" r="7" fill="{teal}"/>')
        label(531, y + 6, f"{d:+.2f}" if d else "0.00", 16, 700, teal, "end")
    label(24, 350, "Intervals use 10,000 paired resamples of 325 contours.", 16)
    label(24, 377, "The two methods share predicted panel and stitch counts.", 16)
    label(590, 38, "B   Choosing the amounts", 23, 700)
    label(590, 67, f"Complete programs among {eligible} directed Counts matches", 16)
    for i, (key, title) in enumerate(
        [
            ("median", "Median"),
            ("nearest", "Nearest image"),
            ("vote", "Image vote"),
            ("shift", "Shifted vote"),
            ("list", "Reference choice"),
        ]
    ):
        y = 113 + i * 42
        color = gold if key == "list" else teal
        label(590, y + 6, title, 17, 600)
        line(748, y, 1050, y, "#E1EAE9", 15)
        line(748, y, 748 + 302 * scores[key] / eligible, y, color, 15)
        label(1107, y + 6, scores[key], 17, 700, color, "end")
    label(
        590, 350, "Reference choice uses the target to select one vector", 16, 400, gold
    )
    label(590, 377, "per connection from the same 32-neighbor lists.", 16, 400, gold)
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "panel_cycles.svg").write_text(figure(), encoding="utf8", newline="\n")
