"""Render two matched T2 comparisons from the published development counts."""

import csv
from pathlib import Path
from xml.etree import ElementTree
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]


def render():
    with (ROOT / "reports/completed_native_500.csv").open(
        encoding="utf8", newline=""
    ) as f:
        data = {r["method"]: r for r in csv.DictReader(f) if r["support"] == "total"}
    methods = [
        ("raw", "Unsolved"),
        ("equal", "Equal lengths"),
        ("fixed", "Gathers at 1.10"),
        ("pred", "Predicted gathers"),
        ("full", "Gathers and ease"),
    ]
    ink = "#172f45"
    dim = "#475e73"
    violet = "#6a53a4"
    teal = "#00736f"
    gold = "#dc9e42"
    blue = "#a6c6d8"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="608" viewBox="0 0 1120 608" role="img">',
        "<title>What remains after independent checks on 500 image predictions?</title>",
        "<desc>Each model uses one fixed set of outlines for all five policies. Dots show native T2. Stacked bars partition T2 under reference transfer.</desc>",
        '<rect width="1120" height="608" fill="#ffffff"/><g font-family="Arial, sans-serif">',
    ]

    def label(x, y, text, size=15, color=ink, bold=False, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(text))}</text>'
        )

    def rect(x, y, w, h, fill):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')

    def dot(x, y):
        out.append(
            f'<circle cx="{x}" cy="{y}" r="5.5" fill="{violet}" stroke="white" stroke-width="1.6"/>'
        )

    label(24, 38, "How many generated patterns pass independent checks?", 25, ink, True)
    label(
        24,
        68,
        "Each policy uses the same starting outlines within a model. All 500 development images count, including failures.",
        16,
        dim,
    )
    dot(32, 104)
    label(47, 110, "Native T2", 16, violet, True)
    for x, color, name in [
        (205, teal, "Verified"),
        (372, gold, "Complete, unverified"),
        (660, blue, "Incomplete correspondence"),
    ]:
        rect(x, 97, 18, 14, color)
        label(x + 26, 110, name, 16)
    maximum = max(int(r[k]) for r in data.values() for k in ("native", "independent"))
    end = max(50, (maximum + 49) // 50 * 50)
    for col, (prefix, title) in enumerate(
        [("plain", "Detached relation head"), ("joint", "Joint training")]
    ):
        left = 200 + col * 460
        unit = 330 / end
        label(left, 155, title, 19, ink, True)
        for j in range(5):
            x = left + j * 330 / 4
            rect(x, 195, 1, 309, "#d9e3ea")
            label(x, 186, f"{j * end / 4:g}", 13, dim, False, "middle")
        label(left + 348, 185, "V / T2", 13, dim, True)
        for i, (s, name) in enumerate(methods):
            y = 224 + 63 * i
            if not col:
                label(24, y + 6, name, 16, ink, s == "full")
            d = data[prefix + "_" + s]
            v, t, u, a = [
                int(d[k]) for k in ("verified", "strict", "independent", "native")
            ]
            if not 0 <= v <= t <= u <= 500:
                raise ValueError("Inconsistent counts")
            for x, z, color in [(0, v, teal), (v, t, gold), (t, u, blue)]:
                rect(left + x * unit, y - 9, (z - x) * unit, 18, color)
            dot(left + a * unit, y)
            label(left + 348, y + 5, f"{v} / {u}", 14, ink, True)
    rect(24, 520, 1072, 1, "#ccd8e0")
    label(
        24,
        550,
        "Bar length counts T2 passes under transferred reference rules. V counts verified patterns within that bar.",
        16,
        ink,
    )
    label(
        24,
        579,
        "Native T2 uses the output’s own seam declarations. The two checks can pass different designs.",
        15,
        dim,
    )
    out.append("</g></svg>")
    svg = "\n".join(out) + "\n"
    ElementTree.fromstring(svg)
    return svg


if __name__ == "__main__":
    (ROOT / "paper/completed_pairs.svg").write_bytes(render().encode())
