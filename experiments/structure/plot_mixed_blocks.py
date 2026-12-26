"""Draw list coverage, single choices and exhaustive bounds from public totals."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "paper" / "mixed_replacements.svg"
NAMES = {
    "serial": "Serial",
    "two": "Connected",
    "mix": "Alternating",
    "total": "Stitch count",
    "profile": "Panel degrees",
}
INK = "#152e3a"
MUTED = "#506470"
TEAL = "#006f70"
ORANGE = "#ad4500"


def rows(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="ascii") as stream:
        return list(csv.DictReader(stream))


def plot():
    scores = {
        (r["group"], r["arm"], r["policy"]): int(r["sewn"])
        for r in rows("mixed_scores")
        if int(r["budget"]) == 64
    }
    upper = {r["group"]: r for r in rows("exhaustive_hits") if r["metric"] == "sewn"}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="424" viewBox="0 0 980 424" role="img" aria-labelledby="title desc">',
        '<title id="title">Signed sewing orders recovered</title>',
        '<desc id="desc">Each row compares the number selected by the degree vote, present in the list and attainable by exhaustive replacement. The vertical dashed line marks the unmodified host.</desc>',
        '<rect width="980" height="424" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif" font-size="15">',
    ]

    def label(x, y, s, fill=INK, size=15, bold=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(x, y, x2, y2, color, w=1, dash="none"):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash}"/>'
        )

    label(20, 30, "Correct signed sewing orders", size=23, bold=700)
    label(
        20,
        56,
        "Image counts at each stage, with up to 64 replacements per design",
        MUTED,
        16,
    )
    label(20, 101, "Replacement bank", MUTED, 15, 600)
    for i, (arm, name) in enumerate(NAMES.items()):
        label(20, 155 + 44 * i, name, size=16)
    for g, start, limit, step, head in (
        ("unseen", 184, 70, 10, "111 unfamiliar contours"),
        ("novel", 582, 20, 4, "42 new graphs"),
    ):
        label(start, 101, head, INK, 18, 700)

        def x(value, origin=start, scale=limit):
            return round(origin + 266 * value / scale, 2)

        for j in range(0, limit + 1, step):
            line(x(j), 132, x(j), 347, "#d9e3e7")
            label(x(j), 124, j, MUTED, 13, 400, "middle")
        first = scores[g, "first", "degree"]
        line(x(first), 133, x(first), 347, ORANGE, 1.6, "4 4")
        r = upper[g]
        for i, arm in enumerate(NAMES):
            y = 150 + 44 * i
            picked = scores[g, arm, "degree"]
            available = scores[g, arm, "list"]
            maximum = (
                int(r["both"]) + int(r[arm])
                if arm in ("serial", "two")
                else int(r["n"]) - int(r["neither"])
            )
            assert 0 <= picked <= available <= maximum <= limit
            line(x(picked), y, x(maximum), y, "#b2c1c7", 4)
            line(x(picked), y, x(available), y, TEAL, 4)
            line(x(maximum), y - 8, x(maximum), y + 8, INK, 2)
            svg.append(
                f'<circle cx="{x(available)}" cy="{y}" r="5" fill="white" stroke="{TEAL}" stroke-width="2.5"/>'
            )
            svg.append(f'<circle cx="{x(picked)}" cy="{y}" r="5" fill="{TEAL}"/>')
            for j, (v, color) in enumerate(
                ((picked, TEAL), (available, TEAL), (maximum, INK))
            ):
                label(
                    start + 291 + 31 * j,
                    y + 5,
                    v,
                    color,
                    15,
                    700 if j == 0 else 400,
                    "middle",
                )
        label(start, 368, f"Original proposal   {first}", ORANGE, 14, 600)
    line(20, 382, 956, 382, "#d9e3e7")
    svg.extend(
        [
            '<circle cx="28" cy="403" r="5" fill="#006f70"/>',
            '<circle cx="269" cy="403" r="5" fill="white" stroke="#006f70" stroke-width="2.5"/>',
        ]
    )
    line(545, 395, 545, 411, INK, 2)
    label(43, 408, "Chosen by degree vote")
    label(284, 408, "Available in the finite list")
    label(562, 408, "Attainable with exhaustive reference search")
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    TARGET.write_text(plot(), encoding="utf-8")
