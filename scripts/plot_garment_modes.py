"""Render the paired completeness breakdown and independent coverage diagnostic."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "reports" / ("garment_modes_" + name + ".csv")).open(
        encoding="utf8"
    ) as f:
        return list(csv.DictReader(f))


def figure():
    groups = {
        v["support"]: v
        for v in read("partition")
        if v["method"] == "shared" and v["control"] == "learned"
    }
    bounds = {
        v["metric"]: v
        for v in read("ceiling")
        if v["support"] == "other_gather" and v["method"] == "shared"
    }
    ink = "#153045"
    teal = "#007B72"
    rust = "#AE411D"
    pale = "#DEEAEC"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 990 344" width="990" height="344" role="img" aria-labelledby="title">',
        '<title id="title">Opportunity to verify nonmodal gathers with a shared garment mixture</title>',
        '<rect width="990" height="344" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, t, size=15, weight=400, col=ink):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{col}">{t}</text>'
        )

    def rect(x, y, w, h, col):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>')

    label(18, 30, "A   Where did T2 improve?", 20, 700)
    label(18, 58, "Paired T2 passes on the same input designs")
    label(520, 30, "B   What do four proposals cover?", 20, 700)
    label(520, 58, "257 nonmodal gathers on 36 exact, unambiguous plans")
    rect(493, 15, 1, 305, pale)
    for j, (x, color) in enumerate(((18, ink), (520, teal))):
        for k, t in enumerate(
            (("Original", "Shared"), ("One per garment", "One per seam"))[j]
        ):
            pos = x + k * 175
            rect(pos, 78, 13, 12, color if k == 0 else rust)
            label(pos + 19, 90, t, 14)
    for i, (name, t) in enumerate(
        (("both", "Both complete"), ("neither", "Both incomplete"))
    ):
        v = groups[name]
        y = 130 + i * 78
        label(18, y, t, 15, 700)
        label(18, y + 21, "n = " + v["n"], 14)
        for k, f in enumerate(("t2_control", "t2_method")):
            n = int(v[f])
            w = 3 * n
            rect(160, y - 13 + k * 24, w, 17, (ink, rust)[k])
            label(168 + w, y + 1 + k * 24, n, 15, 700)
    for i, (key, title) in enumerate(
        (("role", "Donor correct"), ("length", "Within 3 mm"))
    ):
        v = bounds[key]
        y = 130 + i * 78
        label(520, y, title, 15, 700)
        for k, f in enumerate(("whole", "local")):
            n = int(v[f])
            w = round(264 * n / int(v["seams"]))
            rect(645, y - 13 + k * 24, 264, 17, pale)
            rect(645, y - 13 + k * 24, w, 17, (teal, rust)[k])
            label(917, y + 1 + k * 24, n, 15, 700)
    label(18, 283, "All 12 net gains occur without full correspondence.", 15, 700)
    label(
        18, 308, "17 rejected plans and 5 one-sided matches contribute no passes.", 14
    )
    label(520, 283, "Reference-guided selection gives an upper bound.", 15, 700)
    label(520, 308, "No design covers every nonmodal gather within 3 mm.", 14)
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/garment_modes.svg").write_bytes(figure().encode())
