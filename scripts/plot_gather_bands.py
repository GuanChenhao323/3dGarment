"""Recreate the paired feasibility figure from the public aggregate tables."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def data(name):
    with (ROOT / "reports" / f"{name}.csv").open(newline="", encoding="utf8") as f:
        return [
            {k: int(v) if k != "arm" else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def figure():
    grid = data("gather_bands_first_grid")
    row = next(v for v in data("gather_witness_first") if v["arm"] == "program")
    if not (
        row["eligible"] == row["own"] == row["stable"] == 1
        and row["cut"] == row["t2"] == 0
    ):
        raise ValueError("Expected one independently checked witness")
    ink = "#153449"
    muted = "#456072"
    red = "#ae482a"
    teal = "#067268"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="432" viewBox="0 0 1080 432" role="img" aria-labelledby="title desc">',
        '<title id="title">Feasible gather ratios can miss the intended garment</title>',
        '<desc id="desc">One shared design in eight development images. Each row shows which common gather settings admit measured solutions and which intervals are excluded. A separate solution obeys the predicted instructions and fails the reference.</desc>',
        '<rect width="1080" height="432" fill="#ffffff"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, s, size=16, w=400, c=ink, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" font-weight="{w}" fill="{c}">{s}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{c}"/>'
        )

    def dot(x, y):
        out.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{teal}"/>')

    label(30, 38, "A feasible gather ratio can still miss the intended design", 26, 700)
    label(
        30,
        68,
        "First eight development images   /   One design with all seams matched in both drawings   /   10 mm vertex budget",
        16,
        400,
        muted,
    )
    rect(31, 90, 20, 15, red)
    label(60, 103, "Entire interval excluded", 15)
    rect(280, 90, 20, 15, "#e1e9ee")
    label(310, 103, "Unresolved interval", 15)
    dot(536, 98)
    label(550, 103, "A measured solution at this ratio", 15)
    for j, arm in enumerate(("geometry", "program")):
        y = 145 + 60 * j
        label(30, y + 25, arm.capitalize(), 18, 700)
        cells = [v for v in grid if v["arm"] == arm]
        assert len(cells) == 39 and all(r["n"] == 1 for r in cells)
        for i, r in enumerate(cells):
            x = 180 + i * 22
            rect(x, y, 20, 38, red if r["excluded"] else "#e1e9ee")
            if r["witness"]:
                dot(x + 10, y + 19)
    for i in (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 38):
        x = 179 + i * 22
        label(
            x if i != 38 else x + 8,
            266,
            f"{1.1 + 0.05 * i:.1f}" if i != 38 else "≥3",
            14,
            400,
            muted,
            "middle",
        )
    label(30, 266, "Gather ratio", 15, 400, muted)
    label(
        30,
        298,
        "Each cell spans 0.05 except the final open-ended interval. Every measured point fails the reference check.",
        15,
        400,
        muted,
    )
    rect(28, 318, 1022, 92, "#edf4f5")
    label(45, 346, "Same solved drawing at the model’s own ratio of 2.0", 18, 700)
    label(45, 383, "Maximum seam error", 17)
    for x, k, title, c in [
        (249, "own_worst_um", "predicted rules", teal),
        (630, "oracle_worst_um", "reference rules", red),
    ]:
        label(x, 385, f"{row[k] / 1000:.3f} mm", 23, 700, c)
        label(x + 150, 383, title, 17)
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/gather_bands_first.svg").write_text(figure(), encoding="utf8")
