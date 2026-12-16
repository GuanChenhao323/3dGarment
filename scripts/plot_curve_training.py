"""Draw aggregate training diagnostics without reading private examples."""

import csv
from pathlib import Path


def render(rows):
    lookup = {(r["method"], r["center"], int(r["epoch"])): r for r in rows}
    if len(rows) != len(lookup) or len(rows) != 72:
        raise ValueError("Require all four training trajectories")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="326" viewBox="0 0 940 326" role="img" aria-labelledby="title desc">',
        '<title id="title">Contour loss spikes during training</title>',
        '<desc id="desc">Mean training contour distances peak at 43.5 mm for Shape and 79.1 mm for Graph. With a fallback for out-of-box centers both stay below 19 mm.</desc>',
        '<rect width="940" height="326" fill="white"/>',
        '<g font-family="Arial, sans-serif" font-size="14" fill="#27384c">',
    ]

    def label(x, y, value, align="start", size=14, bold=False):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" font-weight="{600 if bold else 400}">{value}</text>'
        )

    def line(x, y, u, v, color, width=1):
        parts.append(
            f'<path d="M{x} {y}L{u} {v}" stroke="{color}" stroke-width="{width}"/>'
        )

    label(20, 25, "Training contour distance (mm)", size=18, bold=True)
    for start, color, legend in [
        (492, "#a44214", "Area centroid"),
        (676, "#007573", "With center fallback"),
    ]:
        line(start, 20, start + 28, 20, color, 3)
        label(start + 38, 25, legend)
    for m, left in (("shape", 58), ("graph", 518)):
        right = left + 391
        label(left, 61, m.title(), size=16, bold=True)
        for tick in (20, 40, 60, 80):
            y = 244 - (tick - 10) * 2.25
            line(left, y, right, y, "#dfe6ea")
            label(left - 10, y + 5, tick, "end")
        line(left, 244, right, 244, "#8b9caa")
        for epoch in (1, 5, 9, 14, 18):
            x = left + 23 * (epoch - 1)
            line(x, 244, x, 249, "#8b9caa")
            label(x, 266, epoch, "middle")
        label((left + right) / 2, 288, "Training epoch", "middle")
        for tag, color in (("area", "#a44214"), ("guard", "#007573")):
            values = [
                int(lookup[m, tag, i]["mean_diagonal_um"]) / 1000 for i in range(1, 19)
            ]
            if min(values) < 10 or max(values) > 82:
                raise ValueError("Update axis")
            pts = [(left + 23 * i, 244 - (v - 10) * 2.25) for i, v in enumerate(values)]
            path = " ".join(f"{x},{y:.2f}" for x, y in pts)
            parts.append(
                f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.7" stroke-linejoin="round"/>'
            )
            if tag == "area":
                x, y = pts[values.index(max(values))]
                parts.append(f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{color}"/>')
                label(x + 9, round(y) - 3, f"{max(values):.1f}", bold=True)
    label(
        20,
        316,
        "Means over 313 batches per epoch. Each curve uses its own centering rule. These are training diagnostics.",
        size=13,
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    with Path("reports/curve_training.csv").open(encoding="ascii", newline="") as f:
        svg = render(list(csv.DictReader(f)))
    Path("paper/curve_training.svg").write_bytes(svg.encode("ascii"))
