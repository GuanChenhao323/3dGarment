"""Report paired development changes and uncertainty conditional on the three fits."""

import math
from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    records = {
        (r["contrast"], r["metric"]): r
        for r in read("jointchoice_contrasts")
        if r["subset"] == "all"
    }
    series = (
        ("commit", "Joint minus Sum", TEAL),
        ("specific", "Joint minus Shift", RUST),
    )
    metrics = [
        ("incidence", "Panel multigraph"),
        ("oriented", "Signed sewn order"),
        ("donor", "Order and roles"),
        ("full", "Order and amounts"),
        ("exact", "Exact contour"),
        ("exact_full", "Contour and amounts"),
    ]
    data = [records[k, f] for k, _, _ in series for f, _ in metrics]
    span = max(
        abs(float(r[t])) for r in data for t in ("pp", "cluster_low", "cluster_high")
    )
    step = max(0.5, math.ceil(span) / 2)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1010" height="433" viewBox="0 0 1010 433" role="img" aria-labelledby="title">',
        '<title id="title">Effect of committing to one vector of sewing operations under fixed Typed weights</title>',
        '<rect width="1010" height="433" fill="white"/>',
        '<g font-family="Arial,sans-serif">',
    ]

    def label(x, y, s, size=15, col=INK, w=400, where="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{where}" fill="{col}" font-weight="{w}" font-size="{size}">{escape(str(s))}</text>'
        )

    def line(x, y, x2, y2, c=SLATE, width=1):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{width}"/>'
        )

    label(
        17,
        28,
        "Does choosing one operation vector change what the model draws?",
        21,
        INK,
        700,
    )
    label(
        17,
        55,
        "500 images   /   Typed model   /   mean change in percentage points across three training seeds",
        15,
        SLATE,
    )
    for j, (_, name) in enumerate(metrics):
        label(17, 135 + 42 * j, name)
    for j, (key, title, c) in enumerate(series):
        center = 352 + 401 * j
        label(center, 94, title, 18, c, 700, "middle")
        for d in range(-2, 3):
            x = center + 69 * d
            line(x, 108, x, 359, SLATE if d == 0 else "#DBE4E7", 1.4 if d == 0 else 1)
            label(x, 380, f"{d * step:+g}" if d else "0", 13, SLATE, 400, "middle")
        for h, (f, _) in enumerate(metrics):
            r = records[key, f]
            y = 130 + h * 42
            a, b, m = [
                center + 69 * float(r[t]) / step
                for t in ("cluster_low", "cluster_high", "pp")
            ]
            line(a, y, b, y, c, 2.5)
            for t in (a, b):
                line(t, y - 5, t, y + 5, c, 1.5)
            svg.append(
                f'<circle cx="{m}" cy="{y}" r="5" fill="{c}" stroke="white" stroke-width="1"/>'
            )
            val = float(r["pp"])
            label(
                center + 212,
                y + 5,
                f"{val:+.2f}" if val else "0.00",
                15,
                INK,
                600,
                "end",
            )
    label(
        17,
        415,
        "Bars show paired 95% bootstrap intervals by reference contour. Amount checks also require all operation types and directions.",
        14,
        SLATE,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/joint_commands.svg").write_bytes(figure().encode("utf8"))
