"""Explain where recovery stops on the same 42 unfamiliar multigraphs."""

import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def row(name, arm):
    with (HERE.parent / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        (r,) = [
            r for r in csv.DictReader(f) if r["group"] == "novel" and r["arm"] == arm
        ]
    if r["n"] != "42" or int(r.get("failed", 0)):
        raise ValueError("Wrong denominator")
    values = tuple(int(r[k]) for k in ("incidence", "oriented", "donor", "full"))
    if not 42 >= values[0] >= values[1] >= values[2] >= values[3] == 0:
        raise ValueError("Unexpected recovery")
    return values


def draw():
    rows = [
        ("Image alone", row("image_center_scores", "joint")),
        ("Image + totals", row("two_totals_scores", "self")),
        ("Neighbor + totals", row("two_totals_scores", "near")),
        ("Shifted image + totals", row("two_totals_scores", "rotate")),
        ("Image + named graph", row("supplied_connectivity", "graph_joint")),
    ]
    ink = "#193548"
    colors = ["#005b52", "#3aa69b", "#d79338", "#dae2e9"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="404" viewBox="0 0 1090 404">',
        "<title>Recovery with and without count information on 42 unfamiliar sewing graphs</title>",
        '<rect width="1090" height="404" fill="#ffffff"/>',
    ]

    def label(x, y, t, size=17, bold=False, anchor="start", color=ink):
        weight = 700 if bold else 400
        out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-weight="{weight}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(str(t))}</text>'
        )

    def box(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(22, 32, "What do correct panel and stitch counts recover?", 26, True)
    label(
        22,
        60,
        "42 unfamiliar sewing graphs   /   Each row sorts the same designs by the last stage reached.",
        17,
        color="#425a68",
    )
    for x, t in zip(
        [24, 231, 477, 760],
        ["Type and donor", "Signed order only", "Graph only", "Graph missed"],
        strict=True,
    ):
        box(x, 81, 15, 15, colors[[24, 231, 477, 760].index(x)])
        label(x + 24, 95, t, 16)
    label(22, 134, "Input", 17, True)
    label(250, 134, "Last stage reached", 17, True)
    cols = [801, 891, 981, 1054]
    for pos, title in zip(cols, ["Graph", "Order", "Donor", "Full"], strict=True):
        label(pos, 134, title, 16, True, "end")
    for i, (name, values) in enumerate(rows):
        y = 166 + 40 * i
        box(22, y - 21, 1036, 1, "#bccbd3")
        label(22, y + 6, name, 17, i == 1)
        g, s, d, _ = values
        for j in range(42):
            box(
                250 + 11.3 * j,
                y - 11,
                9.4,
                22,
                colors[0 if j < d else 1 if j < s else 2 if j < g else 3],
            )
        for x, v in zip(cols, values, strict=True):
            label(x, y + 6, v, 18, True, "end")
    label(
        22,
        369,
        "Right columns count all designs reaching each stage. Full also requires correct amounts within tolerance.",
        16,
    )
    label(
        22,
        392,
        "Only the first row is autonomous. The last row receives all named panel pairs and their multiplicities.",
        16,
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (HERE / "recovery_counts.svg").write_text(draw(), encoding="utf8", newline="\n")
