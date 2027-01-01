"""Decompose missing edit scopes and compare two fixed correspondence rules."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
INK = "#163649"
MUTED = "#476478"
GOOD = "#007265"
BAD = "#a5461f"


def read(k):
    with (HERE.parent / "reports" / k).with_suffix(".csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def figure():
    data = next(
        r
        for r in read("edited_join_maps")
        if (r["group"], r["endpoint"]) == ("unseen", "physical")
    )
    n = int(data["edits"])
    rows = {
        (r["method"], int(r["budget"])): int(r["hit"])
        for r in read("edit_scope_scores")
        if (r["group"], r["endpoint"]) == ("unseen", "physical")
    }
    top = rows["soft", 3]
    if rows["pairs", 3] != top:
        raise ValueError("Rankings no longer give an equal number of hits")
    available = rows["dictionary", 0]
    shared = int(data["both"])
    named = int(data["named"]) + shared
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="595" viewBox="0 0 1050 595" role="img" aria-labelledby="title desc">',
        '<title id="title">Which generated seams belong to an edit?</title>',
        f'<desc id="desc">Membership of the {n} affected groups in generated assignments, before evaluating any edit operation. Counts depend strongly on the correspondence rule.</desc>',
    ]

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x, y, s, size=17, c=INK, weight=400, a="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{a}" fill="{c}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1050, 595, "#fbfcfa")
    text(34, 45, "Which generated seams belong to an edit?", 29, INK, 700)
    text(
        34,
        81,
        f"{n} parameter changes affected the arc-length ratio of at least one gather in the source pattern.",
        18,
        MUTED,
    )
    text(34, 136, "A   Finding the full set by panel name and edge index", 21, INK, 700)
    x = 34
    vals = [
        (top, "In first three", GOOD),
        (available - top, "Ranked lower", "#46738c"),
        (named - available, "Absent from dictionary", "#dda548"),
        (n - named, "Missing pair", "#934a31"),
    ]
    for j, (v, k, c) in enumerate(vals):
        w = 982 * v / n
        rect(x, 161, w - 2, 50, c)
        if w > 45:
            text(x + w / 2, 194, v, 22, "white", 700, "middle")
        x += w
        col = [34, 251, 482, 787][j]
        rect(col, 237, 13, 13, c)
        text(col + 22, 250, f"{k} ({v})", 17)
    text(
        34,
        291,
        f"Training frequency and image probabilities each placed {top} exact sets in their first three suggestions.",
        17,
        MUTED,
    )
    rect(34, 320, 982, 1, "#d3dfe2")
    text(
        34,
        364,
        "B   The same groups under independent geometric matching",
        21,
        INK,
        700,
    )
    for j, (title, v, color) in enumerate(
        [
            ("Both mappings", shared, GOOD),
            ("Named only", int(data["named"]), INK),
            ("Geometric only", int(data["geometry"]), INK),
            ("Neither mapping", int(data["neither"]), MUTED),
        ]
    ):
        x = 34 + 249 * j
        text(x, 410, title, 18, INK, 700)
        text(x, 456, v, 35, color, 700)
        rect(x, 476, 208, 10, "#dfe8ea")
        rect(x, 476, 208 * v / n, 10, color)
    text(
        34,
        533,
        f"All affected pairs were available in {named} cases by name and {shared + int(data['geometry'])} by geometry. The two tests agreed on {shared} successes.",
        17,
    )
    text(
        34,
        565,
        "These counts measure whether the joins can be located. They do not certify the resulting edit.",
        17,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "edit_scope.svg").write_text(figure(), encoding="utf8", newline="\n")
