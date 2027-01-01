"""Show which recovered sewing graphs retain every requested command."""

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
    rows = {
        (r["group"], r["resolution"], r["reader"]): r
        for r in read("transition_instruction_counts")
        if r["pool"] == "gains"
    }
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="635" viewBox="0 0 1080 635" role="img" aria-labelledby="title desc">',
        '<title id="title">Can a recovered graph carry its instructions?</title>',
        '<desc id="desc">Counts among extra graph matches that remain after testing sewing order, operation types, direction and amounts on a common mapping.</desc>',
    ]

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x, y, s, size=17, c=INK, weight=400, a="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{a}" fill="{c}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1080, 635, "#fbfcfa")
    text(34, 45, "What survives after recovering the right connections?", 29, INK, 700)
    text(
        34,
        82,
        "Each step requires a single candidate and one mapping that meets every condition so far.",
        18,
        MUTED,
    )
    labels = [
        ("graph", "Correct sewing graph"),
        ("structure", "Also signed sewing order"),
        ("kind", "Also operation types"),
        ("side", "Also directed sides"),
        ("full", "Also amounts within 3 mm"),
    ]
    for j, (k, title, c) in enumerate(
        [
            ("all", "All additional matches", INK),
            ("novel", "Unfamiliar graphs only", GOOD),
        ]
    ):
        a = rows[k, "sewn", "operations"]
        x = 315 + j * 390
        text(x, 139, title, 19, c, 700)
        n = int(a["n"])
        for i, (key, label) in enumerate(labels):
            y = 188 + 45 * i
            if j == 0:
                text(34, y, label, 18)
            rect(x, y - 17, 260, 19, "#dfe9eb")
            v = int(a[key])
            if v:
                rect(x, y - 17, 260 * v / n, 19, c)
            text(x + 278, y, f"{v} / {n}", 18, c, 600)
    rect(34, 408, 1008, 1, "#c7d7dd")
    text(34, 449, "Complete instructions among the additional matches", 21, INK, 700)
    for j, (k, title) in enumerate(
        [("equal", "Equality"), ("mode", "Training mode"), ("operations", "Predicted")]
    ):
        x = 502 + 212 * j
        text(x, 490, title, 17, MUTED, 600, "middle")
        for i, (m, label) in enumerate(
            [("sewn", "Sewn positions only"), ("exact", "Including all free edges")]
        ):
            y = 530 + i * 36
            if j == 0:
                text(34, y, label, 18)
            r = rows["all", m, k]
            text(x, y, f"{r['full']} / {r['n']}", 18, INK, 600, "middle")
    text(
        34,
        606,
        "The reference chooses from the list. Unfamiliar graphs are a subset of the left column. No coordinates are evaluated.",
        16,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "transition_instructions.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
