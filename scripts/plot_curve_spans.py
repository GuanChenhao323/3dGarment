"""Render the jacket diagnosis from anonymous totals and a schematic boundary."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
INK = "#172c40"
SLATE = "#495e70"
TEAL = "#00756e"
RUST = "#ac4724"
GRAY = "#dbe4ec"


def data(name):
    with (ROOT / "reports" / ("curve_" + name + "_scores.csv")).open(
        encoding="ascii"
    ) as stream:
        return list(csv.DictReader(stream))


def figure():
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="546" viewBox="0 0 1120 546">',
        "<title>Two extra cuts restore a prescribed graph but miss its landmarks</title>",
        '<rect width="1120" height="546" fill="white"/>',
    ]

    def label(x, y, s, size=16, color=INK, bold=False):
        weight = 700 if bold else 400
        elements.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, color):
        elements.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{color}"/>'
        )

    label(
        30,
        43,
        "Two extra cuts restore a prescribed graph but miss its landmarks",
        29,
        INK,
        True,
    )
    label(
        30,
        75,
        "16 sleeveless jackets per adapter. Both generators received the true panel and stitch counts.",
        18,
        SLATE,
    )
    rect(30, 98, 1060, 1, GRAY)
    label(30, 131, "A    One back panel, unrolled at a vertex", 19, INK, True)
    label(30, 161, "Six edges can separate at most three sewn spans.", 16, SLATE)
    label(30, 235, "Four isolated sewn spans require at least eight edges.", 16, SLATE)
    for n, y in ((6, 176), (8, 250)):
        for j in range(n):
            w = 456 / n
            rect(30 + j * w, y, w - 3, 28, TEAL if j % 2 == 0 else GRAY)
    for x, c, name in ((30, TEAL, "Sewn"), (157, GRAY, "Free")):
        rect(x, 301, 14, 14, c)
        label(x + 22, 314, name, 15)
    label(30, 367, "B    Adaptive cuts on both adapters", 19, INK, True)
    original = {r["method"]: r for r in data("span")}
    adaptive = [original[k + "_adaptive"] for k in ("geometry", "program")]
    pairs = [
        ("Prescribed gap graph", sum(int(r["gaps"]) for r in adaptive), 32, "drawings"),
        (
            "New endpoint within 10 mm",
            sum(int(r["near_10"]) for r in adaptive),
            64,
            "cuts",
        ),
    ]
    for i, (name, num, den, unit) in enumerate(pairs):
        y = 402 + i * 37
        label(30, y, name)
        label(285, y, f"{num} / {den} {unit}", 17, TEAL if num else RUST, True)
    rect(526, 119, 1, 338, GRAY)
    label(560, 131, "C    Joins recovered out of 64", 19, INK, True)
    label(560, 162, "Original edge assignment metric", 16, SLATE)
    for x, c, name in ((560, TEAL, "Geometry"), (700, RUST, "Program")):
        rect(x, 181, 14, 14, c)
        label(x + 22, 194, name, 15)
    for i, (tag, name) in enumerate(
        (
            ("raw", "Raw"),
            ("uniform", "Uniform"),
            ("longest", "Longest"),
            ("midpoint", "Midpoint"),
            ("adaptive", "Adaptive"),
            ("length", "Length"),
        )
    ):
        y = 217 + 41 * i
        label(560, y + 17, name)
        for j, (arm, c) in enumerate((("geometry", TEAL), ("program", RUST))):
            r = original[arm + "_" + tag]
            assert int(r["n"]) == 16 and int(r["joins"]) == 64 and int(r["tight"]) == 0
            n = int(r["matched"])
            rect(677, y + j * 14, 34 * n, 11, c)
            label(685 + 34 * n, y + j * 14 + 11, n, 14, c, True)
    rect(30, 472, 1060, 1, GRAY)
    label(
        30,
        501,
        "No method recovered a join when both matched edges had to lie within 20 mm mean Chamfer distance.",
        17,
        INK,
        True,
    )
    label(
        30,
        528,
        "Panel B counts a new endpoint only if no original vertex was already within 10 mm of it. The graph is supplied by a training prior.",
        15,
        SLATE,
    )
    return "\n".join([*elements, "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "curve_spans.svg").write_bytes(figure().encode("utf8"))
