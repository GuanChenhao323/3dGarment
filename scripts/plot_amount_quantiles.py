"""Regenerate the signed error and grouped request panels from public aggregates."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def index(name, tag):
    with (ROOT / "reports" / ("amount_quantiles_" + name + ".csv")).open(
        encoding="utf8", newline=""
    ) as f:
        return {v["method"]: v for v in csv.DictReader(f) if v["support"] == tag}


def figure():
    w = 1040
    ink = "#132f41"
    slate = "#435f70"
    teal = "#02766b"
    red = "#ae411d"
    pale = "#e7eff2"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} 383" width="{w}" height="383" role="img" aria-labelledby="title desc">',
        '<title id="title">Instruction errors and the cost of selecting consistent gather amounts</title>',
        '<desc id="desc">The original solver usually meets its own requests. The amount predicted for the right donor often fails the reference requirement. Optimizing each seam separately leaves fewer hits when all must use the same list position.</desc>',
        '<g font-family="Arial, sans-serif">',
    ]

    def rect(x, y, a, b, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{a}" height="{b}" fill="{color}"/>')

    def text(x, y, s, size=15, color=ink, bold=False):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}">{s}</text>'
        )

    rect(0, 0, w, 383, "white")
    rect(510, 16, 1, 345, pale)
    text(18, 32, "A   Which request does the solver meet?", 20, ink, True)
    text(530, 32, "B   Can the five choices work together?", 20, ink, True)
    text(18, 62, "Original median on correct donor predictions", 16, slate)
    text(530, 62, "648 nonmodal gathers across 154 designs", 16, slate)

    def legend(x, labels):
        for i, label in enumerate(labels):
            xx = x + i * 216
            rect(xx, 84, 13, 13, (teal, red)[i])
            text(xx + 18, 96, label, 14)

    legend(18, ("Predicted requirement", "Reference requirement"))
    legend(530, ("Best per seam", "Best per garment"))

    def bar(x, y, n, total, i):
        length = round(335 * n / total)
        rect(x, y, 335, 15, pale)
        rect(x, y, length, 15, (teal, red)[i])
        text(x + 344, y + 13, f"{n} / {total}", 14, ink, True)

    for j, (tag, label) in enumerate(
        (
            ("pinned", "Original correspondence"),
            ("invariant", "Unambiguous structural correspondence"),
        )
    ):
        y = 132 + j * 97
        t = index("decomposition", tag)["learned"]
        text(18, y, label, 15, ink, True)
        for i, n in enumerate((int(t["own_in"]), int(t["hit"]) + int(t["cancel"]))):
            bar(18, y + 12 + i * 23, n, int(t["correct"]), i)
    data = index("coupling", "pinned")
    for j, (key, label) in enumerate(
        (
            ("quantiles_aligned", "Common probability ranks"),
            ("windows_aligned", "Ordered maximum-mass windows"),
        )
    ):
        y = 132 + j * 97
        t = data[key]
        text(530, y, label, 15, ink, True)
        for i, k in enumerate(("local", "whole")):
            bar(530, y + 12 + i * 23, int(t[k]), int(t["seams"]), i)
    text(18, 323, "Both checks use the same solved lengths.", 15, ink, True)
    text(18, 349, "The two address sets overlap. Counts cannot be added.", 14, slate)
    text(530, 323, "One choice per garment reverses the ranking.", 15, ink, True)
    text(530, 349, "These maxima use the reference before closure.", 14, slate)
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/amount_quantiles.svg").write_bytes(figure().encode())
