"""Draw paired calibration results using only the published tables."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def data(name):
    with (ROOT / "reports" / f"paired_amount_{name}.csv").open(
        encoding="utf8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def figure():
    rows = {v["method"]: v for v in data("targets")}
    flag = {
        v["condition"]: v
        for v in data("strata")
        if v["support"] == "flagged"
        and v["control"] == "typed"
        and v["metric"] == "verified"
    }
    ink = "#133047"
    grey = "#50636f"
    green = "#007769"
    rust = "#ac431b"
    pale = "#e5edef"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="368" viewBox="0 0 1050 368" role="img" aria-labelledby="title desc">',
        '<title id="title">Effect of restoring the declared amounts on 500 supplied drawings</title>',
        '<desc id="desc">Reads from the same drawings with independent verification. The gains from restoring amounts include designs with and without source flags.</desc>',
        '<g font-family="Arial,sans-serif">',
    ]

    def text(x, y, s, size=15, weight=400, color=ink):
        parts.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}">{s}</text>'
        )

    def rect(x, y, w, h, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    rect(0, 0, 1050, 368, "white")
    rect(567, 20, 1, 328, pale)
    text(18, 34, "A   What does the reader receive?", 20, 700)
    text(18, 62, "500 supplied drawings with identical stitch pairs", 16, 400, grey)
    for j, (color, label) in enumerate(
        ((green, "Verified"), (rust, "Verified with all rules recovered"))
    ):
        x = 18 + j * 133
        rect(x, 85, 12, 12, color)
        text(x + 20, 96, label, 15)
    for j, (method, title) in enumerate(
        (
            ("measured", "Lengths only"),
            ("typed", "Types and sides"),
            ("read_gather", "Also ease caps"),
            ("read_ease", "Also gather ratios"),
            ("original", "All declarations"),
        )
    ):
        v = rows[method]
        y = 122 + 41 * j
        text(18, y + 16, title, 15, 700 if j in (1, 4) else 400)
        for idx, (key, c) in enumerate((("verified", green), ("joint", rust))):
            n = int(v[key])
            top = y + idx * 14
            rect(174, top, 314, 10, pale)
            rect(174, top, round(314 * n / int(v["n"]), 2), 10, c)
            text(498, top + 10, n, 13, 700, c)
    text(
        18,
        348,
        "Bars run from 0 to 500. Missing values are read from lengths.",
        14,
        400,
        grey,
    )
    text(588, 34, "B   Where do the 26 gains occur?", 20, 700)
    text(588, 62, "Restore both numbers with types and sides fixed", 16, 400, grey)
    for i, (key, title) in enumerate(
        (("0", "No flagged stitch"), ("1", "At least one flagged stitch"))
    ):
        v = flag[key]
        y = 115 + 106 * i
        n = int(v["n"])
        gain = int(v["gain"])
        val = 100 * gain / n
        text(588, y, title + f"   (n = {n})", 16, 700)
        rect(588, y + 14, 326, 18, pale)
        rect(588, y + 14, round(326 * val / 20, 2), 18, green)
        text(932, y + 29, f"{val:.1f}%", 16, 700, green)
        text(
            588,
            y + 55,
            f"{v['baseline']} to {v['original']} verified, {gain} gains and {v['loss']} losses",
            15,
        )
    text(588, 326, "Bars show gains per group on a 0 to 20% scale.", 14, 400, grey)
    text(
        588,
        348,
        "Flags indicate uncertain intent or a program mismatch.",
        14,
        400,
        grey,
    )
    return "\n".join([*parts, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/paired_amounts.svg").write_bytes(figure().encode())
