"""Compare requested-amount coverage, conditioning and reliability from public tables."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def table(name):
    with (ROOT / "reports" / f"amount_hits_{name}.csv").open(
        encoding="utf8", newline=""
    ) as f:
        return {(r["support"], r["method"]): r for r in csv.DictReader(f)}


def figure():
    ink = "#133047"
    note = "#455e6d"
    teal = "#007769"
    rust = "#b0411b"
    pale = "#e0eaee"
    z = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="394" viewBox="0 0 1020 394" role="img" aria-labelledby="title desc">',
        '<title id="title">Predicted and observed gather accuracy in development</title>',
        '<desc id="desc">The direct image branch overestimates its success rate. Masking improves coverage with supplied actions but leaves fewer blind hits.</desc>',
        '<g font-family="Arial,sans-serif">',
    ]

    def text(x, y, t, size=15, w=400, c=ink):
        z.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{c}">{t}</text>'
        )

    def box(x, y, w, h, c):
        z.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    box(0, 0, 1020, 394, "white")
    box(507, 16, 1, 356, pale)
    text(18, 33, "A   How reliable is the selected amount?", 20, 700)
    text(18, 61, "480 nonmodal gathers with the right donor", 16, 400, note)
    text(528, 33, "B   Does masking help on new garments?", 20, 700)
    text(528, 61, "Median of the law with a direct image branch", 16, 400, note)
    for x, pair in (
        (18, ("Mean predicted chance", "Observed hit rate")),
        (528, ("Original", "Tile masking")),
    ):
        for j, t in enumerate(pair):
            xx = x + j * 221
            box(xx, 81, 13, 13, (rust, teal)[j])
            text(xx + 20, 93, t, 14)

    def bars(x, y, rates):
        for j, r in enumerate(rates):
            yy = y + 10 + j * 20
            box(x, yy, 344, 13, pale)
            box(x, yy, round(344 * r / 0.6, 2), 13, (rust, teal)[j])
            text(x + 354, yy + 12, f"{r:.1%}", 14, 700)

    read = table("readouts")
    masked = table("mask")
    for i, (m, label) in enumerate(
        (
            ("edge_law", "Edge features, median"),
            ("cells_law", "Image features, median"),
            ("cells_hit", "Image features, direct hit prediction"),
        )
    ):
        v = read["other_gather", m]
        y = 128 + 72 * i
        text(18, y, label, 15, 700)
        bars(18, y, [int(v[k + "_ppm"]) / 1e6 for k in ("predicted", "observed")])
    for i, (tag, title) in enumerate(
        (
            ("train", "Training, supplied actions"),
            ("val", "Development, supplied actions"),
            ("blind", "Development, generated actions"),
        )
    ):
        y = 128 + 72 * i
        rows = [masked[tag, m] for m in ("cells_law", "tile")]
        text(528, y, title + f"  (n = {int(rows[0]['seams']):,})", 15, 700)
        bars(528, y, [int(v["hits"]) / int(v["seams"]) for v in rows])
    text(18, 351, "Hit threshold is 3 mm. All bars run from 0 to 60%.", 14, 400, note)
    text(528, 351, "Compare treatments within a row. The sets differ.", 14, 400, note)
    return "\n".join([*z, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/amount_hits.svg").write_bytes(figure().encode())
