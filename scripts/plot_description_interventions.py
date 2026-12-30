"""Generate the supplement's text intervention figure from public aggregate tables."""

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper/description_interventions.svg"
INK = "#18394A"
MUTED = "#465F70"
TEAL = "#00685F"
BROWN = "#934716"
SKY = "#4D7595"


def read(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="utf8") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def contrasts(name):
    rows = read("description_" + name + "_pairs")
    sums = {
        r["arm"]: r
        for r in read("description_" + name + "_scores")
        if r["group"] == "all"
    }
    records = {}
    for r in rows:
        if r["group"] != "all":
            continue
        k = r["control"]
        m = r["metric"]
        if m not in ("incidence", "exact", "full", "full_rule"):
            continue
        a, b = sums["aligned"], sums[k]
        if (
            a["n"] != 500
            or b["n"] != 500
            or (a[m] - b[m]) * 2000 != r["delta"]
            or a[m] - b[m] != r["higher"] - r["lower"]
        ):
            raise ValueError("Paired estimate drift")
        records[m, k] = [r[v] / 10000 for v in ("delta", "lo", "hi")], a[m], b[m]
    return records


def render():
    data = {**contrasts("program"), **contrasts("command")}
    colors = {"silent": TEAL, "shuffled": BROWN, "joint": SKY}
    labels = {
        "silent": "Same model, text removed",
        "shuffled": "Shuffled training text",
        "joint": "Single image (Joint)",
    }
    rows = (
        ("incidence", "Panel graph"),
        ("exact", "Discrete contour"),
        ("full", "Signed instructions"),
        ("full_rule", "Matched instructions"),
    )
    extent = max(abs(x) for key, _ in rows for k in colors for x in data[key, k][0])
    limit = max(4, 4 * int(1 + extent // 4))
    pieces = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1460" height="846" viewBox="0 0 1460 846" role="img" aria-labelledby="title desc">',
        '<title id="title">Effects of optional design descriptions</title>',
        '<desc id="desc">Paired changes in percentage points for 500 development examples. The last row keeps the generated shape, pairing and reference transfer fixed.</desc>',
        '<rect width="1460" height="846" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">',
    ]

    def text(x, y, s, size=20, c=INK, w=400, anchor="start"):
        pieces.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-weight="{w}" font-size="{size}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def bar(x, y, width, height, color):
        pieces.append(
            f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" fill="{color}"/>'
        )

    text(36, 53, "What changes when the model reads the description?", 36, INK, 700)
    text(
        36,
        91,
        "Aligned minus each control across 500 designs, including 163 without usable text. Bars show 95% contour-cluster intervals.",
        21,
        MUTED,
    )
    text(36, 149, "Evaluation", 19, MUTED, 700)
    text(328, 149, "Control", 19, MUTED, 700)
    text(690, 149, "Passes", 19, MUTED, 700, "middle")
    text(1030, 149, "Difference in percentage points", 19, MUTED, 700, "middle")
    text(1426, 149, "Estimate and interval", 19, MUTED, 700, "end")

    def pos(v):
        return 1015 + 220 * v / limit

    for i in range(-2, 3):
        v = i * limit / 2
        x = pos(v)
        bar(x, 195, 2 if i == 0 else 1, 536, "#9DB0BB" if i == 0 else "#DCE6EA")
        text(x, 184, f"{v:+.0f}" if v else "0", 17, MUTED, 400, "middle")
    for j, (m, label) in enumerate(rows):
        y = 198 + 135 * j
        bar(36, y, 1390, 1, "#CBDAE2")
        text(36, y + 61, label, 23, INK, 700)
        text(36, y + 90, "Fixed drawing" if j == 3 else "Generated layout", 18, MUTED)
        for i, (k, c) in enumerate(colors.items()):
            (d, l, h), a, b = data[m, k]
            yc = y + 29 + i * 39
            text(328, yc + 7, labels[k], 19, c, 600)
            text(690, yc + 7, f"{a} vs {b}", 19, INK, 400, "middle")
            bar(pos(l), yc - 2, pos(h) - pos(l), 4, c)
            for u in (l, h):
                bar(pos(u) - 1, yc - 7, 2, 14, c)
            pieces.append(f'<circle cx="{pos(d)}" cy="{yc}" r="6" fill="{c}"/>')
            text(1426, yc + 7, f"{d:+.1f} [{l:+.1f}, {h:+.1f}]", 18, INK, 400, "end")
    bar(36, 739, 1390, 2, "#CBDAE2")
    text(
        36,
        782,
        "Signed instructions allow a favorable cyclic correspondence. Matched instructions use the initial geometry-based transfer.",
        20,
        MUTED,
    )
    text(
        36,
        815,
        "Both require every operation to agree with its reference within 3 mm. The last row uses the same Joint drawing for each control.",
        20,
        MUTED,
    )
    pieces.append("</g></svg>")
    return "\n".join(pieces) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    value = render()
    if parser.parse_args().check:
        if OUTPUT.read_text(encoding="utf8") != value:
            raise SystemExit("Stale figure")
    else:
        OUTPUT.write_text(value, encoding="utf8", newline="\n")
