"""Show the first failed independent check on the fixed 181-design cohort."""

import csv
from pathlib import Path
from xml.etree import ElementTree as ET


def draw(root):
    with (root / "reports/supplied_scores.csv").open(encoding="ascii") as f:
        rows = {r["method"]: r for r in csv.DictReader(f) if r["support"] == "complete"}
    names = ["Verified", "Incomplete", "Seam error", "Cut failure"]
    colors = ["#17695e", "#817693", "#d99430", "#a64438"]
    methods = [
        ("original", "Prediction"),
        ("role", "Supply role"),
        ("amount", "Supply amount"),
        ("both", "Supply both"),
    ]
    t = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="390" viewBox="0 0 920 390" role="img" aria-labelledby="title">',
        '<title id="title">Independent outcomes after supplying gather roles and ratios on 181 selected designs</title>',
        '<rect width="920" height="390" fill="#fbfaf7"/>',
        '<g font-family="Arial, sans-serif" fill="#142f40">',
        '<text x="30" y="38" font-size="23" font-weight="bold">How many garments pass after rematching?</text>',
        '<text x="30" y="65" font-size="16">181 development images with complete initial matching · Privileged diagnostic</text>',
    ]
    for i, (method, label) in enumerate(methods):
        row = rows[method]
        vals = [
            int(row[k])
            for k in ("verified", "fail_incomplete", "fail_mismatch", "fail_cut")
        ]
        if sum(vals) != int(row["n"]) or sum(vals) != 181:
            raise ValueError("Missing failed check")
        y = 95 + 45 * i
        t.append(f'<text x="30" y="{y + 21}" font-size="16">{label}</text>')
        left = 172
        for j, v in enumerate(vals):
            width = v * 3.9
            if width:
                t.append(
                    f'<rect x="{left:.1f}" y="{y}" width="{width:.1f}" height="30" fill="{colors[j]}"/>'
                )
            if width >= 24:
                fill = "#1a2733" if j == 2 else "white"
                t.append(
                    f'<text x="{left + width / 2:.1f}" y="{y + 21}" font-size="16" fill="{fill}" text-anchor="middle">{v}</text>'
                )
            left += width
    for i, label in enumerate(names):
        x = 30 + 216 * i
        t.append(f'<rect x="{x}" y="291" width="14" height="14" fill="{colors[i]}"/>')
        t.append(f'<text x="{x + 21}" y="304" font-size="16">{label}</text>')
    t.extend(
        [
            '<text x="30" y="345" font-size="15">Role supplies gather presence and donor. Amount supplies the ratio only on correct donors.</text>',
            '<text x="30" y="369" font-size="15">Each failure is counted once. The two narrow red bars represent 1 and 3 cut failures.</text>',
            "</g></svg>",
        ]
    )
    svg = "\n".join(t) + "\n"
    ET.fromstring(svg)
    return svg


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    (root / "paper/supplied.svg").write_bytes(draw(root).encode("utf8"))
