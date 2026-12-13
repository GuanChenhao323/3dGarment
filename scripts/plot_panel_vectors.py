"""Create an aggregate-only SVG, separating prediction from reference evaluation."""

import csv
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "free": "Independent lengths",
    "late": "Tied at inference",
    "linked": "Tied in both stages",
}


def records(suffix):
    with (ROOT / f"reports/panel_vectors_{suffix}500.csv").open(
        newline="", encoding="utf8"
    ) as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["support"] == "total" and r["method"] in NAMES
        ]
    if (
        len(rows) != 3
        or {r["method"] for r in rows} != set(NAMES)
        or any(int(r["n"]) != 500 for r in rows)
    ):
        raise ValueError("Population")
    return {r["method"]: r for r in rows}


def figure():
    src = records("internal_")
    table = records("")
    ink = "#163844"
    muted = "#456275"
    teal = "#006b66"
    orange = "#a44b1b"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="360" viewBox="0 0 1120 360" role="img">',
        "<title>Target agreement, realized seam error and independent whole-design checks</title>",
        '<rect width="1120" height="360" fill="#ffffff"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, s, size=15, color=ink, bold=0):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{s}</text>'
        )

    def rect(x, y, w, h, c):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}" rx="2"/>'
        )

    text(
        25,
        36,
        "Which gains survive vector closure and independent verification?",
        24,
        ink,
        1,
    )
    text(230, 77, "A    Seams outside the predicted tolerance", 18, orange, 1)
    text(791, 77, "B    Verified designs", 18, teal, 1)
    text(230, 102, "Before panel closure", 15, muted)
    text(501, 102, "After panel closure", 15, muted)
    text(791, 102, "After predicted projection", 15, muted)
    for i, (m, name) in enumerate(NAMES.items()):
        y = 145 + i * 58
        if i % 2 == 1:
            rect(14, y - 28, 1090, 44, "#f4f7f9")
        text(25, y, name, 16, ink, 1)
        for x, key in ((230, "goals_bad"), (501, "closed_bad"), (791, "verified")):
            verified = key == "verified"
            total = 500 if verified else int(src[m]["seams"])
            n = int((table if verified else src)[m][key])
            if not 0 <= n <= total:
                raise ValueError("Out of range")
            rect(x, y - 13, 145, 13, "#e5ecef")
            rect(x, y - 13, 145 * n / total, 13, teal if verified else orange)
            text(
                x + 154,
                y,
                f"{100 * n / total:.1f}%" if not verified else f"{n} / 500",
                16,
                teal if verified else orange,
                1,
            )
    text(
        25,
        310,
        "A    Each bar counts violations above 3 mm among all sewn pairs on valid drawings. Both columns precede downstream projection.",
        14,
        muted,
    )
    text(
        25,
        334,
        "B    Whole-design checks use independent reference instructions. All image inputs count, including failed generations.",
        14,
        muted,
    )
    parts.extend(["</g>", "</svg>"])
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    svg = figure()
    ElementTree.fromstring(svg)
    (ROOT / "paper/panel_vectors.svg").write_bytes(svg.encode("utf8"))
