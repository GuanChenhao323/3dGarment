"""Render group and whole-design counters from the aggregate CSVs only."""

import csv
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "reports" / ("spatial_ratio_" + name + "500.csv")).open(
        newline="", encoding="utf8"
    ) as f:
        return [r for r in csv.DictReader(f) if r["support"] == "total"]


def render():
    main = {r["method"]: r for r in read("select_")}
    other = {r["method"]: r for r in read("select_family_") if r["subset"] == "other"}
    req = {r["method"]: r for r in read("requests_") if r["subset"] == "other"}
    labels = {
        "late": "Prior ratio",
        "modal": "Fixed 1.10",
        "common": "Shared query",
        "local": "Seam query",
        "shift": "Seam, shifted image",
        "snap_common": "Shared + fallback",
    }
    ink = "#153546"
    cyan = "#00736b"
    orange = "#a04418"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="496" viewBox="0 0 1080 496" role="img"><title>Request accuracy and verified designs on development images</title><rect width="1080" height="496" fill="white"/><g font-family="Arial,sans-serif">'
    ]

    def text(x, y, s, size=16, color=ink, bold=False):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{s}</text>'
        )

    def bar(x, y, w, c):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w:.3f}" height="13" rx="2" fill="{c}"/>'
        )

    text(
        22, 36, "Hitting a gather request and verifying an entire design", 24, ink, True
    )
    text(226, 78, "Requests within 3 mm", 17, cyan, True)
    text(553, 78, "Verified designs", 17, ink, True)
    text(855, 78, "Nonmodal verified", 17, orange, True)
    text(226, 103, "Of 752 eligible nonmodal gathers", 14)
    text(553, 103, "Of all 500 input images", 14)
    text(855, 103, "Of 303 designs", 14)
    for i, (m, label) in enumerate(labels.items()):
        y = 144 + 44 * i
        text(22, y, label, 16, ink, True)
        if m in req:
            r = req[m]
            assert int(r["correct"]) == 752
            k = int(r["hits"])
            bar(226, y - 13, 220, "#e5edef")
            bar(226, y - 13, 220 * k / 752, cyan)
            text(458, y, k, 16, cyan, True)
        else:
            text(226, y, "Whole-design choice only", 15, cyan)
        assert int(main[m]["n"]) == 500 and int(other[m]["cases"]) == 303
        k = int(main[m]["verified"])
        bar(553, y - 13, 192, "#e5edef")
        bar(553, y - 13, 192 * k / 500, ink)
        text(758, y, k, 16, ink, True)
        text(858, y, other[m]["verified"], 17, orange, True)
    text(
        22,
        417,
        "Request counts use the same initial matches and donor lengths. Verification rematches each resulting drawing.",
        15,
    )
    text(
        22,
        443,
        "The fallback was designed on this cohort. Its two gains over Prior ratio lack exact topology.",
        15,
    )
    text(
        22,
        469,
        "The shifted-image control changes only the direct spatial input. The endpoints keep the original image context.",
        15,
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    svg = render()
    ElementTree.fromstring(svg)
    (ROOT / "paper/spatial_ratio.svg").write_bytes(svg.encode("utf8"))
