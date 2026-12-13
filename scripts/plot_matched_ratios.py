"""Visualize privileged interventions with fixed denominators and paired scores."""

import csv
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def render():
    with (ROOT / "reports/matched_ratios_coverage.csv").open(
        encoding="utf8", newline=""
    ) as f:
        rows = {
            (r["support"], r["method"]): r
            for r in csv.DictReader(f)
            if r["scope"] == "population" and r["subset"] == "other"
        }
    ink = "#183344"
    dim = "#516673"
    green = "#006e61"
    red = "#9c411e"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 504" width="1100" height="504" role="img"><title>Matched seam errors and verified nonmodal designs</title><rect width="1100" height="504" fill="white"/><g font-family="Arial,sans-serif">'
    ]

    def text(x, y, t, size=16, color=ink, bold=False):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{t}</text>'
        )

    def bar(x, y, w, v, c):
        out.append(
            f'<rect x="{x}" y="{y - 13}" width="{w}" height="12" rx="2" fill="#e9eff0"/><rect x="{x}" y="{y - 13}" width="{w * v:.2f}" height="12" rx="2" fill="{c}"/>'
        )

    text(
        25,
        37,
        "Correcting matched seams leaves missing pairs unresolved",
        25,
        ink,
        True,
    )
    text(
        25,
        66,
        "Designs with at least one nonmodal gather. Only the first row in each group uses predicted instructions throughout.",
        16,
        dim,
    )
    labels = {
        "late": "Predicted",
        "solver": "Ratio at solve",
        "amount": "Ratio before closure and at solve",
        "roles": "Roles and ratios at both stages",
    }
    for tag, y, title in (
        ("total", 110, "All nonmodal designs"),
        ("unseen", 304, "Unseen nonmodal graphs"),
    ):
        base = rows[tag, "late"]
        n = int(base["cases"])
        p = int(base["anchor_pairs"])
        text(25, y, title + " (" + str(n) + ")", 18, ink, True)
        text(373, y, "Errors on " + f"{p:,}" + " fixed pairs", 17, red, True)
        text(727, y, "Verified designs out of " + str(n), 17, green, True)
        for i, (m, label) in enumerate(labels.items()):
            r = rows[tag, m]
            assert int(r["cases"]) == n and int(r["anchor_pairs"]) == p
            u, v = int(r["anchor_after"]), int(r["verified"])
            h = y + 34 + 30 * i
            text(25, h, label)
            bar(374, h, 237, u / p, red)
            text(625, h, u, 16, red, True)
            bar(728, h, 235, v / n, green)
            text(980, h, v, 16, green, True)
    text(
        25,
        480,
        "Errors exceed 3 mm at the original match. Verification requires complete, stable matching, a clean cut and T2.",
        15,
        dim,
    )
    out.append("</g></svg>")
    data = "\n".join(out) + "\n"
    ElementTree.fromstring(data)
    return data


if __name__ == "__main__":
    (ROOT / "paper/matched_ratios.svg").write_bytes(render().encode("utf8"))
