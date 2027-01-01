"""Contrasting restrictions on two independently generated drawings."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT.parent / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return {
            r["metric"]: r
            for r in csv.DictReader(f)
            if r["group"] == "unseen" and r["family"] == "learned"
        }


def figure():
    whole = rows("proposal_intact")
    mix = rows("proposal_panel_pool")
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 440" role="img" aria-labelledby="title note">',
        '<title id="title">Which designs can the generated panels support?</title>',
        '<desc id="note">Two independent diagnostics count designs passing successively stricter requirements among 111 unfamiliar contours.</desc>',
        '<rect width="1100" height="440" fill="#fafbf9"/>',
    ]

    def label(x, y, v, size=16, weight=400, color="#183649", anchor="start"):
        s.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    label(28, 42, "Which unfamiliar designs can the generated panels support?", 26, 700)
    label(
        28,
        72,
        "Two diagnostics on the same 111 images. Each count uses the reference to find the most favorable assignment.",
        17,
    )
    for left, title, note, data, col, labels, color in [
        (
            28,
            "Keep one complete drawing",
            "Allow any cyclic correspondence.",
            whole,
            "either",
            [
                ("both", "Panel and stitch counts"),
                ("incidence", "Panel multigraph"),
                ("oriented", "Order and flips"),
                ("commands", "All commands"),
                ("together", "Also reference lengths"),
            ],
            "#255987",
        ),
        (
            574,
            "Mix panels from both drawings",
            "Allow re-pairing and dropping panels.",
            mix,
            "pool",
            [
                ("slots", "Sewn positions per panel"),
                ("flip", "Flip on each position"),
                ("kind", "Operation type"),
                ("side", "Donor side"),
                ("amount", "Amount within tolerance"),
            ],
            "#007767",
        ),
    ]:
        label(left, 122, title, 21, 700, color)
        label(left, 148, note, 16)
        for j, (key, caption) in enumerate(labels):
            n = int(data[key][col])
            y = 184 + 41 * j
            label(left, y + 6, caption)
            for size, c in ((111, "#e0e7e9"), (n, color)):
                s.append(
                    f'<rect x="{left + 211}" y="{y - 10}" width="{size * 2.1:.2f}" height="20" fill="{c}"/>'
                )
            label(left + 484, y + 6, n, 18, 700, color, "end")
    label(
        28,
        394,
        "The requirements accumulate within each column. The panel pool ignores length and agreement after re-pairing.",
        16,
    )
    label(
        28,
        419,
        "Neither column estimates autonomous success. No reference geometry enters the generators.",
        16,
    )
    return "\n".join([*s, "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "unfamiliar_proposals.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
