"""Plot estimates and reference-assisted bounds for identical predicted roles."""

from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    h = {(r["sources"], r["choice"]): r for r in read("carc_hull")}
    bank = {r["menu"]: r for r in read("carc_support") if r["source"] == "emitted"}
    data = [
        ("Model output", h["E", "select"]),
        ("Lengths measured on the drawing", h["M", "select"]),
        ("Training frequency", h["F", "select"]),
        ("Length-weighted frequency", h["C", "select"]),
        ("Select one of the four", h["EMFC", "select"]),
        ("Interpolate between the four", h["EMFC", "hull"]),
        ("Any value in the training pool", bank["support"]),
        ("Any admissible number", bank["role"]),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 554" width="1100" height="554" role="img" aria-labelledby="title desc">',
        '<title id="title">Recovering numerical instructions with the same generated stitch roles</title>',
        '<desc id="desc">No individual estimator recovers both garments in any of 41 conflicting pairs. Interpolating with target information raises the ceiling to 17 pairs.</desc>',
        '<rect width="1100" height="554" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, s, size=17, color=INK, weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, color):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>'
        )

    text(
        22,
        33,
        "Do the predicted numbers distinguish garments with the same sewing graph?",
        24,
        INK,
        700,
    )
    text(
        22,
        62,
        "All estimates keep the model’s stitch addresses, operation types and donor sides fixed.",
        17,
        SLATE,
    )
    text(380, 101, "Complete instructions", 18, INK, 700)
    text(762, 101, "Both garments correct", 18, INK, 700)
    text(380, 124, "500 images, 96 with all roles correct", 15, SLATE)
    text(762, 124, "41 conflicting pairs from 29 images", 15, SLATE)
    text(22, 149, "Prediction", 18, TEAL, 700)
    text(22, 326, "Upper bounds using the reference", 18, RUST, 700)
    for i, (label, r) in enumerate(data):
        y = 177 + 35 * i + (37 if i >= 4 else 0)
        color = TEAL if i < 4 else RUST
        text(22, y, label)
        for x, w, num, den in (
            (380, 302, int(r["full"]), 96),
            (762, 246, int(r.get("pairs", r.get("roles_pairs"))), 41),
        ):
            rect(x, y - 13, w, 14, "#E8EEF1")
            if num:
                rect(x, y - 13, w * num / den, 14, color)
            text(x + w + 13, y, num, 18, color, 700)
    rect(22, 483, 1056, 1, "#CBD7DE")
    text(
        22,
        510,
        "Bar lengths use the attainable limits of 96 designs and 41 pairs. Counts include all scheduled inputs.",
        16,
        SLATE,
    )
    text(
        22,
        534,
        "Each bound allows a separate choice per stitch. The training pool and interpolation use different candidate sets.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/amount_hull.svg").write_text(figure(), encoding="utf8", newline="\n")
