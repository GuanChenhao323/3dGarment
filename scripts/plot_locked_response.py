"""Plot design-weighted successes, separating preservation and initial error."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    outcomes = {
        (r["arm"], r["group"], r["method"]): r for r in read("preserve_outcomes")
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 464" width="1100" height="464" role="img" aria-labelledby="title desc">',
        '<title id="title">Editing a seam that already passes differs from repairing it</title>',
        '<desc id="desc">Success fractions within garments averaged equally over contributing designs, for generated seams where model and lookup disagree. Each column uses an independent percentage scale.</desc>',
        '<rect width="1100" height="464" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, s, size=16, color=INK, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(20, 32, "Local edit success where the model and lookup disagree", 24, INK, 700)
    text(
        20,
        59,
        "One side is changed by 6 mm and locked. Each design contributes its average across attempts.",
        16,
        SLATE,
    )
    for i, (group, label, cap) in enumerate(
        (
            ("valid", "Initially passing", 80),
            ("invalid", "Initially failing", 12),
            ("matched", "All matched", 40),
        )
    ):
        x = 239 + 285 * i
        text(x, 98, label, 18, INK, 700)
        text(x + 256, 98, f"0–{cap}%", 15, SLATE, 400, "end")
        for j, (arm, name) in enumerate(
            (("program", "Program"), ("geometry", "Geometry + continuation"))
        ):
            y = 131 + 150 * j
            row = outcomes[arm, group, "model"]
            if not i:
                text(20, y, name, 16, INK, 700)
            text(
                x,
                y,
                f"{row['designs']} designs, {int(row['edits']) // 4} seams",
                15,
                SLATE,
            )
            for k, (m, title, color) in enumerate(
                (
                    ("model", "Model", BLUE),
                    ("lookup", "Lookup", SLATE),
                    ("equal", "Equal", SLATE),
                    ("ratio", "Original ratio", TEAL),
                    ("adapt_model", "Ratio or model", RUST),
                )
            ):
                value = int(outcomes[arm, group, m]["ppm"]) / 1e4
                assert 0 <= value <= cap
                cy = y + 23 * (k + 1)
                if not i:
                    text(35, cy, title, 15, color)
                rect(x, cy - 11, 184, 11, "#E8EFF2")
                rect(x, cy - 11, 184 * value / cap, 11, color)
                text(x + 256, cy, f"{value:.2f}%", 15, color, 600, "end")
    text(
        20,
        430,
        "Scales differ by column. Initially passing and failing seams may occur in the same design.",
        15,
        SLATE,
    )
    text(
        20,
        451,
        "Ratio or model keeps the original ratio if either proposed operation already fits the drawing.",
        15,
        SLATE,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/locked_response.svg").write_bytes(figure().encode())
