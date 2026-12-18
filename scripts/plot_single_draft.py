"""Show the paired wins and losses at each endpoint of the single-draft experiment."""

from html import escape
from pathlib import Path

from plot_contour_audit import INK, RUST, SLATE, TEAL, read

ROWS = (
    ("incidence", "Panel graph"),
    ("exact", "Signed contour"),
    ("complete", "Complete match"),
    ("verified", "Verified"),
    ("joint", "Joint success"),
)
COLS = (
    ("program", "Program draft"),
    ("geometry", "Geometry draft"),
    ("shift", "Shifted Program"),
)
OUT = Path(__file__).resolve().parents[1] / "paper/single_draft.svg"


def figure():
    base = {
        r["method"]: r for r in read("single_draft_scores") if r["support"] == "all"
    }
    pairs = {
        (r["left"], r["metric"]): (int(r["gain"]), int(r["loss"]))
        for r in read("single_draft_pairs")
        if r["right"] == "joint"
    }
    peak = max(t for k, _ in COLS for m, _ in ROWS for t in pairs[k, m])
    step = 84 / max(peak, 1)
    buf = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="422" viewBox="0 0 1150 422" role="img" aria-labelledby="title desc">',
        '<title id="title">Paired effects of guiding a pattern generator with one draft</title>',
        '<desc id="desc">Relative to unguided Joint, losses extend left and gains right. Each row is scored independently on the same 500 development images.</desc>',
        '<rect width="1150" height="422" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, text, size=16, color=INK, bold=False, anchor="start"):
        weight = 700 if bold else 400
        buf.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(text))}</text>'
        )

    def rect(x, y, w, h, col):
        buf.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{col}"/>'
        )

    label(18, 31, "Local guidance from a single generated draft", 23, INK, True)
    label(
        18,
        57,
        "500 development images   /   Each row compares one outcome with unguided Joint",
        16,
        SLATE,
    )
    for x, c, s in [(830, RUST, "Lost"), (918, TEAL, "Gained"), (1030, INK, "Net")]:
        rect(x, 20, 13, 13, c)
        label(x + 20, 33, s, 16, c, True)
    label(18, 95, "Outcome", 17, SLATE, True)
    label(216, 95, "Joint", 17, SLATE, True, "end")
    for j, (m, title) in enumerate(ROWS):
        y = 136 + 52 * j
        if j % 2 == 0:
            rect(8, y - 27, 1134, 46, "#F1F5F6")
        label(18, y, title, 17, INK, True)
        label(216, y, base["joint"][m], 17, SLATE, True, "end")
    for i, (k, title) in enumerate(COLS):
        x = 362 + 303 * i
        label(x + 12, 95, title, 18, INK, True, "middle")
        for j, (m, _) in enumerate(ROWS):
            y = 136 + 52 * j
            gain, loss = pairs[k, m]
            net = gain - loss
            if net != int(base[k][m]) - int(base["joint"][m]):
                raise ValueError("Inconsistent paired outcomes")
            rect(x - step * loss, y - 16, step * loss, 18, RUST)
            rect(x, y - 16, step * gain, 18, TEAL)
            rect(x - 0.75, y - 21, 1.5, 28, "#78909C")
            label(round(x - step * loss - 7), y - 1, loss, 16, RUST, True, "end")
            label(round(x + step * gain + 7), y - 1, gain, 16, TEAL, True)
            label(x + 159, y - 1, f"{net:+d}" if net else "0", 17, INK, True, "end")
    label(
        18,
        404,
        "Counts are paired by design. A gain at one stage need not be a gain at another. All arms use the same Separate rule reader.",
        15,
        SLATE,
    )
    return "\n".join([*buf, "</g></svg>", ""])


if __name__ == "__main__":
    OUT.write_text(figure(), encoding="utf8", newline="\n")
