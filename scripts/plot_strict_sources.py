"""Compare source and shared selectors with independent and joint outcomes."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, SLATE, TEAL, read

NAMES = (
    ("equal", "Equality"),
    ("procedure", "Training lookup"),
    ("shift", "Rotated"),
    ("emitted", "Predicted"),
    ("ease_floor", "Zero ease"),
)
COLUMNS = (
    ("own", "clean", "Clean"),
    ("common", "clean", "Clean"),
    ("own", "source_joint", "Joint"),
    ("common", "common_joint", "Joint"),
)


def figure():
    rows = {(r["selector"], r["source"]): r for r in read("strict_source_scores")}
    assert len(rows) == 10 and all(
        r["n"] == "500" and r["rejected"] == "32" for r in rows.values()
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="526" viewBox="0 0 1100 526" role="img" aria-labelledby="t d">',
        '<title id="t">Which declaration controls acceptance?</title>',
        '<desc id="d">All rows use the same direct drawing formula. Clean counts test independent geometry. Joint counts also require correct and satisfied acceptance rules.</desc>',
        '<rect width="1100" height="526" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, s, size=16, color=INK, bold=False, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{align}">{escape(str(s))}</text>'
        )

    def bar(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    label(
        24, 34, "Which declarations decide whether to keep the redraw?", 25, INK, True
    )
    label(
        24,
        65,
        "All 500 development inputs count. Each row uses the same formula to draw lengths from its own source.",
        17,
        SLATE,
    )
    label(24, 140, "Drawing source", 17, INK, True)
    for j, (k, _, head) in enumerate(COLUMNS):
        x = 220 + 216 * j
        label(x, 112, head, 18, TEAL if j < 2 else BLUE, True)
        label(x, 140, "Own selector" if k == "own" else "Shared selector", 16, SLATE)
    largest = max(100, max(int(r[f]) for r in rows.values() for _, f, _ in COLUMNS))
    for i, (key, name) in enumerate(NAMES):
        y = 181 + i * 45
        if i % 2 == 0:
            bar(16, y - 27, 1064, 41, "#F2F6F7")
        label(24, y, name, 17, INK, key == "emitted")
        for j, (k, f, _) in enumerate(COLUMNS):
            x = 220 + j * 216
            n = int(rows[k, key][f])
            bar(x, y - 13, 137, 13, "#DFE8EB")
            bar(x, y - 13, n / largest * 137, 13, TEAL if j < 2 else BLUE)
            label(x + 181, y, n, 18, INK, True, "end")
    bar(24, 394, 1046, 1, "#B7C6CD")
    label(
        24,
        424,
        "Own uses the drawing source to choose between the two shapes. Shared uses the predicted program for every row.",
        16,
        SLATE,
    )
    label(
        24,
        455,
        "Clean requires full independent matches, 3 mm compliance, T2 and cutting checks. Joint also requires correct",
        16,
        SLATE,
    )
    label(
        24,
        482,
        "and satisfied selector declarations. Zero ease draws equal lengths while keeping the predicted permission.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/strict_sources.svg").write_bytes(figure().encode())
