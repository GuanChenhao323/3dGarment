"""Draw comparable counts before closure, after closure and after independent grading."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read

NAMES = (
    ("raw", "Raw curves"),
    ("blind", "Blind"),
    ("shift", "Shift"),
    ("procedure", "Procedure"),
    ("emitted", "Emitted"),
    ("direct", "Direct"),
)
COLS = (
    ("sample", "Independent"),
    ("fixed", "Closed"),
    ("full", "Rematched"),
    ("clean", "Clean"),
    ("joint", "Clean + rules"),
)


def figure():
    scores = {r["method"]: r for r in read("balance_closure_scores")}
    assert all(
        r["n"] == "500" and r["generation_rejected"] == "32" for r in scores.values()
    )
    largest = max(int(r[k]) for r in scores.values() for k, _ in COLS)
    xs = [200 + j * 189 for j in range(5)]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="531" viewBox="0 0 1150 531" role="img" aria-labelledby="title desc">',
        '<title id="title">Closed panels and independent rematching</title>',
        '<desc id="desc">Each row gives design counts at five tests of the same length policy. Identities can change after closing a panel or rematching it.</desc>',
        '<rect width="1150" height="531" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def text(x, y, s, size=16, c=INK, bold=False, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{c}" text-anchor="{align}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(
        22,
        34,
        "From independently predicted lengths to closed pattern pieces",
        25,
        INK,
        True,
    )
    text(
        22,
        64,
        "500 development designs per row. Counts can rise or fall as outlines change and references are rematched.",
        17,
        SLATE,
    )
    text(22, 111, "Length policy", 17, INK, True)
    for x, (_, head) in zip(xs, COLS, strict=True):
        text(x, 111, head, 17, INK, True)
    for i, (name, label) in enumerate(NAMES):
        row = scores[name]
        y = 153 + 45 * i
        if i % 2 == 0:
            rect(15, y - 26, 1118, 42, "#F2F6F7")
        text(22, y, label, 17, INK, name in ("emitted", "direct"))
        for j, (key, _) in enumerate(COLS):
            x = xs[j]
            n = int(row[key])
            color = BLUE if j < 3 else TEAL if j == 3 else RUST
            rect(x, y - 14, 115, 14, "#DFE8EB")
            rect(x, y - 14, 115 * n / largest, 14, color)
            text(x + 153, y, n, 18, INK, True, "end")
    rect(22, 412, 1100, 1, "#B7C6CD")
    text(
        22,
        442,
        "Independent and Closed use the original matches. Rematched repeats the 3 mm test with a new assignment.",
        16,
        SLATE,
    )
    text(
        22,
        471,
        "Clean also requires passing the T2 and cutting checks. The final column adds recovery and satisfaction of the",
        16,
        SLATE,
    )
    text(
        22,
        498,
        "original model instructions for every policy. This screen uses no additional endpoint repair.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/balance_closure.svg").write_bytes(figure().encode())
