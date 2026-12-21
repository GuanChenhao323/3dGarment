"""Cross command lists with solved coordinates on the same drawings."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    scores = {
        (r["selector"], r["geometry"], r["label"]): r
        for r in read("placement_execution")
        if r["support"] == "all"
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="944" height="525" viewBox="0 0 944 525" role="img" aria-labelledby="title desc">',
        '<title id="title">How much does executing the predicted requests add?</title>',
        '<desc id="desc">Results for the same 500 designs. On the selected drawings the complete success count goes from 71 to 82 with new declarations and reaches 86 after solving. Geometric verification alone falls from 90 to 89. Free and Direct show the same small increment in full programs.</desc>',
        '<rect width="944" height="525" fill="white"/>',
    ]

    def label(x, y, s, size=16, c=INK, w=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{w}" fill="{c}">{escape(str(s))}</text>'
        )

    def bar(x, y, a, c):
        for v, color in ((100, "#e7edf0"), (int(a), c)):
            svg.append(
                f'<rect x="{x}" y="{y - 13}" width="{v * 1.91:.2f}" height="14" fill="{color}"/>'
            )
        label(x + 201, y, a, 16, c, 700)

    label(24, 36, "How much does executing the requests add?", 26, INK, 700)
    label(
        24,
        65,
        "500 development images per row. Bars show counts from 0 to 100.",
        16,
        SLATE,
    )
    label(24, 103, "A    Drawings selected by predicted requests", 18, INK, 700)
    for x, heading in zip(
        (24, 209, 410, 672),
        ("Solved with", "Reported list", "Geometry verified", "Full program verified"),
        strict=True,
    ):
        label(x, 136, heading, 16, SLATE, 700)
    for j, (g, h, col) in enumerate(
        [
            ("mode", "mode", BLUE),
            ("mode", "program", RUST),
            ("program", "program", TEAL),
            ("program", "mode", SLATE),
        ]
    ):
        y = 168 + 33 * j
        for x, t in [(24, g), (209, h)]:
            label(x, y, "Predicted" if t == "program" else "Mode", 16, col, 700)
        z = scores["program", g, h]
        bar(410, y, z["verified"], col)
        bar(672, y, z["joint"], col)
    svg.append('<path d="M24 290H920" stroke="#b9cdd6"/>')
    label(24, 324, "B    Full programs verified on each drawing source", 18, INK, 700)
    for x, heading, col in [
        (181, "Mode", BLUE),
        (433, "Change list only", RUST),
        (685, "Change list and solve", TEAL),
    ]:
        label(x, 356, heading, 16, col, 700)
    for j, (head, name) in enumerate(
        [("free", "Free"), ("direct", "Direct"), ("program", "Selected")]
    ):
        y = 389 + j * 33
        label(24, y, name, 16, INK, 700)
        for x, g, h, col in [
            (181, "mode", "mode", BLUE),
            (433, "mode", "program", RUST),
            (685, "program", "program", TEAL),
        ]:
            bar(x, y, scores[head, g, h]["joint"], col)
    label(
        24,
        501,
        "Full verification requires the correct list, satisfaction of every request and independent geometric verification.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "shape_execution.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
