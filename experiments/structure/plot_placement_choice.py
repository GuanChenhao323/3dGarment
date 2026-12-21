"""Show what changes with the choice of drawing and the executed operation."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    results = {
        (r["selector"], r["rule"]): r
        for r in read("placement_cross")
        if r["support"] == "all"
    }
    heads = {
        r["method"]: r
        for r in read("placement_scores")
        if r["support"] == "all" and r["rule"] == "program"
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="950" height="528" viewBox="0 0 950 528" role="img" aria-labelledby="title desc">',
        '<title id="title">Choosing a drawing and executing its sewing rules</title>',
        '<desc id="desc">Counts over 500 images. The top panel holds execution fixed. The bottom panel holds the drawings fixed. Columns show T2, geometric verification and verification with full program recovery and execution.</desc>',
        '<rect width="950" height="528" fill="white"/>',
    ]

    def label(x, y, s, size=16, c=INK, w=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{w}" fill="{c}">{escape(str(s))}</text>'
        )

    def row(y, s, data, c):
        label(24, y, s, 16, c, 700)
        for j, k in enumerate(("t2", "verified", "joint")):
            a = int(data[k])
            x = 304 + 216 * j
            for v, color in ((160, "#e7edf0"), (a, c)):
                svg.append(
                    f'<rect x="{x}" y="{y - 12}" width="{v * 0.86:.2f}" height="13" fill="{color}"/>'
                )
            label(x + 146, y, a, 16, c, 700)

    label(24, 35, "Which decision changes the outcome?", 25, INK, 700)
    label(
        24,
        65,
        "500 development images. Each bar starts at zero and spans up to 160 designs.",
        16,
        SLATE,
    )
    label(24, 105, "A   Execute predicted rules", 17, INK, 700)
    for x, t in [(304, "T2"), (520, "Verified"), (736, "With full program")]:
        label(x, 105, t, 16, INK, 700)
    row(140, "Free only", heads["free"], SLATE)
    row(173, "Direct only", heads["direct"], SLATE)
    for i, (key, s, c) in enumerate(
        [
            ("shift", "Shifted choices", RUST),
            ("equal", "Choose by equality", BLUE),
            ("mode", "Choose by training mode", BLUE),
            ("program", "Choose by predicted rules", TEAL),
        ]
    ):
        row(206 + 33 * i, s, results[key, "program"], c)
    svg.append('<path d="M24 327H926" stroke="#b9cdd6"/>')
    label(24, 359, "B   Keep the drawings chosen by predicted rules", 17, INK, 700)
    for i, (key, s, c) in enumerate(
        [
            ("equal", "Execute equality", SLATE),
            ("mode", "Execute training mode", BLUE),
            ("program", "Execute predicted rules", TEAL),
        ]
    ):
        row(395 + 34 * i, s, results["program", key], c)
    label(
        24,
        506,
        "The full program adds agreement with independent instructions and satisfaction of the executed requests.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "placement_choice.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
