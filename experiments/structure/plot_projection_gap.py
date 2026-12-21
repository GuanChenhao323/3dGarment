"""Separate privileged projection from blind panel selection."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    outcomes = {
        x["method"]: x for x in read("projection_scores") if x["scope"] == "all"
    }
    cause = next(x for x in read("projection_causes") if x["scope"] == "all")
    select = {
        x["selector"]: x
        for x in read("panel_source_scores")
        if x["scope"] == "all" and x["execute"] == "program"
    }
    breakdown = next(
        x
        for x in read("panel_source_breakdown")
        if x["rule"] == "program" and x["search"] == "accepted" and x["stage"] == "mix"
    )
    rows = [
        ("Emitted instructions", outcomes["program"]["joint"], BLUE),
        ("Replace instructions only", cause["attached"], SLATE),
        ("Replace and project", outcomes["declared"]["joint"], TEAL),
        ("Choose a whole drawing", select["whole_program"]["joint"], BLUE),
        ("Choose panel by panel", select["mix_program"]["joint"], TEAL),
    ]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="930" height="452" viewBox="0 0 930 452" role="img" aria-labelledby="title">',
        '<title id="title">Joint verification on 500 development images with and without reference instructions</title>',
        '<rect width="930" height="452" fill="white"/>',
    ]

    def text(x, y, t, size=16, c=INK, w=400):
        out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{c}" font-weight="{w}">{escape(str(t))}</text>'
        )

    def box(x, y, width, height, c):
        out.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{c}"/>'
        )

    text(22, 35, "How many generated patterns pass every check?", 25, INK, 700)
    text(
        22,
        64,
        "Joint successes out of 500 development images. Each comparison starts from its own selector.",
        16,
        SLATE,
    )
    text(
        22,
        104,
        "A    Mode selects the drawing. Only the last two rows use reference instructions.",
        18,
        INK,
        700,
    )
    text(
        22,
        286,
        "B    Program chooses the drawing and executes its own predictions.",
        18,
        INK,
        700,
    )
    for i, (title, value, c) in enumerate(rows):
        y = (140, 175, 210, 322, 357)[i]
        text(23, y, title)
        box(267, y - 14, round(4.6 * int(value), 1), 16, c)
        text(279 + round(4.6 * int(value)), y, value, 18, c, 700)
    text(
        267,
        237,
        f"{cause['solve_gain']} additional designs pass after solving the new instructions.",
        16,
        TEAL,
        700,
    )
    text(
        23,
        400,
        f"Of {breakdown['n']} newly accepted mixtures, {breakdown['unmatched']} lacked a complete stitch match, {breakdown['commands']} had incorrect commands",
        16,
        SLATE,
    )
    text(
        23,
        426,
        f"and {breakdown['joint']} passed independent verification.",
        16,
        RUST,
        700,
    )
    return "\n".join(out + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "projection_gap.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
