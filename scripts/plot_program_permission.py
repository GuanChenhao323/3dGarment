"""Contrast independent length acceptance with editing permissions."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    lengths = {r["method"]: r for r in read("direct_balance_scores")}
    edits = {
        r["method"]: r
        for r in read("program_ease_edit_scores")
        if r["parent"] == "equal"
    }
    assert lengths["emitted"]["both_sets"] == lengths["ease_floor"]["both_sets"]
    assert all(r["available"] == "59" and r["edits"] == "888" for r in edits.values())
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 505" width="1140" height="505" role="img" aria-labelledby="title desc">',
        '<title id="title">Agreement in length and permission to edit</title>',
        '<desc id="desc">Drawing no excess recovers ten more length sets without changing joint instruction recovery. Keeping predicted ease during editing prevents 35 misses and introduces 11 false approvals.</desc>',
        '<rect width="1140" height="505" fill="white"/><g font-family="Arial, sans-serif">',
    ]

    def text(x, y, label, size=16, fill=INK, bold=False, align="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{fill}" text-anchor="{align}">{escape(str(label))}</text>'
        )

    def rect(x, y, w, h, c):
        if w:
            parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(26, 36, "Length agreement and permission to edit", 26, INK, True)
    text(
        26,
        65,
        "A sewn edge can match its partner even when its drafting rule allows additional fabric.",
        17,
        SLATE,
    )
    rect(567, 96, 1, 311, "#C1D0D9")
    text(26, 116, "A    Independent length predictions", 20, INK, True)
    text(26, 142, "Complete sets across 500 development designs", 16, SLATE)
    text(596, 116, "B    Decisions on the same proposed edits", 20, INK, True)
    text(596, 142, "888 attempts on 59 verified equality projections", 16, SLATE)
    for x, c, s in [
        (26, TEAL, "Lengths and rules"),
        (226, "#9DB6C6", "Lengths alone"),
        (596, BLUE, "Missed valid edits"),
        (801, RUST, "False approvals"),
    ]:
        rect(x, 167, 13, 13, c)
        text(x + 20, 179, s, 15, SLATE)
    for i, (key, label) in enumerate(
        [
            ("equal", "All equal"),
            ("procedure", "Lookup"),
            ("emitted", "Emitted"),
            ("ease_floor", "Draw zero ease"),
        ]
    ):
        r = lengths[key]
        a, b = int(r["both_sets"]), int(r["length_only"])
        y = 222 + i * 49
        text(26, y, label, 16, INK, i >= 2)
        rect(175, y - 19, a * 3.75, 25, TEAL)
        rect(175 + a * 3.75, y - 19, b * 3.75, 25, "#9DB6C6")
        text(184, y, a, 16, "white", True)
        text(185 + (a + b) * 3.75, y, a + b, 16, INK, True)
    for i, (key, label) in enumerate(
        [
            ("emitted_plain", "Suppress ease"),
            ("flipped", "Reverse donor"),
            ("procedure", "Lookup"),
            ("emitted", "Emitted"),
        ]
    ):
        r = edits[key]
        a, b = int(r["miss"]), int(r["false"])
        y = 222 + i * 49
        text(596, y, label, 16, INK, i == 3)
        rect(742, y - 19, a * 6.5, 25, BLUE)
        rect(742 + a * 6.5, y - 19, b * 6.5, 25, RUST)
        text(742 + a * 3.25, y, a, 16, "white", True, "middle")
        if b:
            text(742 + a * 6.5 + b * 3.25, y, b, 16, "white", True, "middle")
        text(751 + 6.5 * (a + b), y, a + b, 16, INK, True)
    rect(26, 408, 1086, 1, "#C1D0D9")
    text(26, 442, "Drawing zero ease keeps the predicted permission.", 17, INK, True)
    text(
        26, 471, "Ten more length sets pass, with no gain in rule recovery.", 16, SLATE
    )
    text(596, 442, "Suppressing ease removes that permission.", 17, INK, True)
    text(
        596,
        471,
        "Keeping it prevents 35 misses but adds 11 false approvals.",
        16,
        SLATE,
    )
    return "\n".join([*parts, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/program_permission.svg").write_bytes(figure().encode())
