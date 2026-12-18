"""Compare frozen image proposals and reference-conditioned selection on the same targets."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL


def figure():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="401" viewBox="0 0 1040 401" role="img" aria-labelledby="title desc">',
        '<title id="title">Correct panel graphs among 42 unseen structures</title>',
        '<desc id="desc">The left side compares image-only selection with coverage among up to four choices. The right side supplies one reference family before solving.</desc>',
        '<rect width="1040" height="401" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def text(x, y, value, size=16, color=INK, bold=False):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>'
        )

    def bar(x, y, n, c):
        if n:
            svg.append(
                f'<rect x="{x}" y="{y}" width="{n * 6}" height="18" rx="2" fill="{c}"/>'
            )

    def draw(x, y, n, color):
        bar(x, y - 15, 42, "#EEF2F5")
        bar(x, y - 15, n, color)
        text(x + 265, y, n, 16, color, True)

    text(18, 33, "Correct panel graphs on 42 unseen structures", 24, INK, True)
    text(18, 74, "A   Image proposals", 20, INK, True)
    text(533, 74, "B   With one family of answers supplied", 20, INK, True)
    text(18, 103, "First choice", 16, TEAL, True)
    text(140, 103, "Any of four", 16, BLUE, True)
    text(533, 103, "Open decoder, one constrained choice", 16, SLATE)
    for j, (method, label) in enumerate(
        (("original", "Original"), ("restricted", "Restricted"), ("open", "Open"))
    ):
        y = 145 + j * 74
        text(18, y + 13, label, 17, INK, True)
        first, four = [
            one("factor_crossing_counts", support="novel", method=method, width=k)
            for k in ("first", "four")
        ]
        assert first["n"] == four["n"] == 42 and first["incidence"] <= four["incidence"]
        draw(164, y, first["incidence"], TEAL)
        draw(164, y + 24, four["incidence"], BLUE)
    for j, (method, label) in enumerate(
        (
            ("blind", "None"),
            ("cross", "Crossings"),
            ("inside", "Internal seams"),
            ("presence", "Panel set"),
            ("size", "Set + edge counts"),
            ("degree", "Set + degrees"),
            ("counts", "Set + both counts"),
            ("mask", "Panel masks"),
        )
    ):
        r = (
            one("panel_occupancy_counts", method=method)
            if j >= 3
            else one("crossing_support_reveal", support="novel", method=method)
        )
        assert r["n"] == 42
        if not j:
            assert r["incidence"] == first["incidence"]
        y = 136 + j * 28
        text(533, y, label, 16, INK, True)
        draw(713, y, r["incidence"], RUST if j else TEAL)
    text(
        18,
        365,
        "A reference checks whether any proposal matches. Only the first choice is selected from the image alone.",
        15,
        SLATE,
    )
    text(
        18,
        387,
        "Each intervention in B supplies a different amount of information. All bars span the same 42 designs.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/crossing_factors.svg").write_bytes(figure().encode("utf8"))
