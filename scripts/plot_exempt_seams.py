"""Show full denominators beside the two disjoint types of original T2 gains."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL

ROWS = (
    ("equal", "Equal"),
    ("ratio", "Length ratio"),
    ("lookup_mask", "Lookup · mask"),
    ("procedure", "Lookup · full"),
    ("mask", "Emitted · mask"),
    ("add_ease", "Mask + ease"),
    ("add_gather", "Mask + gathers"),
    ("emitted", "Emitted · full"),
)


def figure():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="522" viewBox="0 0 1080 522" role="img" aria-labelledby="title desc">',
        '<title id="title">Do full instructions add to binary exemptions?</title>',
        '<desc id="desc">T2 and verification counts for eight projections on the same Program drawings. The last columns show T2 in two subsets selected by comparing Emitted with Equal.</desc>',
        '<rect width="1080" height="522" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, size=16, c=INK, b=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{anchor}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c):
        if w:
            svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(
        20, 35, "One generated drawing, eight ways to handle its seams", 24, INK, True
    )
    label(20, 68, "All 500 development inputs", 19, INK, True)
    label(736, 68, "T2 on the 22 original gains", 19, INK, True)
    for x, t, c in (
        (190, "T2 passes", BLUE),
        (458, "Verified designs", TEAL),
        (736, "Stationary", RUST),
        (909, "Active", RUST),
    ):
        label(x, 103, t, 16, c, True)

    def draw(x, y, w, v, n, c, show=False):
        if not 0 <= v <= n:
            raise ValueError("Out of scale")
        rect(x, y - 14, w, 17, "#EBF0F3")
        rect(x, y - 14, w * v / n, 17, c)
        label(x + w + 10, y, f"{v} / {n}" if show else v, 16, c, True)

    for i, (key, name) in enumerate(ROWS):
        y = 137 + i * 39
        if i in (2, 4):
            rect(20, y - 27, 1030, 1, "#CBD9E1")
        label(20, y, name, 16, INK, key in ("emitted", "procedure"))
        r = one("exempt_scores", method=key)
        assert r["n"] == 500
        draw(190, y, 206, r["t2"], 125, BLUE)
        draw(458, y, 206, r["verified"], 125, TEAL)
        for x, s, n in ((736, "stationary", 16), (909, "active", 6)):
            t = one("exempt_original", method=key, support=s)
            assert t["n"] == n
            draw(x, y, 82, t["t2"], n, RUST, True)
    rect(715, 84, 1, 340, "#CBD9E1")
    label(
        20,
        454,
        "Both left scales run from 0 to 125 designs. Mask keeps only predicted equalities. Full executes all instructions.",
        15,
        SLATE,
    )
    label(
        20,
        480,
        "Right columns select cases where Emitted full passed and Equal failed. Stationary means no vertex moved under",
        15,
        SLATE,
    )
    label(
        20,
        502,
        "Emitted full. Active means a failing design passed after movement. The independent checker always tests all joins.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/exempt_seams.svg").write_bytes(figure().encode("utf8"))
