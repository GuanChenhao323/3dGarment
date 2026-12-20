"""Rebuild the structural generation figure from the public aggregates."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    scores = {(r["support"], r["method"]): r for r in read("exchanged_counts")}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="365" viewBox="0 0 1000 365" role="img" aria-labelledby="title desc">',
        '<title id="title">Panel graph recovery after exchanging training components</title>',
        '<desc id="desc">Counts are split into three disjoint groups by graph novelty and synthetic training exposure. Bar scales differ by group.</desc>',
        '<rect width="1000" height="365" fill="white"/>',
    ]

    def text(x, y, s, size=15, color=INK, weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(s))}</text>'
        )

    text(24, 34, "Whole panel graphs recovered from images", 24, INK, 700)
    text(
        24,
        62,
        "500 development designs split by graph exposure. Each column uses its own denominator.",
        16,
        SLATE,
    )
    q = scores["novel", "typed"]
    n = int(q["n"])
    hit = int(q["anon_exposed"])
    sizes = [int(scores["all", "typed"]["n"]) - n, hit, n - hit]
    for j, (label, total) in enumerate(
        zip(
            ("Original training", "Exchange only", "Absent from both"),
            sizes,
            strict=True,
        )
    ):
        x = 211 + 262 * j
        text(x, 104, label, 17, INK, 700)
        text(x, 125, f"{total} designs", 14, SLATE)
    for i, (method, label, color) in enumerate(
        [
            ("typed", "Original", SLATE),
            ("transport", "Transport", TEAL),
            ("static", "Static", BLUE),
            ("permuted", "Permuted", RUST),
        ]
    ):
        a = scores["all", method]
        b = scores["novel", method]
        counts = [
            int(a["incidence"]) - int(b["incidence"]),
            int(b["anon_hits"]),
            int(b["incidence"]) - int(b["anon_hits"]),
        ]
        y = 148 + i * 40
        text(24, y + 15, label, 17, INK, 700 if i == 1 else 400)
        for j, (k, total) in enumerate(zip(counts, sizes, strict=True)):
            x = 211 + 262 * j
            for width, fill in ((182, "#e8edef"), (182 * k / total, color)):
                svg.append(
                    f'<rect x="{x}" y="{y}" width="{width:.3f}" height="18" fill="{fill}"/>'
                )
            text(x + 192, y + 15, k, 16, color, 700)
    svg.append('<path d="M24 308H976" stroke="#bdcbd0"/>')
    text(
        24,
        333,
        "Exposure allows panel renaming and preserves stitch multiplicities. All methods use the same groups.",
        15,
        SLATE,
    )
    text(
        24,
        353,
        "A graph hit can still have an incorrect sewing order or operation.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "exchange_results.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
