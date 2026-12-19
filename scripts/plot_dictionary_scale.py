"""Display attainable complete instructions under each independent permission."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    def values(tag, mode):
        (rr,) = [
            r
            for r in read("typed_dictionary_numbers")
            if r["support"] == tag and r["mode"] == mode
        ]
        (cover,) = [
            r
            for r in read("compact_command_capacity")
            if r["support"] == tag and r["mode"] == mode and r["width"] == "8"
        ]
        g = {
            r["policy"]: r["available"]
            for r in read("dictionary_scale")
            if r["support"] == tag and r["mode"] == mode
        }
        return list(
            map(
                int,
                (
                    rr["median"],
                    cover["cover"],
                    rr["vector"],
                    g["bits3"],
                    g["bits5"],
                    g["shared"],
                    rr["range"],
                ),
            )
        )

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 976 412" width="976" height="412" role="img" aria-labelledby="title">',
        '<title id="title">Reference-assisted coverage under numerical restrictions for unfamiliar and all designs</title>',
        '<rect width="976" height="412" fill="white"/>',
        '<g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, size=15, col=INK, w=400):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{w}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(
        18, 29, "How many complete programs can the vocabulary express?", 21, INK, 700
    )
    label(
        18,
        54,
        "The reference selects panel assignments and commands. Counts measure capacity before drawing coordinates.",
        15,
        SLATE,
    )
    label(18, 97, "Allowed amounts", 16, INK, 700)
    labels = [
        "One median vector",
        "Up to 8 training choices*",
        "All training vectors*",
        "One scale, 3 bits",
        "One scale, 5 bits",
        "One continuous scale",
        "Independent ranges",
    ]
    for i, t in enumerate(labels):
        y = 133 + i * 32 + (i // 3) * 12
        if i in (3, 6):
            rect(18, y - 29, 932, 1, "#D6E1E8")
        label(18, y, t)
    for x, span, tag, mode, n, title in (
        (256, 171, "novel", "sewn", 42, "New graphs"),
        (496, 171, "novel", "exact", 42, "New graphs"),
        (736, 171, "all", "exact", 500, "All designs"),
    ):
        label(x, 86, title + " / " + str(n), 16, INK, 700)
        label(
            x, 105, "Sewn edges only" if mode == "sewn" else "Full boundary", 14, SLATE
        )
        for i, v in enumerate(values(tag, mode)):
            y = 133 + i * 32 + (i // 3) * 12
            color = (RUST, BLUE, BLUE, TEAL, TEAL, TEAL, SLATE)[i]
            rect(x, y - 12, span, 13, "#EDF2F5")
            rect(x, y - 12, round(span * v / n, 2), 13, color)
            label(x + span + 8, y, v, 15, color, 700)
    label(
        18,
        393,
        "* Includes the median. The eight-choice menu uses training coverage. Bit counts refer only to the scale within a class.",
        14,
        SLATE,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "dictionary_scale.svg").write_bytes(figure().encode("utf8"))
