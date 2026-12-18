"""Compare ordinal decisions with numerical precision and coverage of complete designs."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="554" viewBox="0 0 1060 554" role="img" aria-labelledby="title desc">',
        '<title id="title">Relative order, absolute precision and complete correspondence</title>',
        '<desc id="desc">Results on 34 disjoint matched pairs and their 68 individual endpoints. The bottom row reports reference-assisted structural ceilings for 303 designs.</desc>',
        '<rect width="1060" height="554" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, size=16, c=INK, b=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{700 if b else 400}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c):
        if w:
            svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(18, 32, "A   Which gather is stronger?", 21, INK, True)
    label(667, 32, "B   Within 3 mm", 21, INK, True)
    label(18, 58, "34 disjoint image pairs at repeated stitch addresses", 16, SLATE)
    label(667, 58, "68 individual requests from these pairs", 16, SLATE)
    for x, s, c in (
        (200, "Correct", TEAL),
        (315, "Tie", "#C9D4DA"),
        (390, "Reversed", RUST),
    ):
        rect(x, 80, 13, 13, c)
        label(x + 20, 92, s, 14)
    label(671, 92, "0", 14, SLATE)
    label(918, 92, "68", 14, SLATE, False, "end")
    for i, (m, title) in enumerate(
        (
            ("emitted", "Program emission"),
            ("geometry", "Generated lengths"),
            ("shuffled", "Rotated log model"),
            ("log", "Image log model"),
            ("image", "Image hit model"),
        )
    ):
        z = one("gather_order_pairs", support="strict", method=m)
        assert z["win"] + z["tie"] + z["loss"] == z["pairs"] == 34
        y = 128 + i * 41
        label(18, y, title, 16)
        x = 200
        for key, col in (("win", TEAL), ("tie", "#C9D4DA"), ("loss", RUST)):
            w = z[key] * 12
            rect(x, y - 18, w, 25, col)
            if w:
                label(
                    x + w / 2,
                    y,
                    z[key],
                    15,
                    INK if key == "tie" else "white",
                    True,
                    "middle",
                )
            x += w
        rect(672, y - 18, 244, 25, "#EDF2F5")
        rect(672, y - 18, 244 * z["hits"] / 68, 25, BLUE)
        label(934, y, f"{z['hits']} / 68", 16, BLUE, True)
    rect(18, 321, 1022, 1, "#CFDCE3")
    label(
        18,
        356,
        "C   Can the original contours support the required stitches?",
        21,
        INK,
        True,
    )
    label(
        18,
        383,
        "303 designs with nonmodal gathers. A reference may choose either drawing and reassign contacts.",
        16,
        SLATE,
    )
    v = next(
        r
        for r in read("gather_loss_stages")
        if r["arm"] == "either" and r["support"] == "nonmodal"
    )
    for i, (key, title) in enumerate(
        (
            ("complete", "Original correspondence"),
            ("partners", "Change partners"),
            ("positions", "Move contacts, keep count"),
            ("count", "Also change stitch count"),
        )
    ):
        y = 420 + i * 34
        n = int(v[key])
        label(18, y, title, 16)
        rect(280, y - 16, 606, 20, "#EDF2F5")
        rect(280, y - 16, 2 * n, 20, SLATE if i else BLUE)
        label(904, y, f"{n} / 303", 16, INK, True)
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/gather_order.svg").write_bytes(figure().encode())
