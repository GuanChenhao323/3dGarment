"""Draw the matched layout / reader matrix and numerical diagnostics."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, SLATE, TEAL, read


def figure():
    counts = {
        (r["layout"], r["reader"]): int(r["amount"])
        for r in read("visual_cross")
        if r["subset"] == "all"
    }
    limits = {r["set"]: r for r in read("visual_stages") if r["subset"] == "all"}
    names = ("mean", "cells", "vision", "product", "square")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="470" viewBox="0 0 1100 470" role="img" aria-labelledby="title desc">',
        '<title id="title">Does changing the visual comparison recover complete sewing instructions?</title>',
        '<desc id="desc">Rows choose the generator and columns the reader. Each fixed pair recovers at most 76 complete designs. With reference selection the limit is 82. Removing gather value checks on the original predictions raises the count from 75 to 128.</desc>',
        '<rect width="1100" height="470" fill="white"/>',
    ]

    def label(x, y, t, n=17, color=INK, bold=400, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{n}" font-weight="{bold}" fill="{color}" text-anchor="{align}">{escape(str(t))}</text>'
        )

    def box(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(24, 36, "Changing the layout or the instruction reader", 26, INK, 700)
    label(
        24,
        65,
        "Whole designs passing the numerical instruction test among 500 development inputs",
        18,
        SLATE,
    )
    label(24, 113, "Fixed models", 20, INK, 700)
    label(207, 113, "Instruction reader", 17, SLATE)
    label(24, 150, "Layout", 16, SLATE, 700)
    for j, k in enumerate(names):
        label(176 + 88 * j, 150, k.title(), 16, SLATE, 700, "middle")
    for i, k in enumerate(names):
        label(24, 187 + i * 46, k.title(), 17, INK, 700)
        for j, t in enumerate(names):
            v = counts[k, t]
            x, y = 134 + 88 * j, 161 + 46 * i
            c = (
                TEAL
                if v == 76
                else "#B7DEDB"
                if v == 75
                else "#DDEDEB"
                if v >= 70
                else "#F1F4F5"
            )
            box(x, y, 84, 42, c)
            label(x + 42, y + 28, v, 19, "white" if v == 76 else INK, 700, "middle")
    box(604, 96, 1, 300, "#CDDBDF")
    label(641, 113, "Reference diagnostics", 20, INK, 700)
    base = limits["baseline"]
    rows = [
        ("Original Mean predictions", base["original"]),
        ("Best pair chosen per design", limits["cross"]["original"]),
        ("Mean without the ease value check", base["ease"]),
        ("Mean without the gather value check", base["gather"]),
        ("Mean without either value check", base["both"]),
    ]
    for j, (title, v) in enumerate(rows):
        y = 149 + 53 * j
        label(641, y, title, 16, SLATE)
        box(641, y + 9, 360, 10, "#EDF1F3")
        box(641, y + 9, round(360 * int(v) / 140, 2), 10, BLUE if j < 2 else TEAL)
        label(1063, y + 19, v, 19, INK, 700, "end")
    label(
        24,
        430,
        "Each layout is a first prediction. Switching readers preserves every panel and seam partner.",
        17,
        SLATE,
    )
    label(
        24,
        454,
        "The relaxed checks still require correct partners, boundary order, operation types and donor sides.",
        17,
        SLATE,
    )
    return "\n".join([*svg, "</svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper" / "visual_cross.svg").write_bytes(figure().encode())
