"""Inspect class-specific errors and numerical transfer on supplied seams."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    z = {
        r["truth"]: r
        for r in read("supplied_roles_confusion")
        if r["subset"] == "novel" and r["method"] == "adjacent"
    }
    kinds = ["seam_equal", "ease", "gather"]
    labels = ["Equal", "Ease", "Gather"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="450" viewBox="0 0 1060 450" role="img" aria-labelledby="t d">',
        '<title id="t">Which seam types are confused on 42 unfamiliar graphs?</title>',
        '<desc id="d">Rows are true seam types. Each cell shows the number predicted and the percentage of its row. The last column counts numerical matches under a fixed edge identity.</desc>',
        '<rect width="1060" height="450" fill="white"/>',
    ]

    def label(x, y, t, n=17, color=INK, bold=400, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{n}" font-weight="{bold}" fill="{color}" text-anchor="{align}">{escape(str(t))}</text>'
        )

    def box(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(24, 35, "Which seam types are confused on unfamiliar graphs?", 26, INK, 700)
    label(
        24,
        65,
        "42 designs with the correct layout supplied. Each row uses all seams of one reference type.",
        18,
        SLATE,
    )
    label(24, 117, "Reference", 17, SLATE, 700)
    for j, t in enumerate(labels):
        label(295 + 180 * j, 117, "Predict " + t.lower(), 17, SLATE, 700, "middle")
    label(902, 117, "Numerical hit", 17, SLATE, 700, "middle")
    for i, k in enumerate(kinds):
        row = z[k]
        n = int(row["seams"])
        y = 130 + 80 * i
        label(24, y + 31, labels[i], 21, INK, 700)
        label(24, y + 55, f"{n:,} seams", 16, SLATE)
        for j, p in enumerate(kinds):
            v = int(row[p])
            fill = "#E5F4F1" if j == i else "#FFF0E9" if 3 * v >= n else "#F2F5F7"
            color = TEAL if j == i else RUST if 3 * v >= n else INK
            x = 208 + 180 * j
            box(x, y, 174, 74, fill)
            label(x + 87, y + 32, f"{v:,}", 22, color, 700, "middle")
            label(x + 87, y + 56, f"{100 * v / n:.1f}%", 16, color, 400, "middle")
            box(x, y + 70, round(174 * v / n, 2), 4, color)
        v = int(row["amount"])
        label(902, y + 32, f"{v:,} / {n:,}", 22, BLUE, 700, "middle")
        label(902, y + 56, f"{100 * v / n:.1f}%", 16, BLUE, 400, "middle")
    label(
        24,
        399,
        "A numerical hit requires the correct type, direction and request at the 3 mm tolerance.",
        17,
        SLATE,
    )
    label(
        24,
        426,
        "Counts are per seam. The Adjacent reader recovered every numerical request on 2 of the 42 designs.",
        17,
        INK,
    )
    return "\n".join([*svg, "</svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper" / "supplied_roles.svg").write_bytes(figure().encode())
