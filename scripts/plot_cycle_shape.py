"""Trace role recovery and amount support in the aggregate Geometry results."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = {(r["subset"], r["group"], r["reader"]): r for r in read("option_support")}
    a = rows["all", "all", "shape"]
    b = rows["all", "all", "procedure"]
    extra = rows["all", "shape", "shape"]
    n = int(extra["n"])
    assert n == int(a["donor"]) - int(rows["all", "both", "shape"]["n"])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="382" viewBox="0 0 1000 382" role="img" aria-labelledby="title">',
        '<title id="title">Performance at each stage on Geometry and coverage on the Shape-only subset</title>',
        '<rect width="1000" height="382" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=15, col=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def bar(x, y, w, h, c):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="2" fill="{c}"/>'
        )

    bar(508, 16, 1, 350, "#D1DEE4")
    label(18, 31, "A   Correct operations and amounts", 20, INK, 700)
    label(18, 58, "Same 500 images and generated Geometry drawings", 15, SLATE)
    for x, c, t in [(19, TEAL, "Shape"), (144, BLUE, "Procedure")]:
        bar(x, 80, 17, 11, c)
        label(x + 25, 91, t, 15, c, 700)
    for j, (k, t) in enumerate(
        [
            ("order", "Sewing order"),
            ("kind", "Operation type"),
            ("donor", "Donor side"),
            ("chosen", "Within 3 mm"),
        ]
    ):
        y = 116 + j * 48
        label(19, y + 20, t, 16)
        for i, (r, c) in enumerate([(a, TEAL), (b, BLUE)]):
            v = int(r[k])
            bar(161, y + i * 16, 1.4 * v, 12, c)
            label(170 + 1.4 * v, y + i * 16 + 11, v, 14, c, 700)
    label(18, 332, "Each stage requires one consistent correspondence.", 14, SLATE)
    label(18, 355, "Both readers use the same Contour amount estimator.", 14, SLATE)
    label(531, 31, "B   Can other training values help?", 20, INK, 700)
    label(531, 58, f"{n} designs with all donors correct only under Shape", 15, SLATE)
    label(531, 91, "Values available per directed stitch", 15, SLATE, 700)
    for j, (k, name) in enumerate(
        [
            ("chosen", "Predicted amount"),
            ("four", "Best of up to four"),
            ("address", "Any from matched pool"),
            ("global", "Any for this operation"),
        ]
    ):
        y = 124 + 48 * j
        v = int(extra[k])
        c = TEAL if j == 0 else SLATE
        label(531, y + 11, name, 15, INK if not j else SLATE)
        bar(735, y, 196, 14, "#E8EEF1")
        bar(735, y, 196 * v / n, 14, c)
        label(970, y + 12, v, 16, c, 700, "end")
    label(531, 332, "Only the first row uses autonomous predictions.", 14, RUST, 700)
    label(531, 355, "The other rows allow reference-guided selection.", 14, SLATE)
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/cycle_shape.svg").write_bytes(figure().encode())
