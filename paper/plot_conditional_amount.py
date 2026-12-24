"""Plot the registered image test and supplementary projection at fixed addresses."""

import math
from html import escape

from paper.plot_closure_transfer import GREY, INK, LIGHT, ROOT, RUST, TEAL, read

OUT = ROOT / "paper" / "conditional_amount.svg"


def render():
    rows = []
    groups = (("Cells", "conditional_cells"), ("Projected", "conditional_amount"))
    for label, stem in groups:
        errs = {r["control"]: r for r in read(stem + "_errors")}
        support = next(
            r
            for r in read(stem + "_support")
            if r["group"] == "all" and r["arm"] == "image"
        )
        if any(
            (r["n"], r["seams"], r["orders"]) != ("70", "374", "33")
            for r in errs.values()
        ):
            raise ValueError("Unexpected group")
        for k, short in (
            ("geometry", "Geometry"),
            ("rotated", "Rotated"),
            ("original", "Original"),
        ):
            r = errs[k]
            rows.append(
                (
                    label,
                    short,
                    *(
                        int(r[t]) / 1e6
                        for t in ("delta_nm", "cluster_lo_nm", "cluster_hi_nm")
                    ),
                    support,
                )
            )

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1310" height="600" viewBox="0 0 1310 600" role="img" aria-labelledby="title desc">',
        '<title id="title">Image evidence and gather accuracy</title>',
        '<desc id="desc">Paired mean request error differences on 70 images and 3 mm hit gains and losses over Geometry on 374 gathers.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, v, size=19, c=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{w}" fill="{c}" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    def line(x, y, a, b, c=LIGHT, w=1.3):
        svg.append(f'<path d="M{x} {y} L{a} {b}" stroke="{c}" stroke-width="{w}"/>')

    text(30, 45, "A   Does the image lower mean request error?", 27, INK, 700)
    text(30, 81, "Image minus control, in mm across 70 designs", 20, GREY)
    text(862, 45, "B   Which seams change?", 27, INK, 700)
    text(862, 81, "3 mm hits relative to Geometry", 20, GREY)
    text(862, 110, "374 correctly directed gathers", 20, GREY)
    line(836, 25, 836, 495)
    limit = max(3, math.ceil(max(abs(v) for row in rows for v in row[3:5]) / 2))

    def x(v):
        return 536 + v * 91 / limit

    for i in range(-2, 3):
        p = x(i * limit)
        line(p, 131, p, 435, GREY if not i else LIGHT, 1.8 if not i else 1.0)
        text(p, 460, str(i * limit).replace("-", "−"), 17, GREY, 400, "middle")
    text(30, 134, "Feature", 17, GREY, 700)
    text(177, 134, "Control", 17, GREY, 700)
    text(777, 134, "Mean", 17, GREY, 700, "middle")
    line(28, 148, 806, 148)
    line(28, 288, 806, 288)
    for i, (label, control, d, lo, hi, counts) in enumerate(rows):
        y = 178 + 45 * i + 15 * (i // 3)
        col = TEAL if hi < 0 else RUST if lo > 0 else INK
        if i % 3 == 0:
            text(30, y + 6, label, 20, INK, 700)
            idx = i // 3
            v = 184 + idx * 158
            text(862, v, label, 20, INK, 700)
            for j, (key, name, c) in enumerate(
                (("gained", "Gained", TEAL), ("lost", "Lost", RUST))
            ):
                num = int(counts[key])
                yy = v + 40 + j * 38
                text(862, yy, name, 19, c)
                width = (
                    235
                    * num
                    / max(
                        1,
                        max(
                            int(row[-1][k]) for row in rows for k in ("gained", "lost")
                        ),
                    )
                )
                line(952, yy - 6, 952 + width, yy - 6, c, 17)
                text(952 + width + 13, yy, num, 19, c, 700)
        text(177, y + 6, control, 19)
        line(x(lo), y, x(hi), y, col, 3)
        for h in (lo, hi):
            line(x(h), y - 6, x(h), y + 6, col, 2)
        svg.append(f'<circle cx="{x(d)}" cy="{y}" r="6" fill="{col}"/>')
        text(777, y + 6, f"{d:+.2f}".replace("-", "−"), 19, col, 700, "middle")
    text(354, 493, "Lower error", 17, TEAL, 700)
    text(718, 493, "Higher error", 17, RUST, 700, "end")
    line(28, 511, 1282, 511)
    text(
        30,
        547,
        "A   Intervals resample the 33 target orders. Each image has equal weight regardless of its gather count.",
        19,
    )
    text(
        30,
        579,
        "B   Each gather counts once. A smaller average error need not move a request inside the 3 mm tolerance.",
        19,
    )
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    OUT.write_bytes(render().encode())
