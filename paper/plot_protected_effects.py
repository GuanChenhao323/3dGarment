"""Plot paired uncertainty at two resampling levels for the Program drawing."""

from html import escape

from paper.plot_closure_transfer import GREY, INK, LIGHT, ROOT, RUST, TEAL, read

OUT = ROOT / "paper" / "protected_effects.svg"
METRICS = (
    ("broken", "New failures avoided", -1),
    ("directed", "Net seam repairs", 1),
    ("verified", "Verified drawings", 1),
    ("joint", "Joint passes", 1),
)
CONTROL = ("original_emitted", "least_procedure")


def rows():
    def index(name):
        return {
            (v["b"], v["metric"]): v
            for v in read(name)
            if v["a"] == "least_emitted" and v.get("grouping", "sewn") == "sewn"
        }

    groups = index("protection_groups")
    images = index("protect_pairs")
    for b in CONTROL:
        for key, title, sign in METRICS:
            g, x = groups[b, key], images[b, key]
            if g["delta_ppm"] != x["diff_millionths"] or g["groups"] != "262":
                raise ValueError("Contrasts changed")

            def scaled(value, sign=sign):
                return int(value) * sign / 10000

            yield (
                title,
                scaled(g["delta_ppm"]),
                sorted([scaled(x[k]) for k in ("lo", "hi")]),
                sorted([scaled(g[k]) for k in ("lo_ppm", "hi_ppm")]),
            )


def render():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1300" height="878" viewBox="0 0 1300 878" role="img" aria-labelledby="t d">',
        '<title id="t">Protecting seams and exchanging readers on the same Program drawings</title>',
        '<desc id="d">Two paired comparisons with percentile intervals from resampling images and whole target sewing orders. The safeguard improves net repairs but leaves every whole-drawing decision unchanged. The Joint interval touches zero after clustering.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def label(x, y, s, size=19, color=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-weight="{700 if bold else 400}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(x, y, u, v, color=LIGHT, w=1):
        svg.append(
            f'<path d="M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}" stroke="{color}" stroke-width="{w}" />'
        )

    def fmt(q):
        return "0" if q == 0 else f"{q:+.2f}".replace("-", "−")

    def axis(val):
        if not -4 <= val <= 16:
            raise ValueError("Outside chart")
        return 395 + 25 * val

    label(34, 49, "What changes when we protect the original seams?", 34, bold=True)
    label(
        34,
        87,
        "Differences per 100 input images on the same Program drawings. Positive values favor the first method.",
        21,
        GREY,
    )
    records = list(rows())
    for i, header in enumerate(
        (
            "Least rollback versus connected correction, both with Emitted primary",
            "Emitted versus Procedure as primary, both with Least rollback",
        )
    ):
        top = 145 + 338 * i
        label(34, top, header, 24, bold=True)
        label(860, top + 39, "Change", 17, GREY, True, "middle")
        for j, (name, color) in enumerate(
            (("500 images", TEAL), ("262 sewn orders", RUST))
        ):
            label(996 + 180 * j, top + 39, name, 18, color, True, "middle")
        for k in (-4, 0, 4, 8, 12, 16):
            x = axis(k)
            label(x, top + 39, str(k).replace("-", "−"), 16, GREY, False, "middle")
            line(
                x,
                top + 51,
                x,
                top + 287,
                GREY if k == 0 else LIGHT,
                1.7 if k == 0 else 1,
            )
        for j, (title, mean, img, group) in enumerate(records[4 * i : 4 * i + 4]):
            y = top + 79 + j * 60
            label(34, y + 7, title, 20)
            label(860, y + 7, fmt(mean), 20, INK, True, "middle")
            for r, (ci, color) in enumerate(((img, TEAL), (group, RUST))):
                yy = y - 8 + r * 16
                lo, hi = map(axis, ci)
                line(lo, yy, hi, yy, color, 3)
                for a in (lo, hi):
                    line(a, yy - 5, a, yy + 5, color, 2)
                svg.append(
                    f'<circle cx="{axis(mean):.2f}" cy="{yy}" r="5" fill="{color}"/>'
                )
                label(
                    996 + 180 * r,
                    y + 7,
                    f"[{fmt(ci[0])}, {fmt(ci[1])}]",
                    18,
                    color,
                    False,
                    "middle",
                )
        line(34, top + 298, 1264, top + 298)
    label(
        34,
        820,
        "95% paired bootstrap intervals, 10,000 resamples. A sewn order groups targets with the same ordered connections.",
        19,
        GREY,
    )
    label(
        34,
        852,
        "Net repairs subtract new failures. Joint requires verification, instruction recovery and satisfaction of the primary requests.",
        18,
        GREY,
    )
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    OUT.write_bytes(render().encode())
