"""Plot S207 paired changes and the initial-match decomposition."""

from html import escape

from paper.plot_closure_transfer import GREY, INK, LIGHT, ROOT, RUST, TEAL, read

OUT = ROOT / "paper" / "projected_match_effects.svg"


def render():
    pairs = {
        r["metric"]: r
        for r in read("projected_closure_pairs")
        if r["group"] == "all" and r["arm"] == "predicted" and r["control"] == "equal"
    }
    cases = {r["initial_match"]: r for r in read("projected_match_effects")}
    groups = [
        ("Both", ["both"]),
        ("Only one", ["predicted", "equal"]),
        ("Neither", ["neither"]),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1340" height="564" viewBox="0 0 1340 564" role="img" aria-labelledby="title desc">',
        '<title id="title">Independent checks disagree after projection</title>',
        '<desc id="desc">Predicted versus Equal on 500 images. Verification improves, but T2 falls. Most T2 losses occur when neither drawing completely matches the target.</desc>',
        '<rect width="1340" height="564" fill="white"/>',
    ]

    def label(x, y, s, size=18, c=INK, w=400, pos="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{pos}" fill="{c}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{w}">{escape(str(s))}</text>'
        )

    def line(x, y, u, v, c=LIGHT, w=1):
        svg.append(
            f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}" fill="none"/>'
        )

    def rect(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def axis(z):
        return 500 + 14 * z

    label(35, 47, "Predicted gathers versus equal lengths", 30, INK, 700)
    label(
        35,
        80,
        "500 development images    /    Full construction and projection    /    Paired differences",
        19,
        GREY,
    )
    line(35, 101, 1305, 101)
    label(35, 140, "A    Change in pass rate", 23, INK, 700)
    label(35, 170, "Percentage points with 95% bootstrap intervals", 18, GREY)
    line(729, 129, 729, 465)
    label(760, 140, "B    T2 outcomes by complete match", 23, INK, 700)
    label(760, 170, "Number of images with a change in T2 status", 18, GREY)
    for v in (-20, -15, -10, -5, 0, 5, 10):
        x = axis(v)
        line(x, 203, x, 425, INK if v == 0 else LIGHT, 1.4 if v == 0 else 1)
        label(x, 451, str(v).replace("-", "−"), 16, GREY, 400, "middle")
    for i, (k, name) in enumerate(
        (
            ("signed_verified", "Signed verified"),
            ("signed_joint", "Signed Joint"),
            ("t2", "T2"),
        )
    ):
        r = pairs[k]
        delta = int(r["delta_ppm"]) / 1e4
        y = 238 + 74 * i
        label(35, y - 3, name, 19, INK, 700)
        label(35, y + 21, f"{delta:+.1f} pp".replace("-", "−"), 18, GREY)
        for shift, prefix, c in ((-9, "", TEAL), (9, "cluster_", RUST)):
            a, b = (axis(int(r[prefix + u]) / 1e4) for u in ("lo", "hi"))
            line(a, y + shift, b, y + shift, c, 3)
            for x in (a, b):
                line(x, y + shift - 5, x, y + shift + 5, c, 2)
            svg.append(
                f'<circle cx="{axis(delta)}" cy="{y + shift}" r="5" fill="{c}"/>'
            )
    x = 1143
    line(x, 203, x, 425, INK, 1.4)
    for i, (name, keys) in enumerate(groups):
        n, l, h = [
            sum(int(cases[a][k]) for a in keys) for k in ("n", "t2_loss", "t2_gain")
        ]
        y = 238 + 74 * i
        label(760, y - 3, name, 19, INK, 700)
        label(760, y + 20, f"n = {n}", 17, GREY)
        if l:
            rect(x - l * 3.15, y - 11, l * 3.15, 22, RUST)
        if h:
            rect(x, y - 11, h * 3.15, 22, TEAL)
        label(x - l * 3.15 - 9, y + 6, l, 18, RUST, 700, "end")
        label(x + h * 3.15 + 9, y + 6, h, 18, TEAL, 700)
    label(760, 451, "Groups depend on both generated drawings.", 17, GREY)
    for x, c, t in (
        (35, TEAL, "By image"),
        (187, RUST, "By signed order"),
        (760, RUST, "Losses"),
        (899, TEAL, "Gains"),
    ):
        rect(x, 483, 15, 15, c)
        label(x + 23, 497, t, 17)
    label(
        35,
        540,
        "Signed verification requires complete initial correspondence. T2 also scores drawings with missing reference stitches.",
        18,
        GREY,
    )
    return "\n".join([*svg, "</svg>"]) + "\n"


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8", newline="\n")
