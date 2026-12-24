"""Show why length agreement alone can understate a numerical error."""

from html import escape

from paper.plot_closure_transfer import GREY, INK, LIGHT, ROOT, RUST, TEAL, read

OUT = ROOT / "paper" / "gather_separation.svg"


def render():
    flow = next(r for r in read("gather_separation_flow") if r["group"] == "separated")
    n = int(flow["n"])
    if n <= 0:
        raise ValueError("Empty reference stratum")
    steps = [("Designs", n)]
    for field, name in (
        ("order", "Sewn order"),
        ("located", "Placement"),
        ("sites", "Gather sites"),
        ("sides", "Donor sides"),
        ("amounts", "Amounts"),
        ("combined", "All checks"),
    ):
        steps.append((name, steps[-1][1] - int(flow[field + "_lost"])))
    if steps[-1][1] != int(flow["pass_all"]) or any(v < 0 for _, v in steps):
        raise ValueError("Inconsistent sequential counts")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1300" height="584" viewBox="0 0 1300 584" role="img" aria-labelledby="t d">',
        '<title id="t">When are two gathering ratios distinguishable?</title>',
        '<desc id="d">Allowed donor lengths for three ratios, then counts passing successive checks on designs requiring a different amount from 1.10 at their target receiver length.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def label(x, y, content, size=20, color=INK, bold=False, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(content))}</text>'
        )

    def rect(x, y, w, h, color):
        if w > 0:
            lines.append(
                f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>'
            )

    label(28, 46, "A   Acceptable donor lengths", 28, INK, True)
    label(28, 86, "Example with a 100 mm receiver and 3 mm tolerance", 20, GREY)
    label(678, 46, "B   Designs separated from 1.10", 28, INK, True)
    label(678, 86, "Remaining designs after each check, in order", 20, GREY)
    rect(645, 20, 1.5, 444, LIGHT)

    def scale(x):
        return 125 + 15 * (x - 100)

    for x in range(100, 131, 5):
        rect(scale(x), 127, 1, 224, LIGHT)
        label(scale(x), 382, x, 18, GREY, False, "middle")
    lo = scale(97 * 1.14)
    hi = scale(103 * 1.10)
    rect(lo, 169, hi - lo, 56, "#D7EEEB")
    for j, (ratio, color) in enumerate(((1.10, INK), (1.14, TEAL), (1.25, RUST))):
        y = 158 + 78 * j
        a, b = 97 * ratio, 103 * ratio
        label(28, y + 7, f"{ratio:.2f}", 22, color, True)
        rect(scale(a), y - 11, scale(b) - scale(a), 22, color)
        label(
            (scale(a) + scale(b)) / 2,
            y - 20,
            f"{a:.2f} – {b:.2f}",
            17,
            color,
            True,
            "middle",
        )
    label(350, 421, "Donor length (mm)", 19, INK, False, "middle")
    label(28, 460, "1.14 overlaps 1.10. The 1.25 interval is disjoint.", 19, GREY)
    for j, (name, value) in enumerate(steps):
        y = 138 + 50 * j
        label(678, y + 7, name, 20)
        rect(844, y - 11, 339, 22, "#EDF2F3")
        rect(844, y - 11, 339 * value / n, 22, INK if j == 0 else TEAL)
        label(1260, y + 7, value, 21, INK, True, "end")
    rect(28, 489, 1240, 1.5, LIGHT)
    label(
        28,
        525,
        "B uses each target receiver length. Placement requires an overall sewn endpoint RMS of at most 20 mm.",
        20,
    )
    label(
        28,
        559,
        "The final check also requires passing cuts and target residuals on the same drawing before projection.",
        20,
    )
    return "\n".join([*lines, "</svg>", ""])


if __name__ == "__main__":
    OUT.write_bytes(render().encode())
