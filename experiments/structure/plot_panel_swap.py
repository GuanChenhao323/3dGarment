"""Show the effect of the exchange penalty against both controls."""

from html import escape

from experiments.structure.plot_incident import BLUE, INK, NOTE, ROOT, TEAL, load

TARGET = ROOT / "paper/panel_swap.svg"


def rows():
    first = load("panel_swap_pairs")
    final = load("panel_swap_outcome_pairs")
    seq = []
    for source, metric, label in (
        (first, "complete", "Complete initial match"),
        (first, "full_rule", "All commands correct"),
        (final, "verified", "Verified geometry"),
        (final, "joint", "Joint success"),
    ):
        for k in ("point", "coupled"):
            (r,) = [
                v
                for v in source
                if v["arm"] == "swap" and v["control"] == k and v["metric"] == metric
            ]
            if int(r["groups"]) != 325:
                raise ValueError("Group drift")
            seq.append(
                (
                    label,
                    k.title(),
                    int(r["higher"]),
                    int(r["lower"]),
                    *[int(r[key]) / 1e4 for key in ("delta", "lo", "hi")],
                )
            )
    return seq


def render():
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="578" viewBox="0 0 1120 578" role="img" aria-labelledby="title desc">',
        '<title id="title">Swap compared with its matched control and the original generator</title>',
        '<desc id="desc">Gains and losses on the same 500 designs. Whiskers show paired confidence intervals, resampled by reference contour group.</desc>',
        '<rect width="1120" height="578" fill="white"/>',
        '<g font-family="Arial,Helvetica,sans-serif">',
    ]

    def text(x, y, t, size=16, color=INK, bold=False, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{align}">{escape(str(t))}</text>'
        )

    def line(x, y, u, v, color, w=1):
        out.append(
            f'<path d="M{x} {y} L{u} {v}" fill="none" stroke="{color}" stroke-width="{w}"/>'
        )

    def fmt(x):
        return (f"{x:+.2f}" if x else "0.00").replace("-", "−")

    text(26, 39, "Does the exchange penalty improve the whole pattern?", 27, INK, True)
    text(
        26,
        70,
        "Swap minus each control on the same 500 generated layouts. Positive changes favor Swap.",
        18,
        NOTE,
    )
    for x, h in (
        (284, "Control"),
        (406, "Won / lost"),
        (681, "Change in percentage points"),
        (985, "Estimate and 95% interval"),
    ):
        text(x, 113, h, 15, NOTE, True, "middle")
    text(26, 113, "Outcome", 15, NOTE, True)

    def px(v):
        return round(645 + 73 * v, 2)

    for j in range(-2, 4):
        x = px(j)
        line(x, 128, x, 460, NOTE if j == 0 else "#e2e9ee", 1.4 if j == 0 else 1)
        text(x, 485, str(j).replace("-", "−"), 15, NOTE, False, "middle")
    for i, (title, key, w, l, d, a, b) in enumerate(rows()):
        y = 151 + 42 * i
        c = TEAL if key == "Point" else BLUE
        if i % 2 == 0:
            line(26, y - 23, 1094, y - 23, "#d9e1e7")
            text(26, y + 26, title, 16, INK, True)
        text(284, y + 5, key, 16, c, True, "middle")
        text(406, y + 5, f"{w} / {l}", 16, INK, False, "middle")
        line(px(a), y, px(b), y, c, 3)
        for val in (a, b):
            line(px(val), y - 6, px(val), y + 6, c, 2)
        out.append(f'<circle cx="{px(d)}" cy="{y}" r="5" fill="{c}"/>')
        text(985, y + 5, f"{fmt(d)}  [{fmt(a)}, {fmt(b)}]", 16, c, False, "middle")
    line(26, 501, 1094, 501, "#bccbd3")
    text(
        26,
        530,
        "Point fits each outline individually. Swap adds the cost of confusing two panels. Coupled is the frozen generator.",
        17,
        NOTE,
    )
    text(
        26,
        557,
        "Initial matches and commands are checked before projection. Verification and joint success include final rematching.",
        17,
        NOTE,
    )
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    TARGET.write_text(render(), encoding="utf8", newline="\n")
