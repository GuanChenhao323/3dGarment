"""Display the paired decision effects and the numerical ceiling on common layouts."""

from csv import DictReader
from html import escape
from pathlib import Path

from experiments.structure.plot_incident import BLUE, INK, NOTE, RUST, TEAL

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "paper/mixture_recovery.svg"


def read(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return [
            r for r in DictReader(f) if r["group"] == "all" and r["arm"] == "height"
        ]


def data():
    first = read("mixture_pairs")
    second = read("mixture_window_pairs")
    rows = []
    for a, b, label in (
        ("shared", "independent", "Shared vs Independent"),
        ("shared", "original", "Shared vs Height"),
        ("local", "shared", "Local vs Shared"),
        ("local", "fixed", "Local vs Fixed"),
        ("separate", "independent", "Separate vs Independent"),
    ):
        (z,) = [
            r
            for r in (first if a == "shared" else second)
            if r.get("reader", "shared") == a
            and r["control"] == b
            and r["metric"] == "full"
        ]
        rows.append(
            (
                label,
                int(z["higher"]),
                int(z["lower"]),
                *[int(z[k]) / 1e4 for k in ("delta", "lo", "hi")],
            )
        )
    (q,) = [r for r in read("mixture_support") if r["reader"] == "shared"]
    return rows, [
        int(q[k]) for k in ("missing", "roles", "unsupported", "selection", "pass")
    ]


def render():
    rows, counts = data()
    if sum(counts) != 500:
        raise ValueError("Wrong denominator")
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="616" viewBox="0 0 1080 616" role="img" aria-labelledby="title desc">',
        '<title id="title">Command recovery on generated Height layouts</title>',
        '<desc id="desc">Paired percentage point changes on 500 development images with confidence intervals. The lower bar partitions the outcomes of Shared into mutually exclusive groups.</desc>',
        '<rect width="1080" height="616" fill="white"/>',
        '<g font-family="Arial,Helvetica,sans-serif">',
    ]

    def text(x, y, t, size=16, color=INK, bold=False, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{align}">{escape(str(t))}</text>'
        )

    def line(x1, y1, x2, y2, color, w=1):
        out.append(
            f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="{color}" stroke-width="{w}"/>'
        )

    text(28, 38, "Complete command recovery on 500 generated layouts", 26, INK, True)
    text(
        28,
        67,
        "A pass requires one signed match with every operation, donor and amount correct at 3 mm.",
        17,
        NOTE,
    )
    text(28, 110, "A   Paired differences", 20, INK, True)
    text(329, 110, "Won / lost", 15, NOTE, True, "middle")
    text(615, 110, "Change in percentage points", 15, NOTE, True, "middle")
    text(946, 110, "Estimate and 95% interval", 15, NOTE, True, "middle")

    def pos(x):
        return round(610 + 56 * x, 2)

    for t in range(-3, 5):
        x = pos(t)
        line(x, 124, x, 316, NOTE if not t else "#e2e9ee")
        text(x, 338, str(t).replace("-", "−"), 14, NOTE, False, "middle")

    def fmt(v):
        return (f"{v:+.2f}" if v else "0.00").replace("-", "−")

    for i, (label, h, l, v, lo, hi) in enumerate(rows):
        y = 143 + 39 * i
        color = RUST if v < 0 else BLUE
        text(28, y + 5, label, 16)
        text(329, y + 5, f"{h} / {l}", 16, INK, False, "middle")
        line(pos(lo), y, pos(hi), y, color, 3)
        for t in (lo, hi):
            line(pos(t), y - 5, pos(t), y + 5, color, 2)
        out.append(f'<circle cx="{pos(v)}" cy="{y}" r="5" fill="{color}"/>')
        text(
            946, y + 5, f"{fmt(v)}  [{fmt(lo)}, {fmt(hi)}]", 16, color, False, "middle"
        )
    text(
        28,
        372,
        "Intervals resample 325 reference contour groups. All comparisons keep the same generated stitch addresses.",
        16,
        NOTE,
    )
    line(28, 394, 1052, 394, "#bccbd3")
    text(28, 432, "B   Where the Shared model loses entire programs", 20, INK, True)
    x = 28
    colors = ("#566d80", "#305779", RUST, "#854e0d", TEAL)
    for n, col in zip(counts, colors, strict=True):
        w = 2.048 * n
        out.append(
            f'<rect x="{x:.2f}" y="451" width="{w:.2f}" height="46" fill="{col}"/>'
        )
        text(round(x + w / 2), 481, n, 19, "white", True, "middle")
        x += w
    for i, (c, label) in enumerate(
        zip(
            colors,
            (
                "No signed layout",
                "Wrong type or side",
                "No suitable value",
                "Wrong value chosen",
                "All correct",
            ),
            strict=True,
        )
    ):
        x = 28 + i * 210
        line(x, 524, x + 14, 524, c, 10)
        text(x + 22, 530, label, 15, INK)
    text(
        28,
        574,
        "Missing values affect only gathers. For the 48 selection failures a correct value exists for every seam,",
        16,
        NOTE,
    )
    text(
        28,
        597,
        "but the model does not select a fully correct list. This partition measures instructions before geometric execution.",
        16,
        NOTE,
    )
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    TARGET.write_text(render(), encoding="utf8", newline="\n")
