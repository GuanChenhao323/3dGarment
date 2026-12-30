"""Compare paired design and contour resampling using public aggregate tables."""

import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = (
    ("Geometry / Raw", "geometry_raw", "t2"),
    ("Geometry / Equal", "geometry_equal", "t2"),
    ("Geometry / Procedure", "geometry_procedure", "t2"),
    ("Geometry / Procedure", "geometry_procedure", "verified"),
    ("Program / Equal", "program_equal", "verified"),
    ("Program / Procedure", "program_procedure", "verified"),
    ("Program / Procedure", "program_procedure", "joint"),
)


def read(key):
    with (HERE.parent / "reports" / (key + ".csv")).open(
        encoding="ascii", newline=""
    ) as f:
        yield from csv.DictReader(f)


def comparisons():
    designs = {}
    for src, arm in (
        ("generation_contrasts", "program_predicted"),
        ("lookup_pairs", "program_emitted"),
    ):
        for r in read("paired8_" + src):
            if r["support"] == "all" and r["method"] == arm:
                designs[r["control"], r["metric"]] = r
    grouped = {
        (r["control"], r["metric"]): r
        for r in read("groupgen_effects")
        if r["grouping"] == "contour"
    }
    for label, control, metric in ROWS:
        a, b = designs[control, metric], grouped[control, metric]
        if not (
            a["n"] == b["n"] == "500"
            and b["groups"] == "325"
            and a["higher"] == b["gains"]
            and a["lower"] == b["losses"]
            and a["ppm"] == b["delta_ppm"]
        ):
            raise ValueError("Inconsistent paired effect")
        yield label, metric, a, b


def draw():
    ink = "#1C3244"
    grey = "#485D6C"
    green = "#056761"
    copper = "#AD4917"
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="342" viewBox="0 0 960 342">',
        "<title>Effect of Program with Emitted minus each comparison</title>",
    ]

    def line(x, y, u, v, color, width=1):
        s.append(
            f'<line x1="{x:.2f}" y1="{y}" x2="{u:.2f}" y2="{v}" stroke="{color}" stroke-width="{width}"/>'
        )

    def text(x, y, label, color=ink, size=16, anchor="start", weight="normal"):
        s.append(
            f'<text font-family="Helvetica" font-size="{size}" font-weight="{weight}" x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}">{escape(label)}</text>'
        )

    def coord(ppm):
        return 583 + 25 * ppm / 10000

    def interval(l, u, value, y, design):
        c = green if design else copper
        line(l, y, u, y, c, 2.5)
        for x in (l, u):
            line(x, y - 3, x, y + 3, c, 1.6)
        if design:
            s.append(f'<circle cx="{value:.2f}" cy="{y}" r="4.4" fill="{c}"/>')
        else:
            s.append(
                f'<rect x="{value - 4:.2f}" y="{y - 4}" width="8" height="8" fill="{c}"/>'
            )

    for x, label in (
        (7, "Outcome"),
        (111, "Control"),
        (316, "Gain / loss"),
        (451, "Effect in percentage points"),
    ):
        text(x, 20, label, weight="bold")
    text(948, 20, "Net", anchor="end", weight="bold")
    for j in (0, 2, 4, 6):
        s.append(
            f'<rect x="0" y="{32 + 34 * j}" width="960" height="34" fill="#F0F5F6"/>'
        )
    for i in range(-4, 13, 2):
        x = coord(i * 10000)
        line(x, 32, x, 270, grey if i == 0 else "#C8D4D9", 1.6 if i == 0 else 1)
        text(x, 290, str(i), grey, 15, "middle")
    for j, (name, m, a, b) in enumerate(comparisons()):
        y = 49 + 34 * j
        text(7, y + 5, {"t2": "T2", "verified": "Verified", "joint": "Joint"}[m])
        text(111, y + 5, name)
        text(356, y + 5, a["higher"] + " / " + a["lower"], ink, 16, "middle")
        value = int(a["ppm"])
        for data, h, kind in ((a, y - 5, True), (b, y + 5, False)):
            interval(
                coord(int(data["lo_ppm"])),
                coord(int(data["hi_ppm"])),
                coord(value),
                h,
                kind,
            )
        text(
            948,
            y + 5,
            f"{value / 10000:+.1f}" if value else "0.0",
            anchor="end",
            weight="bold",
        )
    interval(7, 45, 26, 318, True)
    text(55, 324, "95% interval by image", green, 16, weight="bold")
    interval(298, 336, 317, 318, False)
    text(346, 324, "95% interval by contour", copper, 16, weight="bold")
    text(948, 324, "Positive values favor Emitted", grey, 16, "end")
    return "\n".join([*s, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "seam_contrasts.svg").write_text(draw(), encoding="utf8", newline="\n")
