"""Paired differences in complete programs, with group bootstrap intervals."""

import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK = "#183349"
GRAY = "#48606B"
TEAL = "#007467"
OCHRE = "#A44716"
CONTROLS = ("kind", "occupancy", "joint")
METRICS = (
    ("Fixed addresses", "roles", "named"),
    ("All edge positions", "exact_donor", "exact_full"),
    ("Sewn order only", "donor", "full"),
)


def contrasts():
    table = {}
    for f in ("endpoint_supervision_pairs", "endpoint_anonymous_pairs"):
        with (HERE.parent / "reports" / (f + ".csv")).open(encoding="ascii") as source:
            for row in csv.DictReader(source):
                m, b = row["metric"], row["control"]
                if (
                    row["group"] == "all"
                    and row["arm"] == "directed"
                    and b in CONTROLS
                    and m in {k for _, u, v in METRICS for k in (u, v)}
                ):
                    assert (m, b) not in table
                    table[m, b] = {
                        k: int(row[k])
                        for k in ("delta", "lo", "hi", "higher", "lower", "groups")
                    }
    return table


def draw():
    t = contrasts()
    limit = max(
        2,
        2 * math.ceil(max(abs(v[k]) for v in t.values() for k in ("lo", "hi")) / 20000),
    )
    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="590" viewBox="0 0 1080 590" role="img" aria-labelledby="title desc">',
        '<title id="title">Does supervising donor direction recover more complete programs?</title>',
        '<desc id="desc">Each point compares Directed to another model on the same 500 inputs. Horizontal lines show uncertainty across contour groups. Positive values favor Directed.</desc>',
        '<rect width="1080" height="590" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, t, size=17, c=INK, bold=False, anchor="start"):
        xml.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{c}">{t}</text>'
        )

    def line(x, y, u, v, c, w=1):
        xml.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>'
        )

    label(
        20,
        34,
        "Does supervising donor direction recover more complete programs?",
        25,
        bold=True,
    )
    label(
        20,
        64,
        "Directed minus each control on 500 images, in percentage points. Positive values favor Directed.",
        18,
        GRAY,
    )
    label(20, 104, "Comparison", 17, GRAY, True)
    label(219, 104, "Control", 17, GRAY, True)
    for j, (title, c) in enumerate(
        (("All roles", TEAL), ("All roles and amounts", OCHRE))
    ):
        x = 510 + 363 * j
        label(x + 15, 104, title, 19, c, True, "middle")
        for step in range(-2, 3):
            u = x + 55 * step
            label(u, 134, str(step * limit // 2), 15, GRAY, anchor="middle")
            line(
                u, 144, u, 491, GRAY if not step else "#DCE5E6", 1.5 if not step else 1
            )
        label(x + 144, 134, "Net", 15, GRAY, True, "middle")
    for i, (title, *keys) in enumerate(METRICS):
        y = 166 + 120 * i
        label(20, y + 42, title, 18, INK, True)
        if i:
            line(20, y - 28, 1056, y - 28, "#B8CACF")
        for h, control in enumerate(CONTROLS):
            v = y + h * 36
            label(219, v + 6, control.title())
            for j, (key, c) in enumerate(zip(keys, (TEAL, OCHRE), strict=True)):
                center = 510 + 363 * j
                r = t[key, control]
                low, d, high = [
                    round(center + 110 * r[k] / (10000 * limit), 2)
                    for k in ("lo", "delta", "hi")
                ]
                line(low, v, high, v, c, 3)
                for u in (low, high):
                    line(u, v - 5, u, v + 5, c, 2)
                xml.append(
                    f'<circle cx="{d}" cy="{v}" r="6" fill="{c}" stroke="white" stroke-width="1"/>'
                )
                value = r["delta"] / 10000
                label(
                    center + 144,
                    v + 6,
                    f"{value:+.1f}" if value else "0.0",
                    17,
                    c,
                    True,
                    "middle",
                )
    line(20, 504, 1056, 504, "#B8CACF")
    label(
        20,
        535,
        "Bars show paired 95% bootstrap intervals over 325 contour groups, conditional on the fitted models.",
        17,
        GRAY,
    )
    label(
        20,
        564,
        "The last two comparisons allow panel renaming and cyclic rotation. Both check stitch orientation.",
        17,
        GRAY,
    )
    return "\n".join([*xml, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (HERE / "endpoint_supervision.svg").write_text(
        draw(), encoding="utf8", newline="\n"
    )
