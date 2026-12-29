"""Paired changes in whole-design passes with a common scale and clustered intervals."""

import math
from csv import DictReader
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "paper/incident_pairs.svg"
INK = "#142f45"
NOTE = "#405b70"
TEAL = "#006c66"
RUST = "#953921"
BLUE = "#235996"


def load(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return [r for r in DictReader(f) if r["group"] == "all"]


def observations():
    layout = {
        r["metric"]: r
        for r in load("panel_tuple_pairs")
        if r["arm"] == "incident" and r["control"] == "height"
    }
    drawings = {
        (r["control"], r["metric"]): r
        for r in load("tuple_drawing_pairs")
        if r["arm"] == "incident"
    }
    assisted = {r["metric"]: r for r in load("incident_intervention_pairs")}
    return [
        (
            "New planner versus Height",
            TEAL,
            [
                ("Panel multigraph", layout["incidence"]),
                ("Signed sewing order", layout["oriented"]),
                ("Complete geometric match", drawings["height", "complete"]),
                ("All instructions correct", drawings["height", "full_rule"]),
                ("Verified geometry", drawings["height", "verified"]),
                ("Joint pass", drawings["height", "joint"]),
            ],
        ),
        (
            "Predicted versus lookup on the same new drawings",
            BLUE,
            [
                ("Verified geometry", drawings["mode", "verified"]),
                ("Joint pass", drawings["mode", "joint"]),
            ],
        ),
        (
            "Reference assistance on the new drawings",
            RUST,
            [
                ("Attach versus predicted", assisted["attach_original"]),
                ("Execute versus attach", assisted["exact_attach"]),
                ("Execute versus predicted", assisted["exact_original"]),
            ],
        ),
    ]


def render():
    data = observations()
    extreme = max(
        abs(int(row[k])) / 10000
        for _, _, items in data
        for _, row in items
        for k in ("lo", "hi", "delta")
    )
    cap = max(4, 2 * math.ceil(extreme / 2))
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="700" viewBox="0 0 1040 700" role="img" aria-labelledby="title desc">',
        '<title id="title">Whole-design changes from training incident seams together</title>',
        '<desc id="desc">Gains and losses compare the same 500 images. Reference assistance is a separate diagnostic.</desc>',
        '<rect width="1040" height="700" fill="white"/>',
        '<g font-family="Arial,Helvetica,sans-serif">',
    ]

    def text(x, y, t, size=16, color=INK, bold=False, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{align}" fill="{color}">{escape(str(t))}</text>'
        )

    def line(x, y, u, v, color, width):
        out.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{width}"/>'
        )

    def pos(v):
        return round(697 + v * 167 / cap, 2)

    text(28, 40, "Training all incident seams of a panel together", 26, INK, True)
    text(
        28,
        69,
        "500 development images     /     Counts are paired by design. Intervals resample 325 contour groups.",
        16,
        NOTE,
    )
    for x, s, align in (
        (28, "Outcome", "start"),
        (365, "Gained", "end"),
        (441, "Lost", "end"),
        (697, "Change in percentage points", "middle"),
        (1000, "Net change", "end"),
    ):
        text(x, 107, s, 15, NOTE, True, align)
    for x in (-cap, -cap // 2, 0, cap // 2, cap):
        text(pos(x), 130, f"{x:+d}" if x else "0", 14, NOTE, False, "middle")
    y = 144
    for title, color, items in data:
        out.append(
            f'<rect x="18" y="{y}" width="1000" height="32" rx="4" fill="#edf3f6"/>'
        )
        text(28, y + 22, title, 17, color, True)
        y += 32
        for tick in (-cap, -cap // 2, 0, cap // 2, cap):
            line(
                pos(tick),
                y,
                pos(tick),
                y + 32 * len(items),
                "#7891a2" if tick == 0 else "#dfe8ee",
                1.4 if tick == 0 else 1,
            )
        for name, r in items:
            gain = int(r["gain"] if "gain" in r else r["higher"])
            loss = int(r["loss"] if "loss" in r else r["lower"])
            lo, mid, hi = (int(r[k]) / 10000 for k in ("lo", "delta", "hi"))
            if abs((gain - loss) / 5 - mid) > 1e-5:
                raise ValueError("Count drift")
            text(28, y + 22, name)
            text(365, y + 22, gain, 16, INK, False, "end")
            text(441, y + 22, loss, 16, INK, False, "end")
            line(pos(lo), y + 16, pos(hi), y + 16, color, 2.5)
            for v in (lo, hi):
                line(pos(v), y + 11, pos(v), y + 21, color, 1.7)
            out.append(f'<circle cx="{pos(mid)}" cy="{y + 16}" r="5" fill="{color}"/>')
            text(
                1000,
                y + 22,
                f"{mid:+.1f} pp" if mid else "0.0 pp",
                17,
                color,
                True,
                "end",
            )
            y += 32
        y += 9
    text(
        28,
        649,
        "Dots show net differences. Bars show 95% paired intervals. A positive value favors the first method.",
        15,
        NOTE,
    )
    text(
        28,
        674,
        "Reference commands are available only for complete matches. All other outputs retain their original grades.",
        15,
        NOTE,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    TARGET.write_text(render(), encoding="utf8", newline="\n")
