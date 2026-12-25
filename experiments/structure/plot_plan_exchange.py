"""Render the exact conditional randomization distribution from public tables."""

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INK = "#173349"
MUTED = "#496476"
GRID = "#d2dfe4"
BLUE = "#3f718f"
TEAL = "#087665"
RED = "#9b411c"


def read(name):
    with (ROOT / "reports" / f"plan_exchange_{name}.csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def figure():
    rows = [r for r in read("counts") if r["group"] == "repeat"]
    dist = read("null")
    (gate,) = read("gate")
    obs = int(gate["primary"])
    mean = float(gate["expected"])
    if len(rows) != 4 or rows[2]["metric"] != "sides" or int(rows[2]["aligned"]) != obs:
        raise ValueError("Changed table")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="532" viewBox="0 0 1360 532" role="img" aria-labelledby="title desc">',
        '<title id="title">Exchanging predicted gather instructions on identical plans</title>',
        f'<desc id="desc">On 259 images sharing a plan with another image, {obs} have all directed sites correct, compared with {mean:.2f} expected after a random within-plan permutation. The second panel shows the differences and 95% intervals.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def label(x, y, s, size=19, color=INK, anchor="start", bold=False):
        svg.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, sans-serif" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}" fill="{color}">{escape(str(s))}</text>'
        )

    def line(x, y, u, v, c=GRID, w=1):
        svg.append(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" stroke="{c}" stroke-width="{w}"/>'
        )

    label(24, 38, "A   Complete directed sets under exchange", 26, bold=True)
    label(24, 75, "259 images in 67 groups with identical generated actions", 19, MUTED)
    label(700, 38, "B   Gain with the original image", 26, bold=True)
    label(700, 75, "Aligned minus random assignment, in percentage points", 19, MUTED)
    line(674, 20, 674, 459)

    def left(k):
        return 83 + 12.4 * (k - 124)

    for val in range(0, 13, 4):
        y = 376 - val * 20
        line(75, y, 637, y)
        label(63, y + 6, f"{val}%", 17, MUTED, "end")
    for k in (125, 135, 145, 155, 165):
        label(left(k), 405, k, 18, MUTED, "middle")
    for row in dist:
        prob = int(row["ways"]) / int(row["total"])
        k = int(row["hits"])
        height = 2000 * prob
        svg.append(
            f'<rect x="{left(k) - 5:.2f}" y="{376 - height:.6f}" width="10" height="{height:.6f}" fill="{BLUE if k < obs else RED}"/>'
        )
    label(left(mean), 119, f"Mean {mean:.2f}", 19, BLUE, "middle", True)
    line(left(obs), 144, left(obs), 376, RED, 3)
    label(left(obs), 120, f"Observed {obs}", 19, RED, "middle", True)
    label(left(obs) - 10, 241, "Upper tail", 18, RED, "end")
    label(left(obs) - 10, 267, f"{float(gate['tail']):.8f}", 19, RED, "end", True)
    label(
        357, 445, "Designs with all gather sites and donors correct", 19, INK, "middle"
    )

    def right(k):
        return 872 + 30 * k

    for val in range(0, 13, 3):
        x = right(val)
        line(x, 122, x, 376, MUTED if not val else GRID)
        label(x, 405, val, 18, MUTED, "middle")
    labels = {
        "count": "Count",
        "sites": "All sites",
        "sides": "All donors",
        "amounts": "All amounts",
    }
    for i, r in enumerate(rows):
        y = 151 + 65 * i
        c = TEAL if i == 2 else BLUE
        label(700, y + 6, labels[r["metric"]], 20, INK, "start", i == 2)
        lo, mid, hi = [int(r[k]) / 10000 for k in ("lo", "delta_ppm", "hi")]
        line(right(lo), y, right(hi), y, c, 4)
        for k in (lo, hi):
            line(right(k), y - 8, right(k), y + 8, c, 2)
        svg.append(
            f'<circle cx="{right(mid):.2f}" cy="{y}" r="8" fill="{c}" stroke="white" stroke-width="1.5"/>'
        )
        label(1330, y + 6, f"{mid:+.2f}", 20, c, "end", True)
    label(1010, 445, "95% intervals resample entire generated plans", 19, INK, "middle")
    line(24, 471, 1330, 471)
    label(
        24,
        506,
        "The test exchanges complete command vectors within each plan. Every incompatible order remains a failure.",
        20,
        MUTED,
    )
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "plan_exchange.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
